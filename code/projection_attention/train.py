"""Train both projection widths with matched data and two training stages."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
import time
from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy.optimize import nnls
import torch
from torch.nn.functional import mse_loss

from model import ProjectionAttention, base, load_model


ROOT = Path(__file__).resolve().parent
DATA = ROOT.parents[1] / "train_sample_splitted"
OUTPUT = ROOT / "results"
SEED = 42
ACCUMULATION = 4
ORTHOGONAL_WEIGHT = 0.01
POLICY = {
    1: dict(min_epochs=100, decay_patience=20, stop_patience=40, relative=0.001, absolute=5e-8),
    2: dict(min_epochs=160, decay_patience=26, stop_patience=55, relative=0.0002, absolute=1e-6),
}


class Sample(NamedTuple):
    inputs: tuple
    expression: torch.Tensor
    proportions: torch.Tensor
    nnls: torch.Tensor


class Batch(NamedTuple):
    profiles: torch.Tensor
    references: torch.Tensor
    pairs: torch.Tensor
    bulk: torch.Tensor
    expression: torch.Tensor
    proportions: torch.Tensor
    nnls: torch.Tensor


def move_sample(sample, device):
    """Return the sample with every tensor on device (no-op if already there)."""
    device = torch.device(device)
    return Sample(
        tuple(tensor.to(device) for tensor in sample.inputs),
        sample.expression.to(device),
        sample.proportions.to(device),
        sample.nnls.to(device),
    )


def timestamp():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def save_atomic(path, writer):
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as temporary:
        saved = Path(temporary.name)
    try:
        writer(saved)
        for attempt in range(10):
            try:
                saved.replace(path)
                return
            except PermissionError:
                if attempt == 9:
                    raise
                time.sleep(0.05 * (attempt + 1))
    finally:
        saved.unlink(missing_ok=True)


def write_json(path, obj):
    save_atomic(path, lambda temp: temp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8"))


def read_sample(folder):
    def read(name):
        table = pd.read_csv(folder / (name + ".txt"), sep="\t", index_col=0)
        if not table.index.is_unique or not table.columns.is_unique:
            raise ValueError(f"Repeated labels: {folder / name}")
        return table

    def tensor(table):
        return torch.from_numpy(np.ascontiguousarray(table.to_numpy(), dtype=np.float32))

    bulk = read("bulk")
    profiles = read("nmfExpr").loc[bulk.index]
    references = read("referenceExpr").loc[bulk.index]
    pairs = read("pairingMatrix").loc[profiles.columns, references.columns]
    expression = read("trueExpr").loc[bulk.index]
    truth_pairing = read("truthPairingMatrix").loc[profiles.columns, expression.columns]
    values = truth_pairing.to_numpy()
    if values.shape[0] != values.shape[1] or not np.isin(values, [0, 1]).all() or not (
        (values.sum(axis=0) == 1).all() and (values.sum(axis=1) == 1).all()
    ):
        raise ValueError(f"Expected a complete one-to-one truth pairing in {folder}")
    cell_types = truth_pairing.columns.take(values.argmax(axis=1))
    proportions = read("trueRatio").loc[cell_types, bulk.columns]
    design = np.asfortranarray(profiles.to_numpy(dtype=np.float64))
    coefficients = np.stack([nnls(design, row)[0] for row in bulk.to_numpy(dtype=np.float64).T])
    totals = coefficients.sum(axis=1, keepdims=True)
    if not np.isfinite(coefficients).all() or (totals <= 0).any():
        raise ValueError(f"NNLS did not yield a positive mixture in {folder}")
    return Sample((tensor(profiles.T), tensor(references.T), tensor(pairs), tensor(bulk.T)),
                  tensor(expression.loc[:, cell_types].T), tensor(proportions.T),
                  torch.from_numpy((coefficients / totals).astype(np.float32)))


def read_splits(data, limit=None, device=None):
    splits = {}
    for name in ("Train", "Validation", "Test"):
        paths = [path for path in sorted((data / name).glob("T*")) if path.is_dir()]
        if limit:
            paths = paths[:limit]
        rows = [read_sample(path) for path in paths]
        if device is not None:
            rows = [move_sample(sample, device) for sample in rows]
        splits[name] = rows
    if not all(splits.values()):
        raise ValueError("Every split must contain samples.")
    return splits


def training_loss(model, output, sample, *, expression_weight=None):
    if model.stage == 1:
        return mse_loss(output.proportions, sample.nnls) + ORTHOGONAL_WEIGHT * output.orthogonal_error
    weight = base.EXPRESSION_WEIGHT if expression_weight is None else expression_weight
    return base.deconvolution_loss(
        output, sample.expression, sample.proportions, expression_weight=weight,
    )


@torch.inference_mode()
def evaluate(model, samples, *, expression_weight=None):
    model.eval()
    device = next(model.parameters()).device
    rows = []
    for sample in samples:
        sample = move_sample(sample, device)
        output = model(*sample.inputs)
        expression_mse = (output.refined_profiles - sample.expression).square().mean(dim=1)
        proportions = output.proportions - sample.proportions
        nnls_error = output.proportions - sample.nnls
        rows.append({
            "loss": training_loss(model, output, sample, expression_weight=expression_weight).item(),
            "proportion_mae_pp": proportions.abs().mean().item() * 100,
            "proportion_mse": proportions.square().mean().item(),
            "expression_mse": expression_mse.mean().item(),
            "expression_rmse": expression_mse.sqrt().mean().item(),
            "nnls_mae_pp": nnls_error.abs().mean().item() * 100,
            "orthogonal_error": output.orthogonal_error.item(),
        })
    return {key: sum(row[key] for row in rows) / len(rows) for key in rows[0]}


def make_optimizer(model):
    groups = [{"params": model.orthogonalizer.parameters(), "lr": 5e-4 if model.stage == 1 else 1e-4}]
    if model.stage == 2:
        groups.extend((
            {"params": model.encoder.parameters(), "lr": 2e-5},
            {"params": model.bulk_attention.parameters(), "lr": 2e-5},
            {"params": [model.cross_query, model.cross_key], "lr": 6e-5},
        ))
    return torch.optim.AdamW(groups, weight_decay=0., foreach=True)


def train_epoch(model, optimizer, samples, epoch, status, *, device=None, expression_weight=None):
    model.train()
    device = next(model.parameters()).device if device is None else torch.device(device)
    order = torch.randperm(len(samples), generator=torch.Generator().manual_seed(SEED + epoch)).tolist()
    genes_rng = torch.Generator(device=device).manual_seed(SEED * 100003 + epoch)
    group_rng = torch.Generator(device=device).manual_seed(SEED * 100019 + epoch)
    total_loss = 0.
    for start in range(0, len(order), ACCUMULATION):
        batch = order[start:start + ACCUMULATION]
        optimizer.zero_grad(set_to_none=True)
        for index in batch:
            sample = move_sample(samples[index], device)
            profiles, references, pairs, bulk = sample.inputs
            if model.stage == 2:
                genes = torch.randperm(profiles.shape[1], generator=genes_rng, device=device)
                sample = sample._replace(inputs=(profiles[:, genes], references[:, genes], pairs, bulk[:, genes]),
                                         expression=sample.expression[:, genes])
            output = model(*sample.inputs, generator=group_rng)
            loss = training_loss(model, output, sample, expression_weight=expression_weight)
            (loss / len(batch)).backward()
            total_loss += loss.detach().item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        done = start + len(batch)
        if done % 80 == 0:
            status(done)
    return total_loss / len(samples)


def collate_batch(samples):
    """Stack same-K samples into [B,K,800] tensors, padding references to R_max."""
    profiles = torch.stack([sample.inputs[0] for sample in samples])
    batch, n = profiles.shape[:2]
    r_max = max(sample.inputs[1].shape[0] for sample in samples)
    references = torch.zeros(batch, r_max, profiles.shape[-1], device=profiles.device, dtype=profiles.dtype)
    pairs = torch.zeros(batch, n, r_max, device=profiles.device, dtype=profiles.dtype)
    for index, sample in enumerate(samples):
        r = sample.inputs[1].shape[0]
        references[index, :r] = sample.inputs[1]
        pairs[index, :, :r] = sample.inputs[2]
    return Batch(
        profiles,
        references,
        pairs,
        torch.stack([sample.inputs[3] for sample in samples]),
        torch.stack([sample.expression for sample in samples]),
        torch.stack([sample.proportions for sample in samples]),
        torch.stack([sample.nnls for sample in samples]),
    )


def batched_loss(model, output, batch, *, expression_weight=None):
    if model.stage == 1:
        return mse_loss(output.proportions, batch.nnls) + ORTHOGONAL_WEIGHT * output.orthogonal_error.mean()
    weight = base.EXPRESSION_WEIGHT if expression_weight is None else expression_weight
    return mse_loss(output.proportions, batch.proportions) + weight * mse_loss(
        output.refined_profiles, batch.expression,
    )


def train_epoch_batched(model, optimizer, samples, epoch, status, *, device=None, batch_size=8, expression_weight=None):
    """Batch samples with the same K and run one epoch through forward_batch."""
    model.train()
    device = next(model.parameters()).device if device is None else torch.device(device)
    groups = {}
    for index, sample in enumerate(samples):
        groups.setdefault(sample.inputs[0].shape[0], []).append(index)
    order_rng = torch.Generator().manual_seed(SEED + epoch)
    genes_rng = torch.Generator(device=device).manual_seed(SEED * 100003 + epoch)
    group_rng = torch.Generator(device=device).manual_seed(SEED * 100019 + epoch)
    total, count = 0.0, 0
    for k in sorted(groups):
        indices = groups[k]
        order = torch.randperm(len(indices), generator=order_rng).tolist()
        ordered = [indices[position] for position in order]
        for start in range(0, len(ordered), batch_size):
            chunk = ordered[start:start + batch_size]
            batch = collate_batch([move_sample(samples[index], device) for index in chunk])
            if model.stage == 2:
                genes = torch.argsort(
                    torch.rand(len(chunk), base.GENES, device=device, generator=genes_rng), dim=1,
                )
                batch = batch._replace(
                    profiles=torch.gather(
                        batch.profiles, 2, genes[:, None, :].expand(len(chunk), k, base.GENES),
                    ),
                    references=torch.gather(
                        batch.references, 2,
                        genes[:, None, :].expand(len(chunk), batch.references.shape[1], base.GENES),
                    ),
                    bulk=torch.gather(
                        batch.bulk, 2, genes[:, None, :].expand(len(chunk), base.BULKS, base.GENES),
                    ),
                    expression=torch.gather(
                        batch.expression, 2, genes[:, None, :].expand(len(chunk), k, base.GENES),
                    ),
                )
            output = model.forward_batch(
                batch.profiles, batch.references, batch.pairs, batch.bulk, generator=group_rng,
            )
            loss = batched_loss(model, output, batch, expression_weight=expression_weight)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            total += loss.detach().item() * len(chunk)
            count += len(chunk)
            if count % 80 == 0 or count == len(samples):
                status(count)
    return total / max(count, 1)


def fit(model, splits, folder, stage, *, minimum_epochs=None, max_epochs=None, device=None,
        train_fn=None, expression_weight=None):
    device = next(model.parameters()).device if device is None else torch.device(device)
    train_fn = train_epoch if train_fn is None else train_fn
    weight = base.EXPRESSION_WEIGHT if expression_weight is None else expression_weight
    model.set_stage(stage)
    optimizer = make_optimizer(model)
    policy = POLICY[stage]
    minimum_epochs = policy["min_epochs"] if minimum_epochs is None else minimum_epochs
    latest, best = folder / f"stage{stage}_latest.pt", folder / f"stage{stage}_best.pt"
    history_path = folder / f"stage{stage}_history.json"
    started = timestamp()
    epoch = last_improvement = last_decay = 0
    if latest.exists():
        snapshot = torch.load(latest, weights_only=True, map_location=device)
        model.load_state_dict(snapshot["model"])
        optimizer.load_state_dict(snapshot["optimizer"])
        history = snapshot["history"]
        epoch, last_improvement, last_decay = snapshot["state"]
        threshold = snapshot["threshold"]
        if history.get("stop_reason") in ("validation_plateau", "max_epochs"):
            return history
    else:
        initial = evaluate(model, splits["Validation"], expression_weight=weight)
        history = {"started": started, "initial": initial, "best_epoch": 0, "best": initial,
                   "epochs": [], "lr_reductions": []}
        threshold = initial["loss"]
        save_atomic(best, lambda path: torch.save({
            "model": model.state_dict(), "space": model.space, "stage": stage, "epoch": 0, "validation": initial,
        }, path))
    # The best checkpoint may be newer than the last resumable optimizer snapshot.
    saved_best = torch.load(best, weights_only=True, map_location=device)
    if saved_best["validation"]["loss"] < history["best"]["loss"]:
        history.update(best_epoch=saved_best["epoch"], best=saved_best["validation"])
    del saved_best

    def checkpoint():
        save_atomic(latest, lambda path: torch.save({
            "model": model.state_dict(), "optimizer": optimizer.state_dict(), "history": history,
            "threshold": threshold, "state": (epoch, last_improvement, last_decay),
        }, path))
        write_json(history_path, history)

    def status(samples):
        write_json(folder / "status.json", {
            "updated": timestamp(), "state": "training", "space": model.space, "stage": stage, "epoch": epoch,
            "samples": samples, "total_samples": len(splits["Train"]),
            "best_epoch": history["best_epoch"], "best_validation": history["best"]["loss"],
        })

    checkpoint()
    while True:
        epoch += 1
        began = time.perf_counter()
        status(0)
        loss = train_fn(model, optimizer, splits["Train"], epoch, status, device=device,
                        expression_weight=weight)
        validation = evaluate(model, splits["Validation"], expression_weight=weight)
        value = validation["loss"]
        if not np.isfinite(value):
            raise RuntimeError(f"Nonfinite {model.space} stage {stage} validation at epoch {epoch}")
        history["epochs"].append({"epoch": epoch, "training_loss": loss, "validation": validation,
                                  "seconds": time.perf_counter() - began})
        if value < history["best"]["loss"]:
            history.update(best_epoch=epoch, best=validation)
            save_atomic(best, lambda path: torch.save({
                "model": model.state_dict(), "space": model.space, "stage": stage, "epoch": epoch,
                "validation": validation,
            }, path))
        if value < threshold - max(policy["absolute"], policy["relative"] * threshold):
            threshold, last_improvement = value, epoch
        if epoch - max(last_improvement, last_decay) >= policy["decay_patience"] and len(history["lr_reductions"]) < 4:
            for group in optimizer.param_groups:
                group["lr"] *= 0.5
            history["lr_reductions"].append({"epoch": epoch, "rates": [g["lr"] for g in optimizer.param_groups]})
            last_decay = epoch
        print(timestamp(), model.space, f"stage={stage} epoch={epoch} train={loss:.8g} val={value:.8g}", flush=True)
        if max_epochs is not None and epoch >= max_epochs:
            history.update(ended=timestamp(), stop_reason="max_epochs", last_epoch=epoch)
            checkpoint()
            return history
        if (epoch >= minimum_epochs and len(history["lr_reductions"]) == 4
                and epoch - max(last_improvement, last_decay) >= policy["stop_patience"]):
            history.update(ended=timestamp(), stop_reason="validation_plateau", last_epoch=epoch)
            checkpoint()
            return history
        if epoch % 5 == 0:
            checkpoint()


def train_model(model, splits, output):
    folder = output / model.space
    folder.mkdir(parents=True, exist_ok=True)
    phase1 = fit(model, splits, folder, 1)
    initial = torch.load(folder / "stage1_best.pt", weights_only=True, map_location="cpu")
    model.load_state_dict(initial["model"])
    phase2 = fit(model, splits, folder, 2)
    test = evaluate(load_model(folder / "stage2_best.pt"), splits["Test"])
    result = {
        "space": model.space,
        "stage1": {key: value for key, value in phase1.items() if key != "epochs"},
        "stage2": {key: value for key, value in phase2.items() if key != "epochs"},
        "test": test,
    }
    write_json(folder / "summary.json", result)
    write_json(folder / "status.json", {"state": "complete", "updated": timestamp(), "space": model.space})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    status = args.output / "status.json"
    write_json(status, {"state": "loading_data", "updated": timestamp()})
    splits = read_splits(args.data)
    run_info = {"seed": SEED, "data": str(args.data.resolve()), "policy": POLICY,
                "counts": {key: len(rows) for key, rows in splits.items()},
                "expression_weight": base.EXPRESSION_WEIGHT, "orthogonal_weight": ORTHOGONAL_WEIGHT}
    models = []
    for space in ("compact", "wide"):
        torch.manual_seed(SEED)
        models.append(ProjectionAttention(space))
    write_json(status, {"state": "training", "updated": timestamp(), **run_info})
    with ThreadPoolExecutor(max_workers=2) as pool:
        runs = [pool.submit(train_model, model, splits, args.output) for model in models]
        results = [run.result() for run in runs]
    write_json(args.output / "summary.json", {**run_info, "runs": results})
    write_json(status, {"state": "complete", "updated": timestamp(), **run_info})


if __name__ == "__main__":
    main()
