"""Run the conditional attention experiments on the donor-separated data."""

from final_code.paths import PROJECT

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import random
from tempfile import NamedTemporaryFile
from threading import Timer
import time
from typing import NamedTuple

import numpy as np
import pandas as pd
import torch

from final_code.deconvolution.models.model_variants import base, build_model
from final_code.preparation.balanced_split import OUTPUT as BALANCED_DATA


ROOT = Path(__file__).resolve().parent
DATA = BALANCED_DATA
SEED = 42
ACCUMULATION = 4
GATE = 0.012
POLICY = dict(min_epochs=160, decay_patience=26, reductions=4, stop_patience=55,
              absolute=1e-6, relative=0.0002)
HEAD_CONFIGS = ((2, 4), (4, 2), (4, 4), (2, 2), (8, 4), (4, 8))


def validate_split_counts(counts):
    records = json.loads((DATA / "split_records.json").read_text(encoding="utf-8"))
    expected = {name: len(rows) for name, rows in records.items()}
    if counts != expected:
        raise ValueError(f"Expected donor-separated split sizes {expected}, found {counts}.")


class Sample(NamedTuple):
    inputs: tuple
    expression: torch.Tensor
    ratio: torch.Tensor
    genes: tuple
    references: tuple
    cells: tuple | None = None


def stamp():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def save(path, write):
    with NamedTemporaryFile(dir=path.parent, delete=False, suffix=".tmp") as file:
        temporary = Path(file.name)
    try:
        write(temporary)
        for attempt in range(12):
            try:
                temporary.replace(path)
                break
            except PermissionError:
                if attempt == 11:
                    raise
                time.sleep(0.05 * (attempt + 1))
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path, data):
    save(path, lambda p: p.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8"))


def read_sample(path):
    def read(name):
        frame = pd.read_csv(path / f"{name}.txt", sep="\t", index_col=0)
        if not frame.index.is_unique or not frame.columns.is_unique:
            raise ValueError(f"Duplicate labels in {path/name}")
        return frame

    def tensor(frame):
        return torch.from_numpy(np.ascontiguousarray(frame.to_numpy(), dtype=np.float32))

    bulk = read("bulk")
    nmf = read("nmfExpr").loc[bulk.index]
    refs = read("referenceExpr").loc[bulk.index]
    pairs = read("pairingMatrix").loc[nmf.columns, refs.columns]
    expr = read("trueExpr").loc[bulk.index]
    truth_pairs = read("truthPairingMatrix").loc[nmf.columns, expr.columns]
    if not ((truth_pairs.sum(axis=1) == 1).all() and (truth_pairs.sum(axis=0) == 1).all()):
        raise ValueError(f"Truth pairing is not one-to-one: {path}")
    order = truth_pairs.idxmax(axis=1)
    ratio = read("trueRatio").loc[order, bulk.columns]
    return Sample((tensor(nmf.T), tensor(refs.T), tensor(pairs), tensor(bulk.T)),
                  tensor(expr.loc[:, order].T), tensor(ratio.T), tuple(bulk.index), tuple(refs.columns))


def predict(model, sample, generator=None):
    extras = {} if sample.cells is None else dict(cells=sample.cells[0], valid=sample.cells[1])
    return model(*sample.inputs, generator=generator, **extras)


@torch.inference_mode()
def evaluate(model, samples, *, expression_weight=None):
    if expression_weight is None:
        expression_weight = base.EXPRESSION_WEIGHT
    model.eval()
    results = []
    for sample in samples:
        output = predict(model, sample)
        prop = output.proportions - sample.ratio
        expr = (output.refined_profiles - sample.expression).square().mean(dim=1)
        results.append((prop.square().mean().item(), expr.mean().item(),
                        prop.abs().mean().item() * 100, expr.sqrt().mean().item()))
    p, e, mae, rmse = np.asarray(results).mean(axis=0).tolist()
    return dict(loss=p + expression_weight * e, proportion_mse=p, expression_mse=e,
                proportion_mae_pp=mae, expression_rmse=rmse)


def train_epoch(model, optimizer, samples, epoch, stop, status, *, expression_weight=None):
    if expression_weight is None:
        expression_weight = base.EXPRESSION_WEIGHT
    model.train()
    order = list(range(len(samples)))
    random.Random(SEED + epoch).shuffle(order)
    gene_rng = torch.Generator().manual_seed(SEED * 100003 + epoch)
    comp_rng = torch.Generator().manual_seed(SEED * 100019 + epoch)
    total = 0.0
    done = 0
    for first in range(0, len(order), ACCUMULATION):
        if time.time() >= stop:
            break
        idx = order[first:first + ACCUMULATION]
        optimizer.zero_grad(set_to_none=True)
        for index in idx:
            sample = samples[index]
            profiles, refs, pairs, bulk = sample.inputs
            genes = torch.randperm(base.GENES, generator=gene_rng)
            sample = sample._replace(inputs=(profiles[:, genes], refs[:, genes], pairs, bulk[:, genes]),
                                     expression=sample.expression[:, genes])
            if sample.cells is not None:
                sample = sample._replace(cells=(sample.cells[0][:, :, genes], sample.cells[1]))
            output = predict(model, sample, comp_rng)
            loss = base.deconvolution_loss(output, sample.expression, sample.ratio,
                                           expression_weight=expression_weight)
            (loss / len(idx)).backward()
            total += loss.detach().item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        done += len(idx)
        if done % 80 == 0:
            status(done)
    return done, total / max(done, 1)


def fit(folder, name, split, stop, *, kind, heads=(2, 4), encoder_layers=1, model=None,
        expression_weight=None):
    if expression_weight is None:
        expression_weight = base.EXPRESSION_WEIGHT
    path = folder / name
    path.mkdir(exist_ok=True)
    if model is None:
        model = build_model(kind, SEED, heads, encoder_layers=encoder_layers)
    normalization = getattr(model, "proportion_normalization", "simplex")
    parameter_groups = [
        dict(params=model.orthogonalizer.parameters(), lr=1e-4),
        dict(params=model.encoder.parameters(), lr=2e-5),
    ]
    if model.bulk_attention is not None:
        parameter_groups.append(dict(params=model.bulk_attention.parameters(), lr=2e-5))
    parameter_groups.append(dict(params=[model.cross_query, model.cross_key], lr=6e-5))
    optimizer = torch.optim.AdamW(parameter_groups, weight_decay=0., foreach=True)
    latest, best = path / "latest.pt", path / "best.pt"
    epoch = last_improvement = last_decay = 0
    if latest.exists():
        previous = torch.load(latest, map_location="cpu", weights_only=True)
        if previous["record"].get("proportion_normalization", "simplex") != normalization:
            raise ValueError("The resumed run must use the same proportion normalization.")
        model.load_state_dict(previous["model"])
        optimizer.load_state_dict(previous["optimizer"])
        epoch, last_improvement, last_decay = previous["state"]
        record, threshold = previous["record"], previous["threshold"]
        if record.get("expression_weight", base.EXPRESSION_WEIGHT) != expression_weight:
            raise ValueError("The resumed run must use the same expression loss weight.")
        if record.get("stop_reason") == "validation_plateau":
            logged = json.loads((path / "history.json").read_text(encoding="utf-8"))
            if "test" in logged:
                return logged
        record.pop("stop_reason", None)
        best_so_far = torch.load(best, map_location="cpu", weights_only=True)
        if best_so_far["validation"]["loss"] < record["best"]["loss"]:
            record.update(best_epoch=best_so_far["epoch"], best=best_so_far["validation"])
    else:
        metrics = evaluate(model, split["Validation"], expression_weight=expression_weight)
        actual_heads = list(heads) if kind == "multi" else [1, int(model.bulk_attention is not None)]
        identity = torch.eye(base.MAX_COMPONENTS, dtype=model.cross_query.dtype)
        identity_init = torch.equal(model.cross_query, identity) and torch.equal(model.cross_key, identity)
        record = dict(name=name, kind=kind, heads=actual_heads, encoder_layers=len(model.encoder),
                      expression_weight=expression_weight,
                      proportion_normalization=normalization,
                      cross_qk_init="identity" if identity_init else "loaded",
                      started=stamp(), initial=metrics, best=metrics,
                      best_epoch=0, reductions=[], epochs=[])
        threshold = metrics["loss"]

    def store_best():
        save(best, lambda p: torch.save(dict(model=model.state_dict(), kind=kind, heads=record["heads"],
                                            encoder_layers=len(model.encoder),
                                            expression_weight=expression_weight,
                                            proportion_normalization=normalization,
                                            epoch=epoch, validation=record["best"]), p))

    def save_progress():
        save(latest, lambda p: torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                                              record=record, threshold=threshold,
                                              state=(epoch, last_improvement, last_decay)), p))
        write_json(path / "history.json", record)

    def status(done):
        write_json(folder / "status.json", dict(updated=stamp(), state="training", run=name, epoch=epoch,
                                                samples=done, total=len(split["Train"]),
                                                best_epoch=record["best_epoch"], best=record["best"]["loss"]))

    if not best.exists():
        store_best()
    reason = "deadline"
    while True:
        budget = max([20, *(2 * e["seconds"] for e in record["epochs"][-5:])])
        if time.time() + budget >= stop:
            break
        began = time.perf_counter()
        epoch += 1
        status(0)
        done, train_loss = train_epoch(model, optimizer, split["Train"], epoch, stop, status,
                                       expression_weight=expression_weight)
        if done < len(split["Train"]):
            # The last atomic saved checkpoint remains resumable.
            record["partial_epoch"] = dict(epoch=epoch, samples=done)
            break
        validation = evaluate(model, split["Validation"], expression_weight=expression_weight)
        value = validation["loss"]
        record["epochs"].append(dict(epoch=epoch, training_loss=train_loss, validation=validation,
                                     seconds=time.perf_counter()-began))
        if value < record["best"]["loss"]:
            record.update(best_epoch=epoch, best=validation)
            store_best()
        if value < threshold - max(POLICY["absolute"], POLICY["relative"] * threshold):
            threshold, last_improvement = value, epoch
        if epoch - max(last_improvement, last_decay) >= POLICY["decay_patience"] and len(record["reductions"]) < POLICY["reductions"]:
            for group in optimizer.param_groups:
                group["lr"] *= 0.5
            last_decay = epoch
            record["reductions"].append(dict(epoch=epoch, rates=[g["lr"] for g in optimizer.param_groups]))
        if epoch % 5 == 0:
            save_progress()
        print(stamp(), name, epoch, f"train={train_loss:.8g} val={value:.8g} "
              f"best={record['best']['loss']:.8g}@{record['best_epoch']}", flush=True)
        if (epoch >= POLICY["min_epochs"] and len(record["reductions"]) == POLICY["reductions"]
                and epoch - max(last_improvement, last_decay) >= POLICY["stop_patience"]):
            reason = "validation_plateau"
            break

    record.update(stop_reason=reason, ended=stamp(), last_epoch=len(record["epochs"]))
    if "partial_epoch" not in record:
        save_progress()
    model.load_state_dict(torch.load(best, map_location="cpu", weights_only=True)["model"])
    record["test"] = evaluate(model, split["Test"], expression_weight=expression_weight)
    write_json(path / "history.json", record)
    if "partial_epoch" not in record:
        # Save the test metrics separately; the saved optimizer still matches the last trained weights.
        write_json(path / "result.json", {k: v for k, v in record.items() if k != "epochs"})
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deadline", type=float, required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    if args.deadline <= time.time() + 120:
        parser.error("The deadline must leave time to evaluate and save results.")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(SEED)
    folder = args.output
    folder.mkdir(parents=True, exist_ok=True)
    timer = Timer(args.deadline - time.time(), os._exit, args=(124,))
    timer.daemon = True
    timer.start()
    deadline = datetime.fromtimestamp(args.deadline).astimezone().isoformat(timespec="seconds")
    stop = args.deadline - 90
    write_json(folder / "status.json", dict(state="loading", updated=stamp(), deadline=deadline))
    split = {name: [read_sample(p) for p in sorted((DATA / name).glob("T*"))]
             for name in ("Train", "Validation", "Test")}
    validate_split_counts({name: len(rows) for name, rows in split.items()})
    initial = fit(folder, "random_qk", split, stop, kind="single")
    done = [initial]
    branch = None
    if initial["stop_reason"] == "validation_plateau" and time.time() < stop:
        if initial["best"]["loss"] < GATE:
            branch = "multi"
            write_json(folder / "decision.json", dict(branch=branch, gate=GATE, loss=initial["best"]["loss"]))
            for heads in HEAD_CONFIGS:
                if time.time() + 1200 >= stop:
                    break
                record = fit(folder, f"multi_{heads[0]}_{heads[1]}", split, stop, kind="multi", heads=heads)
                done.append(record)
                if record["stop_reason"] != "validation_plateau":
                    break
        else:
            branch = "cells"
            write_json(folder / "decision.json", dict(branch=branch, gate=GATE, loss=initial["best"]["loss"]))
            from final_code.deconvolution.models.cell_data import with_cells
            write_json(folder / "status.json", dict(state="loading_cells", updated=stamp(), deadline=deadline))
            augmented = with_cells(split, folder / "cells_cache", stop)
            if augmented is not None and time.time() < stop:
                done.append(fit(folder, "single_cells", augmented, stop, kind="cells"))
    summary = dict(deadline=deadline, completed=stamp(), gate=GATE, branch=branch, seed=SEED,
                   cross_qk_init="identity",
                   policy=POLICY, counts={name: len(rows) for name, rows in split.items()},
                   runs=[{k: v for k, v in row.items() if k != "epochs"} for row in done])
    write_json(folder / "summary.json", summary)
    write_json(folder / "status.json", dict(state="complete", updated=stamp(), deadline=deadline, branch=branch))


if __name__ == "__main__":
    main()
