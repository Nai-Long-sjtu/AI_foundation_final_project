"""Compare fresh two-stage training with fine-tuning the existing base checkpoint."""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import random

import numpy as np
from scipy.optimize import nnls
import torch
from torch.nn.functional import mse_loss

from final_code.deconvolution.models.model_variants import base
from final_code.preparation.split_dataset import SAMPLE_ROOT, SPLITS, choose_splits
from final_code.deconvolution.models.train import (
    ACCUMULATION, DATA, POLICY, ROOT, SEED, evaluate, fit, read_sample, save,
    stamp, validate_split_counts, write_json,
)


OUTPUT = ROOT / "base_initialization_comparison"
PHASE1 = dict(lr=0.001, gram_weight=0.01, min_epochs=20, patience=12,
              reductions=2, improvement=1e-9)
PHASE2_LR = dict(orthogonalizer=1e-4, encoder=2e-5, bulk_attention=2e-5, cross_attention=6e-5)


def model_config(model):
    return dict(encoder_layers=len(model.encoder), bulk_attention=model.bulk_attention is not None)


def export_model(path, model, epoch, validation, **extra):
    state = dict(architecture=base.ARCHITECTURE, config=model_config(model), stage=2,
                 expression_weight=base.EXPRESSION_WEIGHT, epoch=epoch, validation=validation,
                 proportion_normalization=model.proportion_normalization,
                 state_dict=model.state_dict(), **extra)
    save(path, lambda p: torch.save(state, p))


def nnls_target(sample):
    profiles, _, _, bulk = sample.inputs
    basis = np.ascontiguousarray(profiles.numpy().T, dtype=np.float64)
    raw = np.stack([nnls(basis, row.astype(np.float64))[0] for row in bulk.numpy()])
    totals = raw.sum(axis=1, keepdims=True)
    if not np.all(totals > 0):
        raise ValueError("An NNLS teacher row has no positive coefficients.")
    return torch.from_numpy((raw / totals).astype(np.float32))


def train_projection(folder, model, split):
    stage2_init = folder / "phase2_initial.pt"
    if stage2_init.exists():
        initialized = torch.load(stage2_init, map_location="cpu", weights_only=True)
        if (initialized["config"] != model_config(model)
                or initialized.get("proportion_normalization", "simplex") != model.proportion_normalization):
            raise ValueError("Phase-one checkpoint architecture or normalization differs from the model.")
        model.load_state_dict(initialized["state_dict"], strict=True)
        model.set_stage(2)
        return model
    status = folder / "status.json"
    write_json(status, dict(state="preparing_nnls", updated=stamp()))
    train, validation = ([(sample, nnls_target(sample)) for sample in split[k]]
                         for k in ("Train", "Validation"))
    optimizer = torch.optim.AdamW(model.orthogonalizer.parameters(), lr=PHASE1["lr"], weight_decay=0.)
    resume = folder / "phase1_latest.pt"
    epoch = last = reductions = best_epoch = 0
    best = threshold = math.inf
    history = []
    best_path = folder / "phase1_best.pt"
    if resume.exists():
        previous = torch.load(resume, map_location="cpu", weights_only=True)
        if previous.get("proportion_normalization", "simplex") != model.proportion_normalization:
            raise ValueError("The resumed phase-one run must use the same proportion normalization.")
        model.load_state_dict(previous["model"])
        optimizer.load_state_dict(previous["optimizer"])
        epoch, last, reductions, best_epoch, best, threshold = previous["progress"]
        history = previous["history"]

    def loss(item):
        sample, target = item
        out = model(*sample.inputs)
        return mse_loss(out.proportions, target) + PHASE1["gram_weight"] * out.orthogonal_error

    while not (epoch >= PHASE1["min_epochs"] and reductions == PHASE1["reductions"]
               and epoch - last >= PHASE1["patience"]):
        epoch += 1
        write_json(status, dict(state="phase1", epoch=epoch, best_epoch=best_epoch,
                                best=best if math.isfinite(best) else None, updated=stamp()))
        order = list(range(len(train)))
        random.Random(SEED + epoch).shuffle(order)
        model.train()
        training = []
        for start in range(0, len(order), ACCUMULATION):
            batch = order[start:start + ACCUMULATION]
            optimizer.zero_grad(set_to_none=True)
            for i in batch:
                value = loss(train[i])
                (value / len(batch)).backward()
                training.append(value.detach().item())
            torch.nn.utils.clip_grad_norm_(model.orthogonalizer.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            val = sum(loss(item).item() for item in validation) / len(validation)
        if val < best:
            best, best_epoch = val, epoch
            save(best_path, lambda p: torch.save(model.state_dict(), p))
        if val < threshold - PHASE1["improvement"]:
            threshold, last = val, epoch
        if epoch - last >= PHASE1["patience"] and reductions < PHASE1["reductions"]:
            reductions += 1
            last = epoch
            optimizer.param_groups[0]["lr"] *= 0.5
        entry = dict(epoch=epoch, training_loss=sum(training)/len(training), validation_loss=val,
                     lr=optimizer.param_groups[0]["lr"])
        history.append(entry)
        state = dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                     proportion_normalization=model.proportion_normalization,
                     progress=[epoch, last, reductions, best_epoch, best, threshold], history=history)
        save(resume, lambda p: torch.save(state, p))
        print(stamp(), "phase1", epoch, f"train={entry['training_loss']:.8g} val={val:.8g} best={best:.8g}@{best_epoch}",
              flush=True)
    model.load_state_dict(torch.load(best_path, map_location="cpu", weights_only=True))
    model.set_stage(2)
    export_model(stage2_init, model, 0, evaluate(model, split["Validation"]), from_stage1_epoch=best_epoch)
    write_json(folder / "phase1_history.json", dict(best_epoch=best_epoch, best_validation_loss=best, epochs=history))
    return model


def scenarios(model, samples, records):
    groups = defaultdict(list)
    for sample, row in zip(samples, records, strict=True):
        groups[f"{row['scenario']}/{row['replicate']}"].append(sample)
    return {name: dict(batches=len(batch), **evaluate(model, batch)) for name, batch in sorted(groups.items())}


def run(output, route, threads):
    # Tiny Adam moments can otherwise take the CPU's slow subnormal path.
    flush_subnormals = torch.set_flush_denormal(True)
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(SEED)
    folder = output / route
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "summary.json").exists():
        return
    status = folder / "status.json"
    write_json(status, dict(state="loading_splits", updated=stamp()))
    split = {name: [read_sample(path) for path in sorted((DATA / name).glob("T*"))] for name in SPLITS}
    counts = {name: len(samples) for name, samples in split.items()}
    validate_split_counts(counts)
    records = json.loads((DATA / "split_records.json").read_text(encoding="utf-8"))
    if route == "regular":
        model = train_projection(folder, base.DeconvolutionTransformer(**base.BASE_CONFIG), split)
        starting = folder / "phase2_initial.pt"
    else:
        starting = base.BASE_CHECKPOINT
        model = base.load_base_model(starting)

    result = fit(folder, "phase2", split, math.inf, kind="base", model=model)
    checkpoint = torch.load(folder / "phase2/best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model"])
    if result["best_epoch"] != checkpoint["epoch"]:
        raise RuntimeError("Selected checkpoint and validation history disagree.")
    export_model(folder / "final_model.pt", model, result["best_epoch"], result["best"],
                 test=result["test"], from_initialization=str(starting))
    summary = dict(route=route, initialization=str(starting), dataset=str(DATA), counts=counts,
                   seed=SEED, flush_subnormals=flush_subnormals,
                   phase1_policy=PHASE1 if route == "regular" else None,
                   phase2_lr=PHASE2_LR, phase2_policy=POLICY, expression_weight=base.EXPRESSION_WEIGHT,
                   result={k:v for k,v in result.items() if k != "epochs"},
                   test_scenarios=scenarios(model, split["Test"], records["Test"]))
    write_json(folder / "summary.json", summary)
    write_json(status, dict(state="complete", updated=stamp(), best_epoch=result["best_epoch"]))


def compare(output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    groups = {r: json.loads((output/r/"summary.json").read_text(encoding="utf-8")) for r in ("regular", "warm")}
    if groups["regular"]["counts"] != groups["warm"]["counts"]:
        raise ValueError("The runs did not use the same split sizes.")
    regular, warm = (groups[r]["result"] for r in groups)
    metrics = ("loss", "proportion_mae_pp", "expression_rmse")
    diff = {s: {m: warm[s][m]-regular[s][m] for m in metrics} for s in ("best", "test")}
    write_json(output / "comparison.json", dict(routes=groups, warm_minus_regular=diff))
    fig, axes = plt.subplots(2, 1, figsize=(9, 6.5), layout="constrained", sharex=True)
    for route, label, color in (("regular", "Fresh two-stage", "#176B92"), ("warm", "Existing weights", "#B64D2E")):
        h = json.loads((output/route/"phase2/history.json").read_text(encoding="utf-8"))
        epochs = [e["epoch"] for e in h["epochs"]]
        axes[0].plot(epochs, [e["training_loss"] for e in h["epochs"]], label=label, color=color)
        axes[1].plot([0, *epochs], [h["initial"]["loss"], *(e["validation"]["loss"] for e in h["epochs"])],
                     label=label, color=color)
        axes[1].plot(h["best_epoch"], h["best"]["loss"], marker="o", color=color)
    for ax, name in zip(axes, ("Training loss", "Validation loss"), strict=True):
        ax.set_ylabel(name)
        ax.grid(alpha=.22)
        ax.legend()
    axes[1].set_xlabel("Stage-two epoch")
    fig.savefig(output/"loss_curves.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("route", choices=("regular", "warm", "compare"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive.")
    if args.route == "compare":
        compare(args.output)
    else:
        run(args.output, args.route, args.threads)


if __name__ == "__main__":
    main()
