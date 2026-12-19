"""Train E1D0 from scratch with clipped, sum-normalized proportion scores."""

import argparse
from pathlib import Path

import numpy as np
import torch

from final_code.deconvolution.predict import load_model
from final_code.paths import EXPERIMENTS
from final_code.preparation.split_dataset import SPLITS
from .model_variants import base
from .train import DATA, POLICY, SEED, evaluate, fit, predict, read_sample, stamp, validate_split_counts, write_json
from .train_base_initializations import PHASE1, export_model, train_projection


OUTPUT = EXPERIMENTS / "e1d0_clip_normalize"
NORMALIZATION = "clip_normalize"


@torch.inference_mode()
def test_metrics(model, samples):
    metrics = evaluate(model, samples)
    absolute_errors = []
    empty_rows = rows = 0
    for sample in samples:
        result = predict(model, sample)
        proportions = result.proportions
        if (not torch.isfinite(proportions).all() or (proportions < 0).any()
                or not torch.allclose(proportions.sum(dim=-1), torch.ones_like(proportions[:, 0]))):
            raise RuntimeError("Expected finite, nonnegative proportions summing to one.")
        absolute_errors.append((result.refined_profiles - sample.expression).abs().mean().item())
        empty_rows += (result.scores.amax(dim=-1) <= 0).sum().item()
        rows += len(proportions)
    return dict(**metrics, expression_mae=float(np.mean(absolute_errors)),
                all_nonpositive_bulk_rows=empty_rows, total_bulk_rows=rows)


def run(output, threads):
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    torch.set_flush_denormal(True)
    torch.manual_seed(SEED)
    output.mkdir(parents=True, exist_ok=True)
    status = output / "status.json"
    if (output / "summary.json").exists():
        return
    write_json(status, dict(state="loading_splits", updated=stamp()))
    split = {name: [read_sample(path) for path in sorted((DATA / name).glob("T*"))] for name in SPLITS}
    counts = {name: len(samples) for name, samples in split.items()}
    validate_split_counts(counts)

    model = base.DeconvolutionTransformer(
        encoder_layers=1, bulk_attention=False, proportion_normalization=NORMALIZATION,
    )
    model = train_projection(output, model, split)
    result = fit(output, "phase2", split, float("inf"), kind="E1D0", model=model)
    best = torch.load(output / "phase2" / "best.pt", map_location="cpu", weights_only=True)
    if result["best_epoch"] != best["epoch"]:
        raise RuntimeError("Selected checkpoint and validation history disagree.")
    model.load_state_dict(best["model"], strict=True)
    test = test_metrics(model, split["Test"])
    export_model(output / "final_model.pt", model, best["epoch"], best["validation"], test=test)
    original_test = test_metrics(load_model("E1D0"), split["Test"])
    summary = dict(model="E1D0", proportion_normalization=NORMALIZATION, seed=SEED, counts=counts,
                   phase1_policy=PHASE1, phase2_policy=POLICY, best_epoch=best["epoch"],
                   last_epoch=result["last_epoch"], validation=best["validation"], test=test,
                   original_simplex_test=original_test)
    write_json(output / "summary.json", summary)
    write_json(status, dict(state="complete", updated=stamp(), best_epoch=best["epoch"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive.")
    run(args.output, args.threads)
