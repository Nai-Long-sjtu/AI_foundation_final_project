"""Rebuild the eight figures using only the final experiment's data and checkpoints."""

import argparse
import json
from pathlib import Path
from shutil import copy2
import subprocess
import sys

import pandas as pd
import torch

from final.prepare_dataset import ROOT, DATASET
from final_code.paths import PROJECT
from final_code.plot.common import setup, plt
from final_code.plot.pairing import pairing_comparison
from final_code.plot.export_inputs import donor_expression_mae, paired_rmse_data
from final_code.plot.update_balanced_figures import learned, solver_scores, noise_scores
from final_code.plot.ablation import evaluate as ablation_scores, draw as ablation_figure
from final_code.plot.comparisons import diptych, expression_comparison, method_comparison, noise_figure
from final_code.plot.external_tissue import external_tissue_comparison
from final_code.plot.render import render
from final_code.plot.mean_summary import summarize


RESULTS = ROOT / "results/evaluation"
INPUTS = ROOT / "plot_inputs"
FIGURES = ROOT / "figure"
MODEL = ROOT / "model"
WEIGHTS = {**{name: MODEL / f"L_{name}.pt" for name in ("E1D0", "E1D1", "E2D0", "E2D1")},
           "bulk": MODEL / "bulk_input.pt", "single-cell": MODEL / "single_cell_input.pt"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    path.write_text(json.dumps(value, allow_nan=False), encoding="utf-8")


def pairing():
    """Use the same three biological examples with the new batch matrices."""
    examples = (
        ("Train/T157", "Pancreas / TSP9", "Same donor, full match"),
        ("Train/T363", "Prostate / TSP8 to TSP25", "Cross-donor, full match"),
        ("Validation/T016", "Eye / TSP15 to TSP5", "Cross-donor, unknown type"),
    )
    rows = []
    for relative, title, subtitle in examples:
        matrix, components, cell_types, count = paired_rmse_data(DATASET / relative)
        rows.append(dict(title=title, subtitle=subtitle, rmse=matrix.tolist(),
                         rows=components.tolist(), columns=cell_types.tolist(), matches=count))
    INPUTS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    write(INPUTS / "pairing.json", rows)
    with plt.rc_context():
        setup()
        pairing_comparison(rows, FIGURES)
    return rows


def run(available=False):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    pairing_data = pairing()
    cases = pd.read_csv(RESULTS / "cases.tsv", sep="\t", keep_default_na=False)
    scenes = cases.groupby("scene").size().to_dict()
    status = RESULTS / "figure_status.json"
    write(status, dict(state="attention"))
    attention = RESULTS / ("attention_E1D0.json" if available else "attention.json")
    if not attention.is_file():
        selected = ("E1D0",) if available else tuple(WEIGHTS)
        learned(cases, DATASET, PROJECT / "assets/cells_cache", attention, WEIGHTS, selected)
    snapshot = read(attention)
    metrics, unknown = snapshot["metrics"], snapshot["unknown"]
    solver_scores(cases, DATASET, RESULTS / "solver", metrics, unknown)
    external = read(RESULTS / "external_methods/scores.json")
    for scene, values in external["metrics"].items():
        metrics[scene].update(values)
    unknown.update(external["unknown"])
    original = donor_expression_mae(cases[cases.scene.eq("cross_donor")])
    write(INPUTS / ("comparisons_partial.json" if available else "comparisons.json"),
          dict(metrics=metrics, scenes=scenes, pairing=pairing_data, original_expression_mae=original,
               unknown_expression_errors=unknown))
    if available:
        with plt.rc_context():
            setup()
            diptych(metrics, scenes, FIGURES)
            method_comparison(metrics, scenes, FIGURES)
            expression_comparison(metrics, scenes, original, unknown, FIGURES)
    write(status, dict(state="noise"))
    if not (RESULTS / "noise.csv").is_file() or not (RESULTS / "noise_by_batch.csv").is_file():
        noise_scores(cases, RESULTS / "noise", RESULTS, WEIGHTS["E1D0"])
    copy2(RESULTS / "noise.csv", INPUTS / "noise.csv")
    write(status, dict(state="external_tissue"))
    acc = RESULTS / "acc"
    if not (acc / "per_bulk_unweighted_metrics.csv").is_file():
        from final_code.deconvolution.compare_e1d0 import evaluate_cohorts
        acc.mkdir(parents=True, exist_ok=True)
        evaluate_cohorts(PROJECT / "assets/acc", acc, PROJECT / "assets/acc_truth", DATASET, WEIGHTS["E1D0"])
    copy2(acc / "per_bulk_unweighted_metrics.csv", INPUTS / "external_tissue.csv")
    write(status, dict(state="ablation"))
    if not (INPUTS / "ablation.json").is_file():
        write(INPUTS / "ablation.json", ablation_scores(DATASET, MODEL))
    if available:
        with plt.rc_context():
            setup()
            noise_figure(pd.read_csv(INPUTS / "noise.csv"), FIGURES)
            ablation_figure(read(INPUTS / "ablation.json"), FIGURES)
        with plt.rc_context():
            tissue = pd.read_csv(INPUTS / "external_tissue.csv")
            external_tissue_comparison(tissue[tissue.cohort.eq("Test")], tissue[tissue.cohort.eq("ACC")], FIGURES)
        write(status, dict(state="waiting_for_architecture_models"))
        print("Seven available figures complete.", flush=True)
        return
    render(INPUTS, FIGURES)
    summarize(INPUTS, RESULTS / "noise_by_batch.csv", FIGURES / "figure_2_to_8_means.csv")
    assert len(list(FIGURES.glob("*.png"))) == 8
    write(status, dict(state="complete"))
    print("All eight figures complete.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairing-only", action="store_true")
    parser.add_argument("--available", action="store_true")
    args = parser.parse_args()
    if args.pairing_only:
        pairing()
    else:
        run(args.available)
