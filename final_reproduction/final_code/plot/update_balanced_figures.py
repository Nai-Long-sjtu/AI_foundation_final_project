"""Re-evaluate the six statistical figures on the balanced test split."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from shutil import copy2
import subprocess
import sys

import numpy as np
import pandas as pd
import torch

from final_code.paths import PROJECT, EXPERIMENTS, FINAL_CODE
from final_code.preparation.balanced_split import OUTPUT as DATA
from final_code.deconvolution.models.train import read_sample, predict, write_json, stamp
from final_code.deconvolution.models.cell_data import with_cells
from final_code.deconvolution.predict import load_model, WEIGHTS
from final_code.external_methods.prepare import build_cases
from .common import plt, setup
from .comparisons import architecture_comparison, diptych, method_comparison, expression_comparison, noise_figure
from .external_tissue import external_tissue_comparison
from .export_inputs import donor_expression_mae


OUTPUT = EXPERIMENTS / "balanced_figure_evaluation"
MODELS = ("E1D0", "E1D1", "E2D0", "E2D1", "single-cell", "bulk")
DISPLAY = {"single-cell": "Single-cell input", "bulk": "Bulk input"}
FIGURES = PROJECT / "final_figure"
INPUTS = FINAL_CODE / "plot/inputs"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def add(scores, name, proportion, expression):
    target = scores.setdefault(name, [[], []])
    target[0].extend(np.asarray(proportion).tolist())
    target[1].extend(np.asarray(expression).tolist())


@torch.inference_mode()
def learned(cases, dataset, cache, output, weights=WEIGHTS, models=MODELS, *, model_loader=load_model):
    test = [read_sample(dataset / "Test" / key) for key in cases.id]
    if "single-cell" in models:
        cached = with_cells({"Test": test}, cache, float("inf"), dataset=dataset)["Test"]
    metrics = {scene: {} for scene in cases.scene.unique()}
    unknown = {}
    for name in models:
        model = model_loader(name, weights[name])
        assert model.proportion_normalization == "clip_normalize"
        for case, sample in zip(cases.itertuples(), cached if name == "single-cell" else test, strict=True):
            result = predict(model, sample)
            p = 100 * (result.proportions - sample.ratio).abs().numpy()
            e = (result.refined_profiles - sample.expression).abs().mean(dim=1).numpy()
            add(metrics[case.scene], DISPLAY.get(name, name), p.mean(axis=1), e)
            if case.scene == "cross_donor_unknown" and name == "E1D0":
                truth_names = pd.read_csv(Path(case.folder) / "truthPairingMatrix.txt", sep="\t", index_col=0).idxmax(axis=1)
                index = truth_names.tolist().index(case.missing)
                add(unknown, name, p[:, index], [e[index]])
    write_json(output, dict(metrics=metrics, unknown=unknown))


def solver_scores(cases, dataset, directory, metrics, unknown):
    for case in cases.itertuples():
        sample = read_sample(dataset / "Test" / case.id)
        names = pd.read_csv(Path(case.folder) / "truthPairingMatrix.txt", sep="\t", index_col=0).idxmax(axis=1)
        truth_p, truth_e = sample.ratio.numpy(), sample.expression.numpy()
        with np.load(directory / f"{case.id}.npz") as data:
            for name, key in (("NMF", "nmf"), ("Alternating solver", "solver")):
                p = 100 * np.abs(data[f"{key}_p"] - truth_p)
                e = np.abs(data[f"{key}_w"] - truth_e).mean(axis=1)
                add(metrics[case.scene], name, p.mean(axis=1), e)
                if case.scene == "cross_donor_unknown" and name == "Alternating solver":
                    index = names.tolist().index(case.missing)
                    add(unknown, name, p[:, index], [e[index]])


@torch.inference_mode()
def noise_scores(cases, directory, output, checkpoint=None, *, model_loader=load_model):
    from final_code.deconvolution.balanced_numerical_evaluation import LEVELS, NOISE_SEED
    from final_code.deconvolution.score_architectures import table
    from final_code.deconvolution.predict import tensor
    model = model_loader("E1D0", checkpoint)
    rows = []
    selected = cases[cases.replicate == "without_noise"]
    for case in selected.itertuples():
        bulk = table(case.bulk)
        x = bulk.to_numpy()
        folder = Path(case.folder)
        truth = table(folder / "trueExpr.txt").loc[bulk.index]
        ratio = table(folder / "trueRatio.txt").loc[truth.columns, bulk.columns]
        refs = tensor(table(folder / "referenceExpr.txt").loc[bulk.index].to_numpy().T)
        rms = np.sqrt(np.mean(x**2))
        draws = [np.random.default_rng(np.random.SeedSequence([NOISE_SEED, int(case.id[1:]), repeat]))
                 .normal(size=x.shape) for repeat in range(3)]
        with np.load(directory / f"{case.id}.npz") as cache:
            for w, pair, order, level, repeat in zip(cache["profiles"], cache["pairs"], cache["truth_order"],
                                                     cache["level"], cache["repeat"], strict=True):
                noisy = (x + level * rms * draws[repeat]).clip(0)
                result = model(tensor(w), refs, tensor(pair), tensor(noisy.T))
                rows.append(dict(batch=case.id, sigma_over_rms=level, replicate=repeat,
                                 proportion_mae_pp=100 * np.abs(result.proportions.numpy()[:, order].T - ratio.to_numpy()).mean(),
                                 expression_mae=np.abs(result.refined_profiles.numpy()[order].T - truth.to_numpy()).mean()))
    by_batch = pd.DataFrame(rows)
    by_batch.to_csv(output / "noise_by_batch.csv", index=False)
    result = []
    for level, entries in by_batch.groupby("sigma_over_rms"):
        groups = entries.groupby("batch")[["proportion_mae_pp", "expression_mae"]].mean()
        assert len(groups) == len(selected)
        row = dict(scene="overall", sigma_over_rms=level, batches=len(groups), runs=len(entries))
        for key in groups:
            series = groups[key]
            row.update({key: series.median(), f"{key}_q25": series.quantile(.25), f"{key}_q75": series.quantile(.75)})
        result.append(row)
    result = pd.DataFrame(result)
    assert len(result) == len(LEVELS)
    result.to_csv(output / "noise.csv", index=False)
    return result


def run(output, dataset, deconv_python, rscript, cells_cache=None):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    output.mkdir(parents=True, exist_ok=True)
    signature = dict(records=sha256((dataset / "split_records.json").read_bytes()).hexdigest(),
                     weights={name: sha256(path.read_bytes()).hexdigest() for name, path in WEIGHTS.items()})
    config = output / "config.json"
    if config.exists() and read_json(config) != signature:
        raise RuntimeError("The dataset or checkpoints have changed since the evaluation began.")
    write_json(config, signature)
    status = output / "status.json"
    cases = build_cases(dataset)
    cases_file = output / "cases.tsv"
    cases.to_csv(cases_file, sep="\t", index=False)
    scenes = dict(Counter(cases.scene))
    assert len(cases) == 104
    figures = output / "figures"
    figures.mkdir(exist_ok=True)
    setup()

    def update(stage):
        write_json(status, dict(state=stage, updated=stamp()))
        print(stage, flush=True)

    def run_module(interpreter, module, *args):
        subprocess.run([str(interpreter), "-B", "-u", "-m", module, *map(str, args)], cwd=PROJECT, check=True)

    update("attention")
    learned_scores = output / "attention.json"
    if not learned_scores.is_file():
        cells_cache = cells_cache or output / "cells_cache"
        if not (cells_cache / "complete.json").is_file() or any(
            not (cells_cache / f"Test_{key}.npy").is_file() for key in cases.id
        ):
            run_module(deconv_python, "final_code.deconvolution.models.cell_data",
                       "--dataset", dataset, "--cache", cells_cache)
        learned(cases, dataset, cells_cache, learned_scores)
    results = read_json(learned_scores)
    metrics, unknown = results["metrics"], results["unknown"]
    architecture_comparison(metrics, scenes, figures)
    copy2(figures / "3.compare_architecture.png", FIGURES / "3.compare_architecture.png")

    update("solver")
    solver = output / "solver"
    run_module(deconv_python, "final_code.deconvolution.balanced_numerical_evaluation", "solver", cases_file, solver, "--workers", 2)
    solver_scores(cases, dataset, solver, metrics, unknown)
    diptych(metrics, scenes, figures)
    copy2(figures / "2.compare_base.png", FIGURES / "2.compare_base.png")

    update("external_tissue")
    acc = output / "acc"
    if not (acc / "per_bulk_unweighted_metrics.csv").is_file():
        run_module(sys.executable, "final_code.deconvolution.compare_e1d0", "--dataset", dataset,
                   "--output", acc, "--deconv-python", deconv_python)
    tissue = pd.read_csv(acc / "per_bulk_unweighted_metrics.csv")
    with plt.rc_context():
        plt.rcdefaults()
        external_tissue_comparison(tissue[tissue.cohort.eq("Test")], tissue[tissue.cohort.eq("ACC")], figures)
    copy2(figures / "7.external_tissue.png", FIGURES / "7.external_tissue.png")

    update("external_methods")
    methods = output / "external_methods"
    if not (methods / "scores.json").exists():
        run_module(deconv_python, "final_code.external_methods.balanced_benchmark", methods, cases_file,
                   "--rscript", rscript, "--workers", 2)
    external = read_json(methods / "scores.json")
    for scene, values in external["metrics"].items():
        metrics[scene].update(values)
    unknown.update(external["unknown"])
    original = donor_expression_mae(cases[cases.scene == "cross_donor"])
    method_comparison(metrics, scenes, figures)
    expression_comparison(metrics, scenes, original, unknown, figures)
    copy2(figures / "4.compare_method_proportion.png", FIGURES / "4.compare_method_proportion.png")
    copy2(figures / "5.compare_method_expression.png", FIGURES / "5.compare_method_expression.png")

    update("noise")
    noise_dir = output / "noise"
    run_module(deconv_python, "final_code.deconvolution.balanced_numerical_evaluation", "noise", cases_file, noise_dir, "--workers", 2)
    noise = noise_scores(cases, noise_dir, output)
    noise_figure(noise, figures)
    copy2(figures / "6.noise.png", FIGURES / "6.noise.png")

    snapshot = read_json(INPUTS / "comparisons.json")
    snapshot.update(metrics=metrics, scenes=scenes, original_expression_mae=original, unknown_expression_errors=unknown)
    write_json(INPUTS / "comparisons.json", snapshot)
    copy2(output / "noise.csv", INPUTS / "noise.csv")
    copy2(acc / "per_bulk_unweighted_metrics.csv", INPUTS / "external_tissue.csv")
    update("complete")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--dataset", type=Path, default=DATA)
    parser.add_argument("--deconv-python", required=True, type=Path)
    parser.add_argument("--rscript", required=True, type=Path)
    parser.add_argument("--cells-cache", type=Path)
    args = parser.parse_args()
    run(args.output.resolve(), args.dataset.resolve(), args.deconv_python, args.rscript,
        args.cells_cache.resolve() if args.cells_cache else None)
