"""Summarize the medians of the observations plotted in figures 2–8."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .ablation import MODELS as ABLATION_MODELS
from .common import ARCH_COLORS, COMPARISON_SCENES, METRICS, METHOD_LABELS, MISSING_PROPORTION_METHODS
from .comparisons import BASE_METHODS, FULL_EXPRESSION_METHODS, FULL_PROPORTION_METHODS, UNKNOWN_EXPRESSION_METHODS


def summarize(inputs, noise_by_batch, output, *, ablation_models=ABLATION_MODELS, statistic="median"):
    snapshot = json.loads((inputs / "comparisons.json").read_text(encoding="utf-8"))
    metrics = snapshot["metrics"]
    rows = []
    reducer = {"mean": np.mean, "median": np.median}[statistic]

    def add(figure, panel, scene, method, metric, values, unit, sigma=None):
        values = np.asarray(values, dtype=float)
        if not values.size or not np.isfinite(values).all():
            raise ValueError(f"Invalid values for figure {figure}, {scene}, {method}, {metric}")
        rows.append(dict(figure=figure, panel=panel, scenario=scene, method=method, metric=metric,
                         noise_sd_over_rms=sigma, observation_unit=unit,
                         n_observations=values.size, **{statistic: float(reducer(values))}))

    units = ("bulk", "cell-type profile")
    for figure, methods in ((2, BASE_METHODS), (3, ARCH_COLORS)):
        for index, panel in enumerate("AB"):
            for scene, label in COMPARISON_SCENES.items():
                for method in methods:
                    display = METHOD_LABELS.get(method, method) if figure == 2 else method
                    add(figure, panel, label, display, METRICS[index], metrics[scene][method][index], units[index])

    for panel, (scene, label) in zip("ABCD", COMPARISON_SCENES.items(), strict=True):
        methods = MISSING_PROPORTION_METHODS if scene in ("masked", "cross_donor_unknown") else FULL_PROPORTION_METHODS
        for method in methods:
            add(4, panel, label, METHOD_LABELS.get(method, method), METRICS[0], metrics[scene][method][0], units[0])

    label = COMPARISON_SCENES["cross_donor"]
    add(5, "A", label, "Original", METRICS[1], snapshot["original_expression_mae"], units[1])
    for method in FULL_EXPRESSION_METHODS:
        add(5, "A", label, METHOD_LABELS.get(method, method), METRICS[1], metrics["cross_donor"][method][1], units[1])
    label = COMPARISON_SCENES["cross_donor_unknown"]
    for method in UNKNOWN_EXPRESSION_METHODS:
        add(5, "B", label, METHOD_LABELS.get(method, method), METRICS[1], metrics["cross_donor_unknown"][method][1], units[1])
    errors = snapshot["unknown_expression_errors"]
    for method in MISSING_PROPORTION_METHODS:
        if method in errors and errors[method][1]:
            add(5, "C", label, METHOD_LABELS.get(method, method), "Expression MAE (1 unknown type only)",
                errors[method][1], units[1])

    noise = pd.read_csv(noise_by_batch)
    for level, entries in noise.groupby("sigma_over_rms", sort=True):
        by_batch = entries.groupby("batch")[["proportion_mae_pp", "expression_mae"]].mean()
        for panel, metric, key in zip(("left", "right"), METRICS, ("proportion_mae_pp", "expression_mae"), strict=True):
            add(6, panel, "All clean test batches", "Attention Model", metric, by_batch[key], "batch", level)

    tissue = pd.read_csv(inputs / "external_tissue.csv")
    for panel, key, metric in (("A", "proportion_mae_pp", METRICS[0]),
                               ("B", "unweighted_relative_expression_mae_pct", "Unweighted relative expression MAE (%)")):
        for cohort, label in (("ACC", "Anterior cingulate cortex"), ("Test", "Test set")):
            add(7, panel, label, "Attention Model", metric, tissue.loc[tissue.cohort.eq(cohort), key], "bulk")

    ablation = json.loads((inputs / "ablation.json").read_text(encoding="utf-8"))["metrics"]
    for scene, label in COMPARISON_SCENES.items():
        for method, (display, _) in ablation_models.items():
            add(8, "", label, display, METRICS[0], ablation[scene][method][0], units[0])

    result = pd.DataFrame(rows)
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False, encoding="utf-8-sig")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--noise-by-batch", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = summarize(args.inputs, args.noise_by_batch, args.output)
    print(rows.groupby("figure").size().to_string())
