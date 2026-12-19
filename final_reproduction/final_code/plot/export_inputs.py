"""Export the seven figure inputs from the balanced-test evaluation."""

import argparse
import json
from pathlib import Path
from shutil import copy2

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from final_code.paths import EXPERIMENTS, FINAL_CODE, PROJECT
from final_code.preparation.balanced_split import OUTPUT as DATA


DEFAULT_OUTPUT = FINAL_CODE / "plot" / "inputs"
EVALUATION = EXPERIMENTS / "balanced_figure_evaluation"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def table(path):
    return pd.read_csv(path, sep="\t", index_col=0)


def paired_rmse_data(folder):
    nmf = table(folder / "nmfExpr.txt")
    refs = table(folder / "referenceExpr.txt").loc[nmf.index]
    pairs = table(folder / "pairingMatrix.txt").loc[nmf.columns, refs.columns].to_numpy()
    assert len(nmf) == 800 and np.isin(pairs, [0, 1]).all()
    assert (pairs.sum(axis=0) <= 1).all() and (pairs.sum(axis=1) <= 1).all()
    matched = sorted(zip(*np.nonzero(pairs)), key=lambda position: position[1])
    rmse = cdist(nmf.to_numpy().T, refs.to_numpy().T) / np.sqrt(len(nmf))
    rows = [r for r, _ in matched] + np.flatnonzero(pairs.sum(axis=1) == 0).tolist()
    columns = [c for _, c in matched] + np.flatnonzero(pairs.sum(axis=0) == 0).tolist()
    return rmse[np.ix_(rows, columns)], nmf.columns[rows], refs.columns[columns], len(matched)


def donor_expression_mae(cases):
    errors = []
    for case in cases.itertuples(index=False):
        folder = Path(case.folder)
        genes = table(case.bulk).index
        truth = table(folder / "trueExpr.txt").loc[genes]
        reference = table(folder / "referenceExpr.txt").loc[genes, truth.columns]
        assert len(genes) == 800 and truth.columns.is_unique and truth.shape[1] == case.rank
        errors.extend(np.abs(reference.to_numpy() - truth.to_numpy()).mean(axis=0))
    return errors


def export(output, evaluation, dataset):
    from .update_balanced_figures import solver_scores

    cases = pd.read_csv(evaluation / "cases.tsv", sep="\t", keep_default_na=False)
    scenes = cases.groupby("scene").size().to_dict()
    records = read_json(dataset / "split_records.json")["Test"]
    assert len(cases) == len(records) and scenes == pd.Series([r["scenario"] for r in records]).value_counts().to_dict()
    scores = read_json(evaluation / "attention.json")
    metrics, unknown = scores["metrics"], scores["unknown"]
    solver_scores(cases, dataset, evaluation / "solver", metrics, unknown)
    external = read_json(evaluation / "external_methods/scores.json")
    for scene, values in external["metrics"].items():
        metrics[scene].update(values)
    unknown.update(external["unknown"])
    pairing = read_json(DEFAULT_OUTPUT / "comparisons.json")["pairing"]
    for row in pairing:
        row["subtitle"] = row["subtitle"].split("|", 1)[-1].strip()
    snapshot = dict(scenes=scenes, metrics=metrics, pairing=pairing,
                    original_expression_mae=donor_expression_mae(cases[cases.scene.eq("cross_donor")]),
                    unknown_expression_errors=unknown)
    output.mkdir(parents=True, exist_ok=True)
    (output / "comparisons.json").write_text(json.dumps(snapshot, ensure_ascii=False, allow_nan=False),
                                            encoding="utf-8")
    copy2(evaluation / "noise.csv", output / "noise.csv")
    copy2(evaluation / "acc/per_bulk_unweighted_metrics.csv", output / "external_tissue.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--evaluation", type=Path, default=EVALUATION)
    parser.add_argument("--dataset", type=Path, default=DATA)
    args = parser.parse_args()
    export(args.output, args.evaluation, args.dataset)
