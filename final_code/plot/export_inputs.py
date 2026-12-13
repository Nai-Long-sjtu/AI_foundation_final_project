"""Export the numeric inputs of the seven figures from project evaluation outputs."""

import argparse
import json
from pathlib import Path
from shutil import copy2

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from final_code.deconvolution.score_architectures import score_architectures
from final_code.paths import EXPERIMENTS, EXTERNAL_EXPERIMENT, FINAL_CODE, PROJECT
from final_code.preparation.split_dataset import choose_splits
from .common import SCENES


BENCHMARK = EXTERNAL_EXPERIMENT
SAMPLES = PROJECT / "train_sample"
CASES = ("T012", "T096", "T036")
DEFAULT_OUTPUT = FINAL_CODE / "plot" / "inputs"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def table(path):
    return pd.read_csv(path, sep="\t", index_col=0)


def evaluation_records(manifest):
    selected = choose_splits(manifest["records"])["Test"]
    held_out = [
        record for record in manifest["records"]
        if record.get("dataset_extension") == "cross_donor_overlap"
        and record["eligible_existing_split"] is None
    ]
    return selected, held_out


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


def benchmark_metrics(benchmark):
    metrics = read_json(benchmark / "results" / "mae.json")
    additional = read_json(benchmark / "additional" / "benchmark_mae.json")
    for scene, variants in metrics.items():
        assert variants.keys().isdisjoint(additional[scene])
        variants.update(additional[scene])
        for label, key in {
            "E1D0": "L_E1D0", "Alternating solver": "Solver 0.005",
            "Single-cell input": "单细胞 10 · 2+14", "Bulk input": "Encoder bulk 10",
        }.items():
            variants[label] = variants[key]
    return metrics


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


def export(output, benchmark, unknown_scores, noise_summary, external_tissue):
    cases = pd.read_csv(benchmark / "cases.tsv", sep="\t")
    scenes = cases.groupby("scene").size().to_dict()
    assert scenes == {"regular": 7, "masked": 7, "cross_donor": 23, "cross_donor_unknown": 19}
    metrics = benchmark_metrics(benchmark)
    score_architectures(metrics, cases)
    split, held_out = evaluation_records(read_json(SAMPLES / "manifest.json"))
    records = {f"T{i:03d}": record for i, record in enumerate([*split, *held_out], start=1)}
    pairing = []
    for test_id in CASES:
        record = records[test_id]
        rmse, rows, columns, n_matched = paired_rmse_data(SAMPLES / record["path"])
        bulk, ref = record["bulk_donor"], record["reference_donor"]
        donors = bulk if bulk == ref else f"{bulk} to {ref}"
        pairing.append(dict(
            id=test_id, title=f"{record['tissue'].replace('_', ' ')} / {donors}",
            subtitle=f"{test_id}  |  {SCENES[record['scenario']]}",
            rmse=rmse.tolist(), rows=list(rows), columns=list(columns), matches=n_matched,
        ))
    unknown = read_json(unknown_scores)
    assert unknown["batches"] == cases.loc[cases.scene.eq("cross_donor_unknown"), "id"].tolist()
    original = donor_expression_mae(cases[cases.scene.eq("cross_donor")])
    method_names = {
        "NMF", "Alternating solver", "E1D0", "E1D1", "E2D0", "E2D1", "Single-cell input", "Bulk input",
        "MuSiC", "BayesPrism", "DWLS", "PREDE", "SECRET", "EPIC", "Dual Simplex", "CDSeqR",
    }
    selected = {scene: {name: [np.asarray(errors).tolist() for errors in values]
                        for name, values in methods.items() if name in method_names}
                for scene, methods in metrics.items()}
    output.mkdir(parents=True, exist_ok=True)
    (output / "comparisons.json").write_text(json.dumps({
        "scenes": scenes, "metrics": selected, "pairing": pairing, "original_expression_mae": original,
        "unknown_expression_errors": {name: data for name, data in unknown["errors"].items() if name in method_names},
    }, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    copy2(noise_summary, output / "noise.csv")
    copy2(external_tissue, output / "external_tissue.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--benchmark", type=Path, default=BENCHMARK)
    parser.add_argument("--unknown-scores", type=Path, default=BENCHMARK / "results" / "unknown_type_mae.json")
    parser.add_argument("--noise-summary", type=Path, default=EXPERIMENTS / "noise_experiment" / "e1d0_summary.csv")
    parser.add_argument("--external-tissue", type=Path,
                        default=EXPERIMENTS / "acc_bulk_experiment" / "e1d0" / "per_bulk_metrics.csv")
    args = parser.parse_args()
    export(args.output, args.benchmark, args.unknown_scores, args.noise_summary, args.external_tissue)
