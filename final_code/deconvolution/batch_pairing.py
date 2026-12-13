"""Decompose the prepared mixtures and write their reference and truth assignments."""

import argparse
import json
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

from final_code.preparation.bulk_generation.generate_bulk import write_table
from final_code.preparation.bulk_generation.generate_train_samples import (
    MIXTURES, REFERENCE_FILE, TRUE_EXPRESSION_FILE, TRUE_RATIO_FILE,
)
from .NMF import nmf
from .NMF.generate_pairing_rmse_heatmap import MAX_ITERATIONS, RETRY_ITERATIONS, SEED
from .NMF.pair_celltype import pair_rmse


NMF_FILE = "nmfExpr.txt"
INPUT_PAIR_FILE = "pairingMatrix.txt"
TRUTH_PAIR_FILE = "truthPairingMatrix.txt"


def read_table(path):
    return pd.read_csv(path, sep="\t", index_col=0)


def decompose(directory, row):
    """Create reference matches and an independent square truth assignment."""
    bulk = read_table(directory / "bulk.txt")
    reference = read_table(directory / REFERENCE_FILE)
    truth = read_table(directory / TRUE_EXPRESSION_FILE)
    ratio = read_table(directory / TRUE_RATIO_FILE)
    rank = len(truth.columns)
    if (
        bulk.shape != (800, len(MIXTURES)) or truth.columns.tolist() != row["bulk_types"]
        or reference.columns.tolist() != row["reference_types"]
        or not bulk.index.equals(truth.index) or not bulk.index.equals(reference.index)
        or not ratio.index.equals(truth.columns) or not ratio.columns.equals(bulk.columns)
        or not np.allclose(ratio.sum(axis=0), 1.0) or (ratio.to_numpy() <= 0).any()
    ):
        raise ValueError(f"Unexpected generated axes or compositions at {directory}")
    nmf.SEED = SEED
    matrix = np.ascontiguousarray(bulk.to_numpy().T)
    for limit in (MAX_ITERATIONS, RETRY_ITERATIONS, 80_000):
        nmf.NMF_MAX_ITER = limit
        with warnings.catch_warnings(record=True) as notices:
            warnings.simplefilter("always", ConvergenceWarning)
            _, profiles = nmf.fit_components(matrix, rank)
        if not any(issubclass(note.category, ConvergenceWarning) for note in notices):
            break
    else:
        raise RuntimeError(f"NMF did not converge at {directory}")

    names = [f"Component{i}" for i in range(1, rank + 1)]
    reference_distances = cdist(profiles.T, reference.to_numpy().T) / np.sqrt(len(bulk))
    pairs = pair_rmse(reference_distances)
    input_pairs = np.zeros((rank, len(reference.columns)), dtype=int)
    for component, index, _ in pairs:
        input_pairs[component, index] = 1

    truth_distances = cdist(profiles.T, truth.to_numpy().T) / np.sqrt(len(bulk))
    truth_rows, truth_cols = linear_sum_assignment(truth_distances)
    truth_pairs = np.zeros((rank, rank), dtype=int)
    truth_pairs[truth_rows, truth_cols] = 1
    truth_order = truth_pairs.argmax(axis=1)
    matched_labels = int(sum(truth.columns[truth_order[i]] == reference.columns[j] for i, j, _ in pairs))
    write_table(directory / NMF_FILE, "gene", bulk.index, names, profiles)
    write_table(directory / INPUT_PAIR_FILE, "component", names, reference.columns, input_pairs)
    write_table(directory / TRUTH_PAIR_FILE, "component", names, truth.columns, truth_pairs)
    return dict(
        components=rank, converged=True, iteration_limit=limit,
        paired_components=len(pairs), unpaired_components=rank - len(pairs),
        unpaired_references=len(reference.columns) - len(pairs),
        input_pairs_agreeing_with_truth_labels=matched_labels,
        input_pairs_disagreeing_with_truth_labels=len(pairs) - matched_labels,
    )


def decompose_dataset(source, output):
    if output.exists():
        raise FileExistsError(output)
    source = source.resolve()
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    bulk_root = Path(manifest.get("bulk_root", source))
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".decompose_") as temp, threadpool_limits(1):
        stage = Path(temp) / "paired"
        stage.mkdir()
        for record in manifest["records"]:
            folder = stage / record["path"]
            folder.mkdir(parents=True)
            for name in (REFERENCE_FILE, TRUE_RATIO_FILE, TRUE_EXPRESSION_FILE):
                copy2(source / record["path"] / name, folder / name)
            copy2(bulk_root / record["path"] / manifest.get("bulk_file", "bulk.txt"), folder / "bulk.txt")
            record["nmf"] = decompose(folder, record)
        manifest.update(bulk_root=str(output.resolve()), bulk_file="bulk.txt", nmf_seed=SEED,
                        nmf_expression_file=NMF_FILE, pairing_matrix_file=INPUT_PAIR_FILE,
                        truth_pairing_matrix_file=TRUTH_PAIR_FILE)
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        stage.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    decompose_dataset(args.source, args.output)
