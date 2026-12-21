"""Compare clean ACC and fully matched test bulks using E1D0."""

from final_code.paths import EXPERIMENTS, MODEL_DIR, PROJECT

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
import torch

HERE = Path(__file__).resolve().parent
ACC_INPUT = EXPERIMENTS / "acc_bulk_experiment" / "e1d0"
SAMPLES = PROJECT / "train_sample"
MANIFEST = SAMPLES / "manifest.json"
CHECKPOINT = MODEL_DIR / "L_E1D0.pt"
METRICS_FILE = "per_bulk_unweighted_metrics.csv"

from final_code.deconvolution.predict import load_model
from final_code.preparation.split_dataset import choose_splits


def table(path):
    return pd.read_csv(path, sep="\t", index_col=0)


def tensor(values):
    return torch.from_numpy(np.ascontiguousarray(values, dtype=np.float32))


@torch.inference_mode()
def evaluate(model, folder, bulk_path, truth_file, *, prediction_output=None):
    bulk = table(bulk_path)
    nmf = table(folder / "nmfExpr.txt").loc[bulk.index]
    reference = table(folder / "referenceExpr.txt").loc[bulk.index]
    pairs = table(folder / "pairingMatrix.txt").loc[nmf.columns, reference.columns]
    result = model(tensor(nmf.to_numpy().T), tensor(reference.to_numpy().T),
                   tensor(pairs.to_numpy()), tensor(bulk.to_numpy().T))
    p, w = result.proportions.numpy().T, result.refined_profiles.numpy().T
    assert np.isfinite(p).all() and np.isfinite(w).all() and np.allclose(p.sum(axis=0), 1)
    true = table(folder / "trueExpr.txt").loc[bulk.index]
    if prediction_output is not None:
        row, col = linear_sum_assignment(cdist(nmf.to_numpy().T, true.to_numpy().T))
        assert np.array_equal(row, np.arange(len(nmf.columns)))
        order = pd.Index(true.columns[col])
        pd.DataFrame(np.eye(len(col), dtype=int)[:, np.argsort(col)], index=nmf.columns,
                     columns=true.columns).to_csv(prediction_output / "truthPairingMatrix.txt", sep="\t")
    else:
        truth_pair = table(folder / "truthPairingMatrix.txt").loc[nmf.columns, true.columns]
        assert (truth_pair.sum(axis=0) == 1).all() and (truth_pair.sum(axis=1) == 1).all()
        order = pd.Index(truth_pair.idxmax(axis=1))
    target_p = table(folder / "bulkRatio.txt" if prediction_output is not None else folder / "trueRatio.txt")
    target_p = target_p.loc[order, bulk.columns].to_numpy()
    assert np.allclose(target_p.sum(axis=0), 1) and (target_p >= 0).all()
    with np.load(truth_file, allow_pickle=False) as replayed:
        np.testing.assert_array_equal(replayed["genes"], bulk.index)
        np.testing.assert_array_equal(replayed["bulks"], bulk.columns)
        cell_order = pd.Index(replayed["cell_types"]).get_indexer(order)
        assert (cell_order >= 0).all() and len(cell_order) == len(replayed["cell_types"])
        target_w = replayed["expression"][:, :, cell_order]
    # The prediction is shared across the batch. Score it against the separately
    # sampled profiles for each bulk, with equal weight per gene and cell type.
    expression_mae = np.abs(w[:, None, :] - target_w).mean(axis=(0, 2))
    mean_true_expression = target_w.mean(axis=(0, 2))
    assert (mean_true_expression > 0).all()
    if prediction_output is not None:
        pd.DataFrame(w, index=bulk.index, columns=order).to_csv(prediction_output / "e1d0Expr.txt", sep="\t")
        pd.DataFrame(p, index=order, columns=bulk.columns).to_csv(prediction_output / "e1d0Ratio.txt", sep="\t")
    return pd.DataFrame(
        dict(bulk=bulk.columns, proportion_mae_pp=100 * np.abs(p - target_p).mean(axis=0),
             expression_mae=expression_mae,
             unweighted_relative_expression_mae_pct=100 * expression_mae / mean_true_expression)
    )


def score(acc_input, output, deconv_python, dataset=None, checkpoint=CHECKPOINT):
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="external_tissue_truth_") as temporary:
        command = [deconv_python, "-B", "-m", "final_code.preparation.replay_external_tissue_profiles",
                   str(acc_input.resolve()), temporary]
        if dataset is not None:
            command.extend(("--dataset", str(dataset.resolve())))
        subprocess.run(command, cwd=PROJECT, check=True)
        evaluate_cohorts(acc_input, output, Path(temporary), dataset, checkpoint)


def evaluate_cohorts(acc_input, output, truth, dataset=None, checkpoint=CHECKPOINT, *, model_loader=load_model):
    torch.set_num_threads(2)
    model = model_loader("E1D0", checkpoint)
    acc = evaluate(model, acc_input, acc_input / "bulk.txt", truth / "ACC.npz", prediction_output=output)
    if dataset is None:
        manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
        splits = choose_splits(manifest["records"])
    else:
        splits = json.loads((dataset / "split_records.json").read_text(encoding="utf-8"))
    test = splits["Test"]
    rows = []
    for index, row in enumerate(test, 1):
        if row["replicate"] != "without_noise" or row["scenario"] != "regular":
            continue
        batch = f"T{index:03d}"
        if dataset is None:
            folder = SAMPLES / row["path"]
            bulk = Path(manifest["bulk_root"]) / row["path"] / manifest["bulk_file"]
        else:
            folder = dataset / "Test" / batch
            bulk = folder / "bulk.txt"
        rows.append(evaluate(model, folder, bulk, truth / f"{batch}.npz").assign(batch=batch, tissue=row["tissue"]))
    score = pd.concat(rows, ignore_index=True)
    assert len(acc) == 100 and score.groupby("batch").size().eq(100).all()
    result = pd.concat([acc.assign(cohort="ACC", batch="ACC", tissue="Anterior_Cingulate_Cortex"),
                        score.assign(cohort="Test")], ignore_index=True)
    result.to_csv(output / METRICS_FILE, index=False)
    columns = ["proportion_mae_pp", "expression_mae", "unweighted_relative_expression_mae_pct"]
    print(result.groupby("cohort")[columns].median().to_string(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--acc-input", type=Path, default=ACC_INPUT)
    parser.add_argument("--output", type=Path, default=HERE / "acc_results")
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--deconv-python", default=os.environ.get("COURSE_DECONV_PYTHON", sys.executable))
    args = parser.parse_args()
    score(args.acc_input, args.output, args.deconv_python, args.dataset, args.checkpoint)
