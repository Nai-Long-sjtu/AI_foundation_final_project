"""Compare clean ACC and fully matched test bulks using E1D0."""

from final_code.paths import EXPERIMENTS, MODEL_DIR, PROJECT

import argparse
import json
from pathlib import Path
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

from final_code.deconvolution.models.model_variants import base
from final_code.preparation.split_dataset import choose_splits


def table(path):
    return pd.read_csv(path, sep="\t", index_col=0)


def tensor(values):
    return torch.from_numpy(np.ascontiguousarray(values, dtype=np.float32))


@torch.inference_mode()
def evaluate(model, folder, bulk_path, *, prediction_output=None):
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
    target_w = true[order].to_numpy()
    # The decoder shares one refined spectrum per component across the batch.
    # Each bulk weights those profile errors by its true cell composition.
    assert np.allclose(target_p.sum(axis=0), 1) and (target_p >= 0).all()
    weighted_error = np.abs(w - target_w).mean(axis=0) @ target_p
    weighted_truth = target_w.mean(axis=0) @ target_p
    assert (weighted_truth > 0).all()
    if prediction_output is not None:
        pd.DataFrame(w, index=bulk.index, columns=order).to_csv(prediction_output / "e1d0Expr.txt", sep="\t")
        pd.DataFrame(p, index=order, columns=bulk.columns).to_csv(prediction_output / "e1d0Ratio.txt", sep="\t")
    return pd.DataFrame(
        dict(bulk=bulk.columns, proportion_mae_pp=100 * np.abs(p - target_p).mean(axis=0),
             expression_mae=weighted_error, relative_expression_mae_pct=100 * weighted_error / weighted_truth)
    )


def score(acc_input, output):
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    state = torch.load(CHECKPOINT, weights_only=True, map_location="cpu")
    assert state["stage"] == 2 and state["space"] == "compact"
    model = base.DeconvolutionTransformer(encoder_layers=1, bulk_attention=False)
    model.load_state_dict(state["model"], strict=True)
    model.set_stage(2)
    model.eval()
    acc = evaluate(model, acc_input, acc_input / "bulk.txt", prediction_output=output)
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    test = choose_splits(manifest["records"])["Test"]
    rows = []
    for index, row in enumerate(test, 1):
        if row["replicate"] != "without_noise" or row["scenario"] != "regular":
            continue
        folder = SAMPLES / row["path"]
        bulk = Path(manifest["bulk_root"]) / row["path"] / manifest["bulk_file"]
        rows.append(evaluate(model, folder, bulk).assign(batch=f"T{index:03d}", tissue=row["tissue"]))
    score = pd.concat(rows, ignore_index=True)
    assert len(acc) == 100 and len(rows) == 7 and score.groupby("batch").size().eq(100).all()
    result = pd.concat([acc.assign(cohort="ACC", batch="ACC", tissue="Anterior_Cingulate_Cortex"),
                        score.assign(cohort="Test")], ignore_index=True)
    result.to_csv(output / "per_bulk_metrics.csv", index=False)
    columns = ["proportion_mae_pp", "expression_mae", "relative_expression_mae_pct"]
    print(result.groupby("cohort")[columns].median().to_string(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--acc-input", type=Path, default=ACC_INPUT)
    parser.add_argument("--output", type=Path, default=HERE / "acc_results")
    args = parser.parse_args()
    score(args.acc_input, args.output)
