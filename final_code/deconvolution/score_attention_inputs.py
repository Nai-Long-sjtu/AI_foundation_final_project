"""Score the single-cell and bulk encoder inputs on the same 56 test batches."""

import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

from final_code.paths import EXTERNAL_EXPERIMENT
from .predict import predict_case, table, torch


def score(cases_file, tokens, output):
    cases = pd.read_csv(cases_file, sep="\t")
    torch.set_num_threads(2)
    values = {scene: {"Single-cell input": [[], []], "Bulk input": [[], []]} for scene in cases.scene.unique()}
    with tempfile.TemporaryDirectory(prefix="attention_input_scores_") as directory:
        for case in cases.itertuples(index=False):
            folder = Path(case.folder)
            bulk = table(case.bulk)
            components = table(folder / "nmfExpr.txt").columns
            order = table(folder / "truthPairingMatrix.txt").loc[components].idxmax(axis=1)
            true_p = table(folder / "trueRatio.txt").loc[order, bulk.columns].to_numpy(dtype=np.float32).T
            true_w = table(folder / "trueExpr.txt").loc[bulk.index, order].to_numpy(dtype=np.float32).T
            data = Path(directory) / "prediction.npz"
            for model, label in (("single-cell", "Single-cell input"), ("bulk", "Bulk input")):
                predict_case(model, folder, Path(case.bulk), data, cells_file=tokens / f"{case.id}.npy")
                with np.load(data, allow_pickle=False) as prediction:
                    p, e = values[case.scene][label]
                    p.extend((100 * np.abs(prediction["proportion"] - true_p).mean(axis=1)).tolist())
                    e.extend(np.abs(prediction["expression"] - true_w).mean(axis=1).tolist())
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(values, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokens", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cases", type=Path, default=EXTERNAL_EXPERIMENT / "cases.tsv")
    args = parser.parse_args()
    score(args.cases, args.tokens, args.output)
