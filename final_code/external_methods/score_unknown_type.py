"""Score the single unrepresented cell type in the frozen cross-donor test batches."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from final_code.deconvolution.predict import load_model, table, tensor
from final_code.paths import EXTERNAL_EXPERIMENT
from .evaluate import METHODS


ROOT = Path(__file__).resolve().parent
SCENE = "cross_donor_unknown"


def predictions(case, bulk, names, model, results, additional, solver_cache):
    folder = Path(case.folder)
    nmf = table(folder / "nmfExpr.txt").loc[bulk.index]
    refs = table(folder / "referenceExpr.txt").loc[bulk.index]
    pairs = table(folder / "pairingMatrix.txt").loc[nmf.columns, refs.columns]
    assert names.equals(table(folder / "truthPairingMatrix.txt").loc[nmf.columns].idxmax(axis=1))

    for method, directory in METHODS.items():
        with np.load(results / directory / f"{case.id}.npz", allow_pickle=False) as data:
            np.testing.assert_array_equal(data["gene"], bulk.index)
            np.testing.assert_array_equal(data["bulk"], bulk.columns)
            yield method, data["cell_type"], data["proportion"], data["expr"]

    reference_order = case.allowed.split("|") + [case.missing]
    directory = additional / "raw" / "SECRET"
    proportions = np.loadtxt(directory / f"{case.id}_H.tsv")
    spectra = np.load(directory / f"{case.id}_lad.npy", allow_pickle=False)
    yield "SECRET", reference_order, proportions, spectra

    with np.load(solver_cache / f"{case.id}_solver_0.005.npz", allow_pickle=False) as data:
        yield "Alternating solver", names, data["proportion"].T, data["expression"].T

    inputs = tuple(tensor(frame.to_numpy()) for frame in (nmf.T, refs.T, pairs, bulk.T))
    out = model(*inputs)
    yield "E1D0", names, out.proportions.numpy().T, out.refined_profiles.numpy().T


@torch.inference_mode()
def score(experiment, solver_cache, output):
    torch.set_num_threads(2)
    model = load_model("E1D0")
    results, additional = experiment / "results", experiment / "additional"
    cases = pd.read_csv(additional / "cases.tsv", sep="\t").query("scene == @SCENE")
    assert len(cases) == 19 and cases.unknown.eq(1).all()
    benchmark = json.loads((results / "mae.json").read_text(encoding="utf-8"))[SCENE]
    benchmark.update(json.loads((additional / "benchmark_mae.json").read_text(encoding="utf-8"))[SCENE])
    benchmark["Alternating solver"] = benchmark["Solver 0.005"]
    benchmark["E1D0"] = benchmark["L_E1D0"]
    batch_scores = pd.read_csv(additional / "by_batch.csv").set_index(["batch", "method"])
    errors = {}
    bulk_offset = profile_offset = 0
    for case in cases.itertuples(index=False):
        folder = Path(case.folder)
        bulk = table(case.bulk)
        names = table(folder / "truthPairingMatrix.txt").idxmax(axis=1)
        true_p = table(folder / "trueRatio.txt").loc[:, bulk.columns]
        true_w = table(folder / "trueExpr.txt").loc[bulk.index]
        bulk_count = len(bulk.columns)
        assert bulk_count == 100 and len(bulk) == 800
        for method, labels, p, w in predictions(case, bulk, names, model, results, additional, solver_cache):
            labels = pd.Index(labels)
            assert labels.is_unique and set(labels) == set(true_p.index) and len(labels) == case.rank
            assert p.shape == (case.rank, bulk_count) and w.shape == (len(bulk), case.rank)
            prop_error = 100 * np.abs(p - true_p.loc[labels].to_numpy())
            expr_error = np.abs(w - true_w.loc[:, labels].to_numpy()).mean(axis=0)
            whole_p, whole_w = benchmark[method]
            np.testing.assert_allclose(prop_error.mean(axis=0), whole_p[bulk_offset:bulk_offset + bulk_count],
                                       atol=2e-5, rtol=1e-5, err_msg=f"{method} {case.id} proportions")
            assert np.isfinite(expr_error).all()
            np.testing.assert_allclose(np.sort(expr_error),
                                       np.sort(whole_w[profile_offset:profile_offset + case.rank]),
                                       atol=2e-5, rtol=1e-5, err_msg=f"{method} {case.id} expression")
            unknown = labels.get_loc(case.missing)
            if method == "SECRET":
                np.testing.assert_allclose(prop_error[unknown].mean(),
                                           batch_scores.loc[(case.id, method), "unknown_mae_pp"])
            proportions, expression = errors.setdefault(method, [[], []])
            proportions.extend(prop_error[unknown].tolist())
            expression.append(float(expr_error[unknown]))
        bulk_offset += bulk_count
        profile_offset += case.rank

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"batches": cases.id.tolist(), "errors": errors}, allow_nan=False),
                      encoding="utf-8")
    print(f"Scored {len(cases)} batches and wrote {output}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, default=EXTERNAL_EXPERIMENT)
    parser.add_argument("--solver-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "unknown_type_mae.json")
    args = parser.parse_args()
    score(args.experiment, args.solver_cache, args.output)
