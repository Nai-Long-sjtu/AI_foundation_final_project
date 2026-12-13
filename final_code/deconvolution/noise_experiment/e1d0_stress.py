"""Evaluate E1D0 after NMF and reference matching on the frozen noise sweep."""

from final_code.paths import EXPERIMENTS, EXTERNAL_EXPERIMENT, MODEL_DIR, PROJECT

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

HERE = Path(__file__).resolve().parent
CASES = EXTERNAL_EXPERIMENT / "cases.tsv"
MANIFEST = PROJECT / "train_sample" / "manifest.json"
CLEAN = HERE / "clean"
ORIGINAL = HERE / "by_batch.csv"
WEIGHTS = MODEL_DIR / "L_E1D0.pt"
DECONV_PYTHON = os.environ.get("COURSE_DECONV_PYTHON", sys.executable)
NOISE_SEED = 41307
METRICS = ("proportion_mae_pp", "expression_mae")


def load_cases():
    cases = pd.read_csv(CASES, sep="\t").set_index("id")
    original = pd.read_csv(ORIGINAL)
    assert len(cases) == 56 and set(original.batch) == set(cases.index)
    assert original.sigma_over_rms.nunique() == 18 and len(original) == 2912
    assert not original.failed.any()
    return cases, original


def noise_draws(clean, batch, replicates):
    return {
        rep: np.random.default_rng(np.random.SeedSequence([NOISE_SEED, int(batch[1:]), rep]))
        .normal(size=clean.shape)
        for rep in replicates
    }


def load_inputs(batch, folder):
    with np.load(CLEAN / f"{batch}.npz", allow_pickle=False) as cached:
        clean, truth, ratio, genes = (cached[key] for key in ("clean", "expr", "ratio", "genes"))
    refs = pd.read_csv(Path(folder) / "referenceExpr.txt", sep="\t", index_col=0).loc[genes]
    return clean, truth, ratio, refs.to_numpy()


def decompose_case(batch, case, entries, seed, iterations, directory):
    from sklearn.exceptions import ConvergenceWarning
    from threadpoolctl import threadpool_limits

    from final_code.deconvolution.NMF import nmf
    from final_code.deconvolution.NMF.pair_celltype import pair_rmse

    clean, truth, ratio, refs = load_inputs(batch, case["folder"])
    draws = noise_draws(clean, batch, entries.replicate.unique())
    rms = np.sqrt(np.mean(clean**2))
    nmf.SEED, nmf.NMF_MAX_ITER = seed, iterations
    decompositions, pairings, orders = [], [], []
    with threadpool_limits(1), warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        for entry in entries.itertuples(index=False):
            bulk = (clean + draws[entry.replicate] * entry.sigma_over_rms * rms).clip(0)
            p, expr = nmf.fit_components(np.ascontiguousarray(bulk.T), case["rank"])
            order = linear_sum_assignment(cdist(truth.T, expr.T))[1]
            previous = [entry.proportion_mae_pp, entry.expression_mae]
            repeated = [100 * np.abs(p[:, order].T - ratio).mean(), np.abs(expr[:, order] - truth).mean()]
            np.testing.assert_allclose(repeated, previous, rtol=1e-9, atol=1e-10,
                                       err_msg=f"NMF replay differs for {batch} at {entry.sigma_over_rms}")
            # Pair against the supplied references in the new NMF order.
            # The separate truth alignment is used only for scoring.
            rmse = cdist(expr.T, refs.T) / np.sqrt(len(expr))
            pairs = np.zeros(rmse.shape, dtype=np.float32)
            for row, col, _ in pair_rmse(rmse):
                pairs[row, col] = 1
            decompositions.append(expr.T.astype(np.float32))
            pairings.append(pairs)
            orders.append(order)
    np.savez(directory / f"{batch}.npz", profiles=decompositions, pairs=pairings, truth_order=orders)
    return batch


def decompose(directory, workers):
    cases, original = load_cases()
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    records = {entry["path"]: entry for entry in manifest["records"]}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = []
        for batch, entries in original.groupby("batch", sort=False):
            case = cases.loc[batch].to_dict()
            path = Path(case["folder"]).relative_to(MANIFEST.parent).as_posix()
            iterations = records[path]["nmf"]["iteration_limit"]
            jobs.append(pool.submit(decompose_case, batch, case, entries, manifest["nmf_seed"],
                                    iterations, directory))
        for i, job in enumerate(as_completed(jobs), 1):
            batch = job.result()
            if i % 8 == 0:
                print(f"Reproduced NMF and paired references for {i}/{len(jobs)} batches ({batch}).", flush=True)


def score(directory, output):
    import torch

    from final_code.deconvolution.models.model_variants import base

    torch.set_num_threads(2)
    model = base.DeconvolutionTransformer(encoder_layers=1, bulk_attention=False)
    checkpoint = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    assert checkpoint["stage"] == 2 and checkpoint["space"] == "compact"
    model.load_state_dict(checkpoint["model"], strict=True)
    model.set_stage(2)
    model.eval()
    cases, original = load_cases()
    results = []
    with torch.inference_mode():
        for batch, entries in original.groupby("batch", sort=False):
            clean, truth, ratio, refs = load_inputs(batch, cases.loc[batch, "folder"])
            reference = torch.from_numpy(np.ascontiguousarray(refs.T, dtype=np.float32))
            draws = noise_draws(clean, batch, entries.replicate.unique())
            rms = np.sqrt(np.mean(clean**2))
            with np.load(directory / f"{batch}.npz", allow_pickle=False) as cached:
                profiles, pairs, truth_orders = (cached[key] for key in ("profiles", "pairs", "truth_order"))
            for entry, w, pairing, order in zip(entries.itertuples(index=False), profiles, pairs,
                                                truth_orders, strict=True):
                x = (clean + draws[entry.replicate] * entry.sigma_over_rms * rms).clip(0)
                bulk = torch.from_numpy(np.ascontiguousarray(x.T, dtype=np.float32))
                result = model(torch.from_numpy(w), reference, torch.from_numpy(pairing), bulk)
                h = result.proportions.numpy()
                refined = result.refined_profiles.numpy()
                assert np.isfinite(refined).all() and np.isfinite(h).all() and np.allclose(h.sum(1), 1)
                results.append(dict(batch=batch, scene=entry.scene, replicate=entry.replicate,
                                    sigma_over_rms=entry.sigma_over_rms, paired_components=int(pairing.sum()),
                                    proportion_mae_pp=100 * np.abs(h[:, order].T - ratio).mean(),
                                    expression_mae=np.abs(refined[order].T - truth).mean()))
    by_batch = pd.DataFrame(results).sort_values(["sigma_over_rms", "batch", "replicate"])
    assert len(by_batch) == len(original)
    output.mkdir(parents=True, exist_ok=True)
    by_batch.to_csv(output / "e1d0_by_batch.csv", index=False)
    rows = []
    for level, entries in by_batch.groupby("sigma_over_rms"):
        values = entries.groupby("batch")[list(METRICS)].mean()
        assert len(values) == 56
        row = dict(scene="overall", sigma_over_rms=level, batches=len(values), runs=len(entries))
        for metric in METRICS:
            row[metric] = values[metric].median()
            row[f"{metric}_q25"] = values[metric].quantile(.25)
            row[f"{metric}_q75"] = values[metric].quantile(.75)
        rows.append(row)
    summary = pd.DataFrame(rows)
    summary.to_csv(output / "e1d0_summary.csv", index=False)
    print(summary[["sigma_over_rms", *METRICS]].round(5).to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--nmf-results", type=Path, default=EXPERIMENTS / "noise_experiment")
    parser.add_argument("--output", type=Path, default=HERE)
    parser.add_argument("--decompose-to", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    CLEAN = args.nmf_results / "clean"
    ORIGINAL = args.nmf_results / "by_batch.csv"
    if args.decompose_to is not None:
        decompose(args.decompose_to, args.workers)
    else:
        with TemporaryDirectory(prefix="e1d0_noise_") as temporary:
            directory = Path(temporary)
            subprocess.run([DECONV_PYTHON, "-B", "-u", "-m", "final_code.deconvolution.noise_experiment.e1d0_stress",
                            "--nmf-results", str(args.nmf_results.resolve()), "--decompose-to", temporary,
                            "--workers", str(args.workers)], check=True)
            score(directory, args.output)
