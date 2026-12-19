"""Compare original and doubled Gaussian noise on the balanced cross-donor batches."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

from final_code.paths import PROJECT
from final_code.deconvolution.NMF import nmf
from final_code.deconvolution.NMF.pair_celltype import pair_rmse
from final_code.deconvolution.NMF.generate_pairing_rmse_heatmap import MAX_ITERATIONS, RETRY_ITERATIONS
from final_code.preparation.bulk_generation.generate_bulk import write_table


DATASET = PROJECT / "train_sample_splitted_balanced"
OUTPUT = PROJECT / "results/noise_increase"
SOURCE_MANIFEST = PROJECT / "assets/generation.json"


def table(path):
    return pd.read_csv(path, sep="\t", index_col=0)


def double_noise(bulk, record, seed):
    rng = np.random.default_rng(np.random.SeedSequence([seed, 3, record["random_stream"]]))
    original_level = rng.uniform(.005, .025)
    if original_level != record["sigma_over_clean_rms"]:
        raise ValueError("The recorded noise draw could not be reproduced.")
    noise = rng.normal(scale=record["gaussian_sigma"], size=bulk.shape)
    positive = bulk > 0
    # If Y = max(X + e, 0) with X >= 0, then max(Y + e, 0) = max(X + 2e, 0).
    # Previously clipped values cannot become positive when the same noise is doubled.
    if np.any(bulk[positive] - noise[positive] < -1e-8) or np.any(noise[~positive] > 0):
        raise ValueError("The old bulk is inconsistent with its recorded noise realization.")
    return np.maximum(bulk + noise, 0)


def fit_and_pair(bulk, reference, truth, truth_ratio, reference_names, truth_names, seed):
    nmf.SEED = seed
    matrix = np.ascontiguousarray(bulk.T)
    for limit in (MAX_ITERATIONS, RETRY_ITERATIONS, 80_000):
        nmf.NMF_MAX_ITER = limit
        with warnings.catch_warnings(record=True) as notices:
            warnings.simplefilter("always", ConvergenceWarning)
            proportions, profiles = nmf.fit_components(matrix, truth.shape[1])
        converged = not any(issubclass(note.category, ConvergenceWarning) for note in notices)
        if converged:
            break
    if not np.isfinite(profiles).all() or not np.isfinite(proportions).all():
        raise RuntimeError("Nonfinite NMF outputs")
    if np.any(profiles < 0) or np.any(proportions < 0) or not np.allclose(proportions.sum(axis=1), 1):
        raise RuntimeError("Invalid NMF outputs")

    pair_cost = cdist(profiles.T, reference.T) / np.sqrt(bulk.shape[0])
    match = pair_rmse(pair_cost)
    reference_pairs = np.zeros(pair_cost.shape, dtype=int)
    truth_pairs = np.zeros((truth.shape[1], truth.shape[1]), dtype=int)
    truth_distances = cdist(profiles.T, truth.T) / np.sqrt(bulk.shape[0])
    i, j = linear_sum_assignment(truth_distances)
    truth_pairs[i, j] = 1
    order = truth_pairs.argmax(axis=1)
    for component, ref, _ in match:
        reference_pairs[component, ref] = 1
    correct = sum(truth_names[order[component]] == reference_names[ref] for component, ref, _ in match)
    unknown = set(truth_names) - set(reference_names)
    shared = set(truth_names) & set(reference_names)
    recognized_unknown = all(reference_pairs[i].sum() == 0 for i, j in enumerate(order) if truth_names[j] in unknown)
    unmatched_reference = [name for j, name in enumerate(reference_names)
                           if name in shared and reference_pairs[:, j].sum() == 0]
    incorrect_reference = [f"{truth_names[order[i]]} -> {reference_names[j]}" for i, j, _ in match
                           if truth_names[order[i]] != reference_names[j]]
    scores = dict(converged=converged, iteration_limit=limit, expected_pairs=len(shared),
                  accepted_pairs=len(match), correct_pairs=correct, wrong_pairs=len(match)-correct,
                  missing_pairs=len(unmatched_reference), unknown_unmatched=recognized_unknown if unknown else None,
                  exact_pairing=correct == len(shared) == len(match) and recognized_unknown,
                  proportion_mae_pp=100*float(np.abs(proportions-truth_ratio[order].T).mean()),
                  expression_mae=float(np.abs(profiles-truth[:, order]).mean()),
                  reconstruction_error=float(np.linalg.norm(bulk-profiles@proportions.T)/np.linalg.norm(bulk)),
                  unmatched_references="|".join(unmatched_reference), incorrect_matches="|".join(incorrect_reference))
    return scores, proportions, profiles, reference_pairs, truth_pairs


def evaluate_case(task):
    split, index, record, seed, nmf_seed, output = task
    key = f"T{index:03d}"
    folder = DATASET / split / key
    bulk = table(folder / "bulk.txt")
    refs = table(folder / "referenceExpr.txt").loc[bulk.index]
    truth = table(folder / "trueExpr.txt").loc[bulk.index]
    ratio = table(folder / "trueRatio.txt").loc[truth.columns, bulk.columns]
    assert list(truth.columns) == record["bulk_types"] and list(refs.columns) == record["reference_types"]
    x = bulk.to_numpy()
    new = double_noise(x, record, seed)
    # Match the usual bulk file precision before calling NMF.
    output_case = output / "cases" / split / key
    output_case.mkdir(parents=True, exist_ok=True)
    write_table(output_case / "bulk.txt", "gene", bulk.index, bulk.columns, new)
    new = table(output_case / "bulk.txt").to_numpy()
    rows = []
    with threadpool_limits(1):
        for condition, data, factor in (("original", x, 1), ("doubled", new, 2)):
            scores, proportions, profiles, pairs, truth_pairs = fit_and_pair(
                data, refs.to_numpy(), truth.to_numpy(), ratio.to_numpy(), list(refs.columns), list(truth.columns), nmf_seed)
            row = dict(split=split, id=key, path=record["path"], scenario=record["scenario"],
                       tissue=record["tissue"], bulk_donor=record["bulk_donor"], reference_donor=record["reference_donor"],
                       condition=condition, sigma_over_clean_rms=factor*record["sigma_over_clean_rms"],
                       gaussian_sigma=factor*record["gaussian_sigma"], clipped_or_zero_values=int((data==0).sum()),
                       **scores)
            if condition == "original":
                original_profiles = table(folder / "nmfExpr.txt").loc[bulk.index].to_numpy()
                stored_order = linear_sum_assignment(cdist(profiles.T, original_profiles.T))[1]
                row["replay_profile_rmse"] = float(np.sqrt(np.square(profiles-original_profiles[:, stored_order]).mean()))
                old_pairs = table(folder / "pairingMatrix.txt").loc[:, refs.columns].to_numpy()[stored_order]
                row["replay_pairing_matches"] = bool(np.array_equal(pairs, old_pairs))
            else:
                names = [f"Component{i+1}" for i in range(profiles.shape[1])]
                write_table(output_case / "nmfExpr.txt", "gene", bulk.index, names, profiles)
                write_table(output_case / "nmfRatio.txt", "component", names, bulk.columns, proportions.T)
                write_table(output_case / "pairingMatrix.txt", "component", names, refs.columns, pairs)
                write_table(output_case / "truthPairingMatrix.txt", "component", names, truth.columns, truth_pairs)
            rows.append(row)
    return rows


def run(output, workers):
    manifest = json.loads(SOURCE_MANIFEST.read_text(encoding="utf-8"))
    records = json.loads((DATASET / "split_records.json").read_text(encoding="utf-8"))
    tasks = [(split, index, row, manifest["seed"], manifest["nmf_seed"], output)
             for split in ("Test", "Validation", "Train") for index, row in enumerate(records[split], 1)
             if row["scenario"].startswith("cross_donor") and row["replicate"] == "with_noise"]
    output.mkdir(parents=True, exist_ok=True)
    scores = []
    errors = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(evaluate_case, task): task for task in tasks}
        for completed, future in enumerate(as_completed(futures), 1):
            split, index, record, *_ = futures[future]
            try:
                rows = future.result()
                scores.extend(rows)
                result = rows[-1]
                print(f"{completed}/{len(tasks)} {split}/T{index:03d} {result['correct_pairs']}/{result['expected_pairs']} correct, "
                      f"NMF converged={result['converged']}, sigma={100*result['sigma_over_clean_rms']:.2f}%", flush=True)
            except Exception as error:
                errors.append(dict(split=split, id=f"T{index:03d}", path=record["path"], error=str(error)))
                print(f"FAILED {split}/T{index:03d}: {error}", flush=True)
            pd.DataFrame(scores).to_csv(output / "by_batch.csv", index=False)
            (output / "failures.json").write_text(json.dumps(errors, indent=2), encoding="utf-8")
    print(f"Finished {len(scores)//2}/{len(tasks)} batches; failures: {len(errors)}", flush=True)
    if errors:
        raise RuntimeError(f"{len(errors)} cases failed; see failures.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    run(args.output.resolve(), args.workers)
