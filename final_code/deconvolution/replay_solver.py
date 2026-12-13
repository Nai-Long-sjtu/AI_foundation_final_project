"""Run the figure's alternating solver and recover the corresponding NMF starts."""

import argparse
import json
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

from final_code.paths import EXTERNAL_EXPERIMENT, PROJECT
from .NMF import nmf
from .alternating_deconvolution import Settings, make_weights, solve
from .prepare_alternating_inputs import reference_variance
from .score_architectures import table


def nmf_start(bulk, profiles, seed, limit):
    nmf.SEED, nmf.NMF_MAX_ITER = seed, limit
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        proportions, rebuilt = nmf.fit_components(np.ascontiguousarray(bulk.T), profiles.shape[1])
    cost = cdist(profiles.T, rebuilt.T) / np.sqrt(len(bulk))
    rows, columns = linear_sum_assignment(cost)
    if cost[rows, columns].max() > 1e-5:
        raise ValueError("Rebuilt NMF profiles do not match the saved components.")
    return proportions[:, columns], rebuilt[:, columns]


def replay(cases_file, output, batch_ids):
    samples = PROJECT / "train_sample"
    manifest = json.loads((samples / "manifest.json").read_text(encoding="utf-8"))
    records = {row["path"]: row for row in manifest["records"]}
    cases = pd.read_csv(cases_file, sep="\t")
    if batch_ids:
        cases = cases[cases.id.isin(batch_ids)]
        if set(batch_ids) != set(cases.id):
            raise ValueError("A requested batch is missing from the case index.")
    output.mkdir(parents=True, exist_ok=True)
    settings = Settings(reference_penalty=0.005, max_iterations=1000)
    with threadpool_limits(1):
        for case in cases.itertuples(index=False):
            folder = Path(case.folder)
            record = records[folder.relative_to(samples).as_posix()]
            bulk = table(case.bulk)
            profiles = table(folder / "nmfExpr.txt").loc[bulk.index]
            reference = table(folder / "referenceExpr.txt").loc[bulk.index]
            pairing = table(folder / "pairingMatrix.txt").loc[profiles.columns, reference.columns]
            p, rebuilt = nmf_start(bulk.to_numpy(), profiles.to_numpy(), manifest["nmf_seed"],
                                   record["nmf"]["iteration_limit"])
            donor = PROJECT / "combined_CELLxGENE" / record["tissue"] / record["reference_donor"]
            types = table(donor / "bulkRatio.txt").index
            variance = pd.DataFrame(reference_variance(donor, bulk.index, types),
                                    index=bulk.index, columns=types)[reference.columns].to_numpy()
            left, right = np.nonzero(pairing.to_numpy())
            pairs = list(zip(left, right, np.ones(len(left), dtype=bool), strict=True))
            weights = make_weights(np.zeros_like(variance, dtype=bool), variance, left, right, p.T, "variance", .5)
            result = solve(bulk.to_numpy(), rebuilt, p.T, reference.to_numpy(), pairs, weights, settings)
            np.savez(output / f"{case.id}_baseline.npz", nmf=p, expr=rebuilt.T)
            np.savez(output / f"{case.id}_solver_0.005.npz", proportion=result.proportions.T,
                     expression=result.profiles.T, converged=result.converged, iterations=result.iterations)
            print(f"{case.id}: {result.iterations} iterations", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cases", type=Path, default=EXTERNAL_EXPERIMENT / "cases.tsv")
    parser.add_argument("--batch", action="append")
    args = parser.parse_args()
    replay(args.cases, args.output, args.batch)
