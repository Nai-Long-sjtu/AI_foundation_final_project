"""Numerical evaluation for the donor-balanced test cases (deconv environment)."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

from final_code.paths import PROJECT
from .score_architectures import table


SAMPLES = PROJECT / "train_sample"
SOURCE = PROJECT / "combined_CELLxGENE"
LEVELS = (0., .01, .025, .05, .075, .10, .15, .20, .30, .45, .65, 1., 1.5, 1.625, 1.75, 1.875, 2., 3.)
NOISE_SEED = 41307


def save_arrays(path, **arrays):
    with NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        np.savez_compressed(temporary, **arrays)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def source_records():
    manifest = json.loads((SAMPLES / "manifest.json").read_text(encoding="utf-8"))
    return manifest["nmf_seed"], {row["path"]: row for row in manifest["records"]}


def case_records(cases):
    if all({"tissue", "reference_donor", "iteration_limit"} <= case.keys() for case in cases):
        from .NMF.generate_pairing_rmse_heatmap import SEED
        return SEED, [(case, dict(tissue=case["tissue"], reference_donor=case["reference_donor"],
                                  nmf=dict(iteration_limit=case["iteration_limit"]))) for case in cases]
    seed, records = source_records()
    return seed, [(case, records[Path(case["folder"]).relative_to(SAMPLES).as_posix()]) for case in cases]


def read_case(case):
    folder = Path(case["folder"])
    bulk = table(case["bulk"])
    nmf_profiles = table(folder / "nmfExpr.txt").loc[bulk.index]
    references = table(folder / "referenceExpr.txt").loc[bulk.index]
    pairing = table(folder / "pairingMatrix.txt").loc[nmf_profiles.columns, references.columns]
    truth_names = table(folder / "truthPairingMatrix.txt").loc[nmf_profiles.columns].idxmax(axis=1)
    return bulk, nmf_profiles, references, pairing, truth_names


def solver_group(task):
    from .alternating_deconvolution import Settings, make_weights, solve
    from .replay_solver import nmf_start

    donor, cases, seed, output = task
    pending = [(case, record) for case, record in cases if not (output / f"{case['id']}.npz").exists()]
    if not pending:
        return
    with threadpool_limits(1):
        for case, record in pending:
            bulk, profiles, reference, pairs, names = read_case(case)
            x, s, refs = bulk.to_numpy(), profiles.to_numpy(), reference.to_numpy()
            p, rebuilt = nmf_start(x, s, seed, record["nmf"]["iteration_limit"])
            variance = table(PROJECT / "assets/solver_variance" / f"{case['id']}.tsv")
            var = variance.loc[bulk.index, reference.columns].to_numpy()
            left, right = np.nonzero(pairs.to_numpy())
            weights = make_weights(np.zeros_like(var, dtype=bool), var, left, right, p.T, "variance", .5)
            result = solve(x, rebuilt, p.T, refs, list(zip(left, right, [True] * len(left), strict=True)),
                           weights, Settings(reference_penalty=.005, max_iterations=1000))
            save_arrays(output / f"{case['id']}.npz", nmf_p=p, nmf_w=rebuilt.T,
                                solver_p=result.proportions.T, solver_w=result.profiles.T,
                                converged=result.converged, iterations=result.iterations)
            print("Solver", case["id"], result.iterations, flush=True)


def run_solver(cases, output, workers):
    seed, entries = case_records(cases)
    groups = defaultdict(list)
    for case, record in entries:
        groups[SOURCE / record["tissue"] / record["reference_donor"]].append((case, record))
    output.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(solver_group, [(donor, group, seed, output) for donor, group in groups.items()]))


def noise_case(task):
    from .NMF import nmf
    from .NMF.pair_celltype import pair_rmse

    case, iterations, seed, output = task
    path = output / f"{case['id']}.npz"
    if path.exists():
        return
    bulk, _, refs, _, _ = read_case(case)
    x = bulk.to_numpy()
    folder = Path(case["folder"])
    truth = table(folder / "trueExpr.txt").loc[bulk.index].to_numpy()
    rms = np.sqrt(np.mean(x**2))
    raw = refs.to_numpy()
    spectra, pairs, orders, levels, repeats = [], [], [], [], []
    nmf.SEED, nmf.NMF_MAX_ITER = seed, iterations
    draws = [np.random.default_rng(np.random.SeedSequence([NOISE_SEED, int(case["id"][1:]), repeat]))
             .normal(size=x.shape) for repeat in range(3)]
    with threadpool_limits(1), warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        for level in LEVELS:
            for repeat in range(3 if level else 1):
                noisy = (x + level * rms * draws[repeat]).clip(0)
                _, matrix = nmf.fit_components(np.ascontiguousarray(noisy.T), case["rank"])
                cost = cdist(matrix.T, raw.T) / np.sqrt(len(x))
                pairing = np.zeros(cost.shape, dtype=np.float32)
                for i, j, _ in pair_rmse(cost):
                    pairing[i, j] = 1
                order = linear_sum_assignment(cdist(truth.T, matrix.T))[1]
                spectra.append(matrix.T.astype(np.float32))
                pairs.append(pairing)
                orders.append(order)
                levels.append(level)
                repeats.append(repeat)
    save_arrays(path, profiles=spectra, pairs=pairs, truth_order=orders, level=levels, repeat=repeats)
    print("Noise", case["id"], len(levels), flush=True)


def run_noise(cases, output, workers):
    seed, entries = case_records(cases)
    tasks = [(case, record["nmf"]["iteration_limit"], seed, output)
             for case, record in entries if case["replicate"] == "without_noise"]
    output.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(noise_case, tasks))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("solver", "noise"))
    parser.add_argument("cases", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    cases = pd.read_csv(args.cases, sep="\t").to_dict("records")
    (run_solver if args.stage == "solver" else run_noise)(cases, args.output, args.workers)
