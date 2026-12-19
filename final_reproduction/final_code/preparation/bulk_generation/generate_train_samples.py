"""Export independent pseudo-bulk training batches and their sampled expression truth."""

from final_code.paths import PROJECT

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
import json
from math import comb
from pathlib import Path
import secrets
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory
import warnings

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix, hstack
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

from final_code.deconvolution.NMF import nmf
from final_code.deconvolution.NMF.generate_pairing_rmse_heatmap import MAX_ITERATIONS, RETRY_ITERATIONS, SEED
from final_code.deconvolution.NMF.pair_celltype import pair_rmse
from final_code.preparation.bulk_generation.generate_bulk import (
    EXPERIMENT_BULK_COUNT, EXPERIMENT_CELLS_PER_BULK, EXPERIMENT_SEED,
    read_marker_inputs, weighted_expression, write_table,
)


SOURCE = (PROJECT / "combined_CELLxGENE")
OUTPUT = (PROJECT / "train_sample")
REFERENCE_FILE = "referenceExpr.txt"
TRUE_RATIO_FILE = "trueRatio.txt"
TRUE_EXPRESSION_FILE = "trueExpr.txt"
NOISE_RANGES = {"regular": (0.01, 0.05), "other": (0.005, 0.025)}
MIXTURES = tuple(f"Mixture{i}" for i in range(1, EXPERIMENT_BULK_COUNT + 1))
_thread_limit = None


@dataclass(frozen=True)
class Donor:
    path: Path
    types: tuple
    unmatched: tuple
    old_quotas: tuple


@dataclass(frozen=True)
class Batch:
    path: Path
    donor: Donor
    reference: Donor
    scenario: str
    noisy: bool
    hidden_type: str | None
    stream: int
    quotas: np.ndarray


def initialize_worker():
    global _thread_limit
    _thread_limit = threadpool_limits(limits=1)


def classify(path):
    bulk = pd.read_csv(path / "bulk.txt", sep="\t", index_col=0)
    ratios = pd.read_csv(path / "bulkRatio.txt", sep="\t", index_col=0).loc[:, bulk.columns]
    reference = pd.read_csv(path / "cellTypeExpr.txt", sep="\t", index_col=0).loc[bulk.index, ratios.index]
    n = len(ratios)
    nmf.SEED = SEED
    for limit in (MAX_ITERATIONS, RETRY_ITERATIONS):
        nmf.NMF_MAX_ITER = limit
        with warnings.catch_warnings(record=True) as notes:
            warnings.simplefilter("always", ConvergenceWarning)
            _, profiles = nmf.fit_components(np.ascontiguousarray(bulk.to_numpy().T), n)
        if not any(issubclass(note.category, ConvergenceWarning) for note in notes):
            break
    else:
        raise RuntimeError(f"NMF did not converge for the baseline bulk: {path}")
    distance = np.sqrt(np.square(profiles[:, :, None] - reference.to_numpy()[:, None, :]).mean(axis=0))
    paired = {col for _, col, _ in pair_rmse(distance)}
    types = tuple(ratios.index)
    unmatched = tuple(name for i, name in enumerate(types) if i not in paired)
    old_quotas = tuple(map(tuple, np.rint(ratios.to_numpy().T * EXPERIMENT_CELLS_PER_BULK).astype(int)))
    return Donor(path, types, unmatched, old_quotas)


def draw_quotas(rng, k, used):
    """Draw positive integer proportions and reserve every accepted quota vector."""
    if comb(EXPERIMENT_CELLS_PER_BULK - 1, k - 1) - len(used) < len(MIXTURES):
        raise ValueError(f"Too few unused quota vectors for {k} cell types.")
    quotas = []
    remaining = EXPERIMENT_CELLS_PER_BULK - k
    while len(quotas) < len(MIXTURES):
        raw = rng.dirichlet(np.ones(k)) * remaining
        counts = np.floor(raw).astype(int)
        leftover = remaining - counts.sum()
        counts[np.argsort(counts - raw, kind="stable")[:leftover]] += 1
        counts += 1
        key = tuple(counts)
        if key not in used:
            used.add(key)
            quotas.append(counts)
    return np.asarray(quotas)


def plan_batches(donors, seed):
    used = defaultdict(set)
    by_tissue = defaultdict(list)
    for donor in donors:
        used[len(donor.types)].update(donor.old_quotas)
        by_tissue[donor.path.parent.name].append(donor)
    plans = defaultdict(list)
    stream = 0
    for i, donor in enumerate(donors):
        tissue, name = donor.path.parent.name, donor.path.name
        if donor.unmatched:
            scenarios = [("natural_missing", donor, None)]
        else:
            mask_rng = np.random.default_rng(np.random.SeedSequence([seed, 0, i]))
            hidden = donor.types[mask_rng.integers(len(donor.types))]
            scenarios = [("regular", donor, None), ("masked", donor, hidden)]
            scenarios.extend(
                ("cross_donor", ref, None) for ref in by_tissue[tissue]
                if ref.path != donor.path and set(donor.types) <= set(ref.types)
            )
        for scenario, ref, hidden in scenarios:
            axis = f"{name}_to_{ref.path.name}" if scenario == "cross_donor" else name
            for noisy in (False, True):
                stream += 1
                rng = np.random.default_rng(np.random.SeedSequence([seed, 1, stream]))
                folder = Path(tissue) / axis / ("with_noise" if noisy else "without_noise") / scenario
                quotas = draw_quotas(rng, len(donor.types), used[len(donor.types)])
                plans[donor.path].append(Batch(folder, donor, ref, scenario, noisy, hidden, stream, quotas))
    return plans


def sampling_pools(groups, k):
    rng = np.random.default_rng(EXPERIMENT_SEED)
    pools = []
    for cell_type in range(k):
        indices = rng.permutation(np.flatnonzero(groups == cell_type))
        if len(indices) < 2:
            raise ValueError("Each cell type needs at least two cells for the sampling split.")
        pools.append(indices[len(indices)//2:])
    return pools


def mean_weights(pools, quotas, n_cells, rng):
    width = quotas.size
    rows, cols, values = [], [], []
    for mixture, counts in enumerate(quotas):
        for cell_type, count in enumerate(counts):
            cells, multiplicity = np.unique(rng.choice(pools[cell_type], count, replace=True), return_counts=True)
            rows.append(cells)
            cols.append(np.full(len(cells), mixture*len(pools)+cell_type))
            values.append(multiplicity/count)
    return coo_matrix((np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(n_cells, width)).tocsr()


def pooled_cell_type_expression(mixture_means, quotas):
    """Average the sampled cells of each type across all mixtures."""
    return np.einsum("gmc,mc->gc", mixture_means, quotas) / quotas.sum(axis=0)


def export_donor(path, batches, seed, staging):
    names, groups, genes = read_marker_inputs(path)
    pools = dict(zip(names, sampling_pools(groups, len(names)), strict=True))
    if len(genes) != 800:
        raise ValueError(f"Expected 800 marker genes in {path}")
    weights = [
        mean_weights([pools[name] for name in batch.donor.types], batch.quotas, len(groups),
                     np.random.default_rng(np.random.SeedSequence([seed, 2, batch.stream])))
        for batch in batches
    ]
    matrix = weighted_expression(path / "singleCellExpr.txt", genes, hstack(weights, format="csr"))
    boundaries = np.cumsum([weight.shape[1] for weight in weights])[:-1]
    means = np.split(matrix, boundaries, axis=1)
    results = []
    for batch, sampled in zip(batches, means):
        names = batch.donor.types
        k = len(names)
        proportions = batch.quotas / EXPERIMENT_CELLS_PER_BULK
        mixture_means = sampled.reshape(len(genes), len(MIXTURES), k)
        clean = np.einsum("gmc,mc->gm", mixture_means, proportions)
        truth = pooled_cell_type_expression(mixture_means, batch.quotas)
        bulk, sigma, relative_sigma, clipped = clean, 0.0, 0.0, 0
        if batch.noisy:
            rng = np.random.default_rng(np.random.SeedSequence([seed, 3, batch.stream]))
            low, high = NOISE_RANGES["regular" if batch.scenario == "regular" else "other"]
            relative_sigma = float(rng.uniform(low, high))
            sigma = float(np.sqrt(np.mean(clean**2)) * relative_sigma)
            noisy = clean + rng.normal(scale=sigma, size=clean.shape)
            clipped = int(np.count_nonzero(noisy < 0))
            bulk = np.maximum(noisy, 0)
        folder = staging / batch.path
        folder.mkdir(parents=True)
        write_table(folder / "bulk.txt", "gene", genes, MIXTURES, bulk)
        write_table(folder / TRUE_RATIO_FILE, "cell_type", names, MIXTURES, proportions.T)
        write_table(folder / TRUE_EXPRESSION_FILE, "gene", genes, names, truth)
        results.append(dict(
            path=batch.path.as_posix(), tissue=path.parent.name, bulk_donor=path.name,
            reference_donor=batch.reference.path.name, scenario=batch.scenario,
            replicate="with_noise" if batch.noisy else "without_noise", random_stream=batch.stream,
            bulk_types=list(names), reference_types=[n for n in batch.reference.types if n != batch.hidden_type],
            hidden_reference_type=batch.hidden_type, baseline_unmatched_types=list(batch.donor.unmatched),
            mixtures=len(MIXTURES), marker_genes=len(genes), gaussian_sigma=sigma,
            sigma_over_clean_rms=relative_sigma, clipped_values=clipped,
        ))
    return results


def export_references(dataset, source, records):
    """Save the visible reference columns in the order used by each bulk table."""
    grouped = defaultdict(list)
    for record in records:
        donor_path = source / record["tissue"] / record["reference_donor"]
        grouped[donor_path].append(record)
    for index, (donor_path, batches) in enumerate(sorted(grouped.items()), 1):
        profiles = pd.read_csv(donor_path / "cellTypeExpr.txt", sep="\t", index_col=0)
        if not profiles.index.is_unique or not profiles.columns.is_unique:
            raise ValueError(f"Reference axes are not unique: {donor_path}")
        for record in batches:
            folder = dataset / record["path"]
            genes = pd.read_csv(folder / "bulk.txt", sep="\t", usecols=["gene"])["gene"]
            types = record["reference_types"]
            visible = profiles.loc[genes, types]
            with NamedTemporaryFile(dir=folder, suffix=".tmp", delete=False) as stream:
                staged = Path(stream.name)
            try:
                write_table(staged, "gene", genes, types, visible.to_numpy())
                staged.replace(folder / REFERENCE_FILE)
            finally:
                staged.unlink(missing_ok=True)
        if index % 20 == 0 or index == len(grouped):
            print(f"Exported references from {index}/{len(grouped)} donors", flush=True)


def run(source, output, seed, workers):
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    paths = sorted(bulk.parent for bulk in source.glob("*/*/bulk.txt"))
    if not paths:
        raise ValueError(f"No baseline bulk samples at {source}")
    with TemporaryDirectory(dir=output.parent, prefix=".train_sample_staging_") as directory, \
            ProcessPoolExecutor(max_workers=workers, initializer=initialize_worker) as executor:
        donors = []
        classifying = [executor.submit(classify, path) for path in paths]
        for index, future in enumerate(as_completed(classifying), 1):
            donors.append(future.result())
            if index % 20 == 0 or index == len(paths):
                print(f"Classified {index}/{len(paths)} donors", flush=True)
        plans = plan_batches(sorted(donors, key=lambda x: x.path), seed)
        totals = Counter(batch.scenario for batches in plans.values() for batch in batches)
        print(f"Planned {sum(totals.values())} batches: {dict(totals)}", flush=True)
        staging = Path(directory) / "dataset"
        staging.mkdir()
        records = []
        ordered = sorted(plans, key=lambda path: -(path / "singleCellExpr.txt").stat().st_size)
        writing = [executor.submit(export_donor, path, plans[path], seed, staging) for path in ordered]
        for index, future in enumerate(as_completed(writing), 1):
            records.extend(future.result())
            if index % 10 == 0 or index == len(paths):
                print(f"Generated {index}/{len(paths)} donors, {len(records)} batches", flush=True)
        export_references(staging, source, records)
        manifest = dict(
            seed=seed, source=str(source), samples=len(paths), batches=len(records),
            mixtures=len(records)*len(MIXTURES), cells_per_mixture=EXPERIMENT_CELLS_PER_BULK,
            noise_sigma_over_clean_rms=NOISE_RANGES, negative_bulk_values="clipped_to_zero",
            mean_expression_columns="cell_type",
            mean_expression_granularity="sample",
            mean_expression_aggregation="mixture means weighted by the number of sampled cells of each type",
            reference_expression_file=REFERENCE_FILE,
            true_ratio_file=TRUE_RATIO_FILE,
            true_expression_file=TRUE_EXPRESSION_FILE,
            case_definition="baseline same-donor NMF pairing and cross donor reference type coverage",
            expression_truth="ratio and mean expression describe the sampled cells before expression noise",
            records=sorted(records, key=lambda row: row["path"]),
        )
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        staging.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    run(args.source, args.output, secrets.randbits(128) if args.seed is None else args.seed, args.workers)


if __name__ == "__main__":
    main()
