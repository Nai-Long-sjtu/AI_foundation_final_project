"""Generate donor-level pseudo-bulk expression and cell-type proportions."""

from final_code.paths import PROJECT

import argparse
import csv
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix, csr_matrix

from threadpoolctl import threadpool_limits

from final_code.preparation.bulk_generation.single_cell import read_counts, read_labels, read_marker_genes


# Configuration
DONOR_DIR = (PROJECT / "CELLxGENE" / "Fat" / "TSP27")
CELL_TYPES = None  # None = all labels. Or a list such as ["fibroblast", "macrophage"].
OUTPUT_DIR = None  # None = PROJECT / "bulk_result" / tissue / donor.
N_BULKS = 100
CELLS_PER_BULK = None  # None = min(5000, 5 * number of cells of the selected types).
MAX_GENES = 10_000  # Rank by total input expression. None = no gene cap.
SEED = 42

EXPERIMENT_SOURCE = (PROJECT / "combined_CELLxGENE")
EXPERIMENT_BULK_COUNT = 100
EXPERIMENT_CELLS_PER_BULK = 5000
EXPERIMENT_SEED = 42


def select_cell_types(labels, requested):
    available = sorted(set(labels))
    if requested is None:
        return available
    if isinstance(requested, str) or not requested or len(set(requested)) != len(requested):
        raise ValueError("Set CELL_TYPES to None or a nonempty list of distinct labels.")
    unknown = sorted(set(requested) - set(available))
    if unknown:
        raise ValueError(f"Unknown cell types {unknown}. Available labels: {available}")
    return list(requested)


def sample_mixtures(type_indices, n_bulks, target, seed):
    """Sample cells from uniformly drawn Dirichlet proportions."""
    rng = np.random.default_rng(seed)
    n_types = len(type_indices)
    n_cells = sum(len(indices) for indices in type_indices)
    if not n_types or min(map(len, type_indices)) == 0 or target < n_types or n_bulks < 1:
        raise ValueError("A mixture needs at least one sampled cell per nonempty type.")
    ratio_rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(1)[0])
    random_ratios = ratio_rng.dirichlet(np.ones(n_types), size=n_bulks)
    remaining_cells = target - n_types
    proportions = np.zeros((n_types, n_bulks))
    rows, columns, values = [], [], []

    for bulk, weights in enumerate(random_ratios):
        # Reserve one cell per type, then distribute the remaining cells by weight.
        quotas = remaining_cells * weights / weights.sum()
        counts = np.floor(quotas).astype(np.int64)
        # Allocate the remaining cells by fractional remainder to hit the exact target.
        remainder = remaining_cells - int(counts.sum())
        order = np.argsort(-(quotas - counts), kind="stable")
        counts[order[:remainder]] += 1
        counts += 1
        proportions[:, bulk] = counts / target

        for indices, count in zip(type_indices, counts):
            pool = rng.choice(indices, max(1, round(len(indices) / 2)), replace=False)
            draws = rng.choice(pool, count, replace=True)
            cells, multiplicities = np.unique(draws, return_counts=True)
            rows.append(cells)
            columns.append(np.full(len(cells), bulk))
            values.append(multiplicities / target)

    sampling = coo_matrix(
        (np.concatenate(values), (np.concatenate(rows), np.concatenate(columns))),
        shape=(n_cells, n_bulks),
    ).tocsr()
    return sampling, proportions


def aggregate_expression(expression_path, labels, keep, sampling, max_genes):
    """Read gene rows in blocks and multiply by the sparse sampling weights."""
    genes, totals, mixtures = [], [], []
    block = np.empty((128, sampling.shape[0]))
    counts = np.empty(len(labels))
    with expression_path.open("rb", buffering=2**20) as source:
        header = source.readline().decode("utf-8-sig").rstrip("\r\n").split("\t")
        if header[0].strip('"').lower() in {"", "gene", "gene_id"}:
            header = header[1:]
        if len(header) != len(labels) or len(header) != len(set(header)):
            raise ValueError(f"Expected {len(labels)} distinct cell barcodes, got {len(header)} columns.")

        size = 0
        for row, line in enumerate(source, start=2):
            read_counts(line, counts, row)
            block[size] = counts[keep]
            genes.append(line.split(b"\t", 1)[0].decode("utf-8").strip('"'))
            size += 1
            if size == len(block):
                totals.append(block.sum(axis=1))
                mixtures.append((csr_matrix(block) @ sampling).toarray())
                size = 0
        if size:
            totals.append(block[:size].sum(axis=1))
            mixtures.append((csr_matrix(block[:size]) @ sampling).toarray())

    if not genes or len(genes) != len(set(genes)):
        raise ValueError("Expected a nonempty expression matrix with unique gene identifiers.")
    gene_totals = np.concatenate(totals)
    bulk = np.concatenate(mixtures)
    ranked = np.flatnonzero(gene_totals > 0)
    if max_genes is not None:
        ranked = ranked[np.argsort(-gene_totals[ranked], kind="stable")[:max_genes]]
    ranked = ranked[np.any(bulk[ranked] > 0, axis=1)]
    if not ranked.size:
        raise ValueError("The sampled mixtures have no expressed genes.")
    return np.asarray(genes)[ranked], bulk[ranked]


def write_table(path, row_name, row_labels, column_labels, matrix):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow([row_name, *column_labels])
        for name, values in zip(row_labels, matrix):
            writer.writerow([name, *(f"{value:.12g}" for value in values)])


def generate(donor_dir, cell_types=None, output_dir=None):
    if N_BULKS < 1:
        raise ValueError("N_BULKS must be positive.")
    if MAX_GENES is not None and MAX_GENES < 1:
        raise ValueError("MAX_GENES must be positive or None.")

    donor_dir = Path(donor_dir)
    labels = read_labels(donor_dir / "singleCellLabels.txt")
    types = select_cell_types(labels, cell_types)
    if not types:
        raise ValueError("The input has no cell types.")
    keep = np.isin(labels, types)
    selected_labels = labels[keep]
    type_indices = [np.flatnonzero(selected_labels == label) for label in types]
    target = CELLS_PER_BULK if CELLS_PER_BULK is not None else min(5000, len(selected_labels) * 5)
    if target < len(types):
        raise ValueError(f"CELLS_PER_BULK must be at least {len(types)} to include every selected type.")

    output_dir = (
        Path(output_dir) if output_dir is not None
        else PROJECT / "bulk_result" / donor_dir.parent.name / donor_dir.name
    )
    names = [f"Mixture{i}" for i in range(1, N_BULKS + 1)]
    print(f"{donor_dir}: {len(selected_labels):,} input cells, {len(types)} types")
    print(f"Generating {N_BULKS} mixtures with {target:,} sampled cells each")
    sampling, fractions = sample_mixtures(
        type_indices, N_BULKS, target, SEED,
    )
    genes, bulk = aggregate_expression(donor_dir / "singleCellExpr.txt", labels, keep, sampling, MAX_GENES)
    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir) as staging:
        bulk_path = Path(staging) / "bulk.txt"
        ratio_path = Path(staging) / "bulkRatio.txt"
        write_table(bulk_path, "gene", genes, names, bulk)
        write_table(ratio_path, "cell_type", types, names, fractions)
        bulk_path.replace(output_dir / bulk_path.name)
        ratio_path.replace(output_dir / ratio_path.name)
    print(f"Saved {len(genes):,} genes and cell-type proportions to {output_dir}")
    return output_dir


def sampling_weights(groups, n_types):
    """Create disjoint donor-cell pools for mixture generation and reference means."""
    rng = np.random.default_rng(EXPERIMENT_SEED)
    fit_cells, reference_cells, reference_types = [], [], []
    for group in range(n_types):
        indices = rng.permutation(np.flatnonzero(groups == group))
        if len(indices) < 2:
            raise ValueError("A cell type has fewer than two cells for a disjoint reference.")
        split = len(indices) // 2
        fit_cells.extend(indices[split:])
        reference_cells.extend(indices[:split])
        reference_types.extend([group] * split)

    fit_cells = np.array(sorted(fit_cells))
    indices = [np.flatnonzero(groups[fit_cells] == i) for i in range(n_types)]
    mixtures, fractions = sample_mixtures(
        indices, EXPERIMENT_BULK_COUNT, EXPERIMENT_CELLS_PER_BULK, EXPERIMENT_SEED,
    )
    if np.any(fractions <= 0):
        raise ValueError("Every pseudo-bulk must contain all cell types.")
    mixtures = mixtures.tocoo()
    reference_types = np.array(reference_types)
    reference_weights = 1.0 / np.bincount(reference_types)[reference_types]
    return coo_matrix(
        (np.concatenate((mixtures.data, reference_weights)),
         (np.concatenate((fit_cells[mixtures.row], reference_cells)),
          np.concatenate((mixtures.col, EXPERIMENT_BULK_COUNT + reference_types)))),
        shape=(len(groups), EXPERIMENT_BULK_COUNT + n_types),
    ).tocsr()


def weighted_expression(path, wanted_genes, weights):
    """Apply cell weights in blocks while reading selected gene rows."""
    destination = {gene.encode("utf-8"): i for i, gene in enumerate(wanted_genes)}
    remaining = set(destination)
    result = np.empty((len(wanted_genes), weights.shape[1]))
    block = np.empty((64, weights.shape[0]))
    count = 0
    positions = np.empty(len(block), dtype=int)
    with path.open("rb", buffering=2**20) as stream:
        barcodes = stream.readline().decode("utf-8-sig").rstrip("\r\n").split("\t")
        if barcodes[0].strip('"').lower() in {"", "gene", "gene_id"}:
            barcodes = barcodes[1:]
        if len(barcodes) != weights.shape[0] or len(set(barcodes)) != len(barcodes):
            raise ValueError(f"Unexpected cell barcode count: {path}")
        for row, line in enumerate(stream, 2):
            start = line.find(b"\t")
            key = line[:start].strip(b'"')
            if key not in destination:
                continue
            if key not in remaining:
                raise ValueError(f"Duplicate selected gene {key!r}: {path}")
            remaining.remove(key)
            read_counts(line, block[count], row)
            positions[count] = destination[key]
            count += 1
            if count == len(block):
                result[positions] = (csr_matrix(block) @ weights).toarray()
                count = 0
        if count:
            result[positions[:count]] = (csr_matrix(block[:count]) @ weights).toarray()
    if remaining or not np.isfinite(result).all() or np.any(result < 0):
        raise ValueError(f"Missing or invalid selected gene values in {path}: {len(remaining)} missing")
    return result


def bulk_and_reference(path, wanted_genes, weights):
    result = weighted_expression(path, wanted_genes, weights)
    return result[:, :EXPERIMENT_BULK_COUNT], result[:, EXPERIMENT_BULK_COUNT:]


def read_marker_inputs(donor):
    labels = read_labels(donor / "singleCellLabels.txt")
    names, groups = np.unique(labels, return_inverse=True)
    rank = len(names)
    source = pd.read_csv(donor / "cellTypeExpr.txt", sep="\t", index_col=0)
    if not source.index.is_unique or set(source.columns) != set(names):
        raise ValueError("Reference profiles and observed labels do not match.")
    markers = read_marker_genes(donor / "markers.txt")
    marker_genes = source.index[source.index.isin(markers)].tolist()
    if len(marker_genes) < rank:
        raise ValueError("Too few marker genes for the fixed rank.")
    return names, groups, marker_genes


def export_experiment_donor(donor):
    bulk_path = donor / "bulk.txt"
    ratio_path = donor / "bulkRatio.txt"
    if bulk_path.exists() and ratio_path.exists():
        return
    if bulk_path.exists() or ratio_path.exists():
        raise FileExistsError(f"Incomplete existing bulk files in {donor}")

    types, labels, genes = read_marker_inputs(donor)
    weights = sampling_weights(labels, len(types))[:, :EXPERIMENT_BULK_COUNT]
    bulk, _ = bulk_and_reference(donor / "singleCellExpr.txt", genes, weights)
    membership = csr_matrix(
        (np.ones(len(labels)), (labels, np.arange(len(labels)))),
        shape=(len(types), len(labels)),
    )
    ratios = (membership @ weights).toarray()
    # Use exact cell counts to eliminate floating point accumulation in ratios.
    counts = np.rint(ratios * EXPERIMENT_CELLS_PER_BULK).astype(int)
    np.testing.assert_allclose(ratios * EXPERIMENT_CELLS_PER_BULK, counts, rtol=0, atol=1e-8)
    if (counts <= 0).any() or np.any(counts.sum(axis=0) != EXPERIMENT_CELLS_PER_BULK):
        raise ValueError(f"Bulk ratios have missing types or unexpected cell counts: {donor}")
    if np.any(bulk.sum(axis=0) <= 0):
        raise ValueError(f"An exported bulk contains no marker expression: {donor}")

    names = [f"Mixture{i}" for i in range(1, EXPERIMENT_BULK_COUNT + 1)]
    with TemporaryDirectory(dir=donor) as temp:
        staged_bulk = Path(temp) / bulk_path.name
        staged_ratios = Path(temp) / ratio_path.name
        write_table(staged_bulk, "gene", genes, names, bulk)
        write_table(staged_ratios, "cell_type", types, names, counts / EXPERIMENT_CELLS_PER_BULK)
        staged_bulk.rename(bulk_path)
        try:
            staged_ratios.rename(ratio_path)
        except OSError:
            bulk_path.rename(staged_bulk)
            raise

    print(
        f"{donor.parent.name}/{donor.name}: {bulk.shape[1]} mixtures, "
        f"{bulk.shape[0]} marker genes, {len(types)} types",
        flush=True,
    )


def export_combined_experiment(source):
    donors = sorted(path.parent for path in source.glob("*/*/singleCellExpr.txt"))
    if not donors:
        raise ValueError(f"No donors found in {source}")
    donors.sort(key=lambda path: (path / "singleCellExpr.txt").stat().st_size)
    with threadpool_limits(limits=2):
        for donor in donors:
            export_experiment_donor(donor)
    print(f"Bulk tables available for {len(donors)} donors.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--list-cell-types", action="store_true", help="Show the labels for DONOR_DIR.")
    mode.add_argument("--combined-experiment", action="store_true", help="Write the marker-NMF bulk inputs for all combined samples.")
    parser.add_argument("--source", type=Path, default=EXPERIMENT_SOURCE, help="Combined sample directory.")
    args = parser.parse_args()
    if args.list_cell_types:
        labels = read_labels(DONOR_DIR / "singleCellLabels.txt")
        print("\n".join(sorted(set(labels))))
        return
    if args.combined_experiment:
        export_combined_experiment(args.source)
    else:
        generate(DONOR_DIR, CELL_TYPES, OUTPUT_DIR)


if __name__ == "__main__":
    main()
