"""Plot UMAP and the first three PCA coordinates for the combined dataset."""

import argparse
from pathlib import Path
import sys
from time import perf_counter

import h5py
import numpy as np
from numba import set_num_threads
from threadpoolctl import threadpool_limits

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bulk_generation.single_cell import (
    embed_and_cluster, load_expression, read_labels, run_pca, save_figure,
    select_variable_genes,
)
from bulk_generation.generate_singleCell_marker_umap import UNITS, gene_stats, load_counts, sample_plan


INPUT_ROOT = Path(r"D:\course_project\combined_CELLxGENE")
RAW_FILE = Path(r"D:\course_project\Tabula-Sapiens-v2\Tabula-Sapiens-v2-All-Cells.h5ad")
OUTPUT_ROOT = Path(r"D:\course_project\combined_cluster_result")
VARIABLE_GENES = 2000
CHUNKED_NNZ = 40_000_000


def large_sample_expression(raw, raw_ptr, cells, original_labels, gene_count):
    """Select variable genes in bounded batches and load only their expression."""
    batch_count = (len(cells) + 4095) // 4096
    batches = list(zip(np.array_split(cells, batch_count), np.array_split(original_labels, batch_count)))
    totals = np.zeros(gene_count)
    squared = np.zeros(gene_count)
    for indices, labels in batches:
        matrix = load_counts(raw, raw_ptr, indices, gene_count)
        _, codes, counts = np.unique(labels, return_inverse=True, return_counts=True)
        _, means, variances = gene_stats(matrix.data, matrix.indices, matrix.indptr, codes, counts)
        totals += len(indices) * means
        squared += (len(indices) - 1) * variances + len(indices) * means**2
        del matrix
    means = totals / len(cells)
    variances = (squared - len(cells) * means**2) / (len(cells) - 1)
    variable = select_variable_genes(means, variances, VARIABLE_GENES)
    expression = np.empty((len(cells), len(variable)), dtype=np.float32)
    start = 0
    for indices, _ in batches:
        matrix = load_counts(raw, raw_ptr, indices, gene_count)
        end = start + len(indices)
        expression[start:end] = matrix[:, variable].toarray()
        del matrix
        start = end
    return expression


def expression_for_pca(source, raw, raw_ptr, obs_ids, gene_count, sample, labels):
    with source.open("rb") as stream:
        cell_ids = stream.readline().decode("utf-8-sig").rstrip("\r\n").split("\t")
    if len(cell_ids) != len(labels):
        raise ValueError(f"Expression column count does not match combined labels: {source}")
    if sample is not None and np.array_equal(obs_ids[sample[3]], cell_ids):
        if sample[-1] >= CHUNKED_NNZ:
            expression = large_sample_expression(raw, raw_ptr, sample[3], sample[4], gene_count)
        else:
            matrix = load_counts(raw, raw_ptr, sample[3], gene_count)
            _, codes, counts = np.unique(sample[4], return_inverse=True, return_counts=True)
            _, means, variances = gene_stats(matrix.data, matrix.indices, matrix.indptr, codes, counts)
            variable = select_variable_genes(means, variances, VARIABLE_GENES)
            expression = matrix[:, variable].toarray().astype(np.float32)
        expression /= UNITS
        np.log1p(expression, out=expression)
        return expression, labels
    print(f"Using exported expression for {source.parent.parent.name}/{source.parent.name}", flush=True)
    expression, keep = load_expression(source, len(labels), VARIABLE_GENES)
    return expression, labels[keep]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--min-nnz", type=int, default=0)
    parser.add_argument("--max-nnz", type=int, default=2**63)
    args = parser.parse_args()
    if not 0 <= args.shard < args.workers:
        parser.error("Invalid shard")
    sources = sorted(INPUT_ROOT.glob("*/*/singleCellExpr.txt"))
    if not sources:
        raise ValueError(f"No donor matrices found under {INPUT_ROOT}")
    set_num_threads(2)
    with h5py.File(RAW_FILE, "r") as file, threadpool_limits(limits=2):
        raw_plan, raw_ptr, _ = sample_plan(file)
        obs_ids = file["obs/_index"].asstr()[:]
        gene_count = len(file["raw/var/_index"])
        plan = {(sample[0], sample[1]): sample for sample in raw_plan}
        work = []
        for source in sources:
            key = (source.parent.parent.name, source.parent.name)
            sample = plan.get(key)
            nnz = sample[-1] if sample is not None else source.stat().st_size // 16
            if args.min_nnz <= nnz < args.max_nnz:
                work.append((nnz, key, source, sample))
        work.sort()
        for _, (tissue, donor), source, sample in work[args.shard::args.workers]:
            output = OUTPUT_ROOT / tissue / f"{donor}.jpg"
            if output.is_file():
                continue
            start = perf_counter()
            labels = read_labels(source.with_name("singleCellLabels.txt"))
            expression, labels = expression_for_pca(
                source, file["raw/X"], raw_ptr, obs_ids, gene_count, sample, labels
            )
            coordinates, variance = run_pca(expression)
            del expression
            adata = embed_and_cluster(coordinates, 1.0)
            save_figure(adata, variance, labels, tissue, donor, output, "Combined cell type")
            print(
                f"Saved {tissue}/{donor}: {len(labels):,} cells, {len(set(labels))} types, "
                f"{perf_counter() - start:.1f}s",
                flush=True,
            )


if __name__ == "__main__":
    main()
