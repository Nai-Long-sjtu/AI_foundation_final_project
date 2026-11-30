"""Plot donor UMAP and PCA using only each donor's marker genes."""

import argparse
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import pandas as pd
from numba import set_num_threads
from threadpoolctl import threadpool_limits

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bulk_generation.single_cell import embed_and_cluster, read_counts, read_labels, run_pca, save_figure


INPUT_ROOT = Path(r"D:\course_project\combined_CELLxGENE")
OUTPUT_ROOT = Path(r"D:\course_project\combined_cluster_result")


def marker_expression(path, marker_genes, n_cells):
    """Read marker rows from the already normalized gene-by-cell matrix."""
    positions = {gene.encode("utf-8"): i for i, gene in enumerate(marker_genes)}
    remaining = set(positions)
    expression = np.empty((len(positions), n_cells), dtype=np.float32)
    counts = np.empty(n_cells, dtype=np.float64)
    with path.open("rb", buffering=1 << 20) as source:
        header = source.readline().decode("utf-8-sig").rstrip("\r\n").split("\t")
        if header[0].strip('"').lower() in {"", "gene", "gene_id"}:
            header = header[1:]
        if len(header) != n_cells or len(set(header)) != n_cells:
            raise ValueError(f"Cell barcodes do not match labels: {path}")
        for row, line in enumerate(source, start=2):
            gene = line[:line.find(b"\t")].strip(b'"')
            if gene not in positions:
                continue
            if gene not in remaining:
                raise ValueError(f"Duplicate marker gene {gene!r}: {path}")
            read_counts(line, counts, row)
            np.log1p(counts, out=counts)
            expression[positions[gene]] = counts
            remaining.remove(gene)
    if remaining:
        missing = ", ".join(gene.decode("utf-8") for gene in sorted(remaining)[:10])
        raise ValueError(f"{len(remaining)} markers are missing from {path}: {missing}")
    return np.ascontiguousarray(expression.T)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--shard", type=int, default=0)
    args = parser.parse_args()
    if not 0 <= args.shard < args.workers:
        parser.error("Invalid shard")

    samples = sorted(
        donor for tissue in INPUT_ROOT.iterdir() if tissue.is_dir()
        for donor in tissue.iterdir() if donor.is_dir()
    )
    if not samples:
        raise ValueError(f"No samples in {INPUT_ROOT}")
    samples.sort(key=lambda sample: (sample / "singleCellExpr.txt").stat().st_size)
    set_num_threads(2)
    work = samples[args.shard::args.workers]
    with threadpool_limits(limits=2):
        for i, sample in enumerate(work, 1):
            tissue, donor = sample.parent.name, sample.name
            output = args.output / tissue / f"{donor}.jpg"
            if output.is_file():
                continue
            start = perf_counter()
            labels = read_labels(sample / "singleCellLabels.txt")
            rows = pd.read_csv(sample / "markers.txt", sep="\t", dtype=str, keep_default_na=False)
            if (rows[["cell_type", "gene"]].eq("").any().any() or set(rows["cell_type"]) != set(labels)):
                raise ValueError(f"Marker labels do not match cell labels: {sample}")
            genes = rows["gene"].drop_duplicates().tolist()
            if len(genes) < 3 or len(labels) < 4:
                raise ValueError(f"PCA needs at least three markers and four cells: {sample}")
            expression = marker_expression(sample / "singleCellExpr.txt", genes, len(labels))
            coordinates, variance = run_pca(expression)
            del expression
            adata = embed_and_cluster(coordinates, 1.0)
            save_figure(adata, variance, labels, tissue, donor, output, "Combined cell type")
            print(
                f"{i}/{len(work)} {tissue}/{donor}: {len(genes)} markers, {len(labels):,} cells, "
                f"{len(set(labels))} types, {perf_counter() - start:.1f}s",
                flush=True,
            )


if __name__ == "__main__":
    main()
