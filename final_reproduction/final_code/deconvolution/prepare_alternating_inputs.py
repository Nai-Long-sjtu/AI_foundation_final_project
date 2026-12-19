"""Read combined donor exports and prepare NMF starts and reference variances."""

import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning

from final_code.deconvolution.NMF import nmf
from final_code.deconvolution.NMF.generate_pairing_rmse_heatmap import MAX_ITERATIONS, RETRY_ITERATIONS, SEED
from final_code.preparation.bulk_generation.single_cell import read_counts, read_labels


def reference_variance(donor, genes, names):
    labels = read_labels(donor / "singleCellLabels.txt")
    groups = pd.Index(names).get_indexer(labels)
    if np.any(groups < 0):
        raise ValueError(f"Invalid cell labels in {donor}")
    rng = np.random.default_rng(SEED)
    held_out = np.zeros(len(labels), dtype=bool)
    for group in range(len(names)):
        indices = rng.permutation(np.flatnonzero(groups == group))
        held_out[indices[:len(indices) // 2]] = True
    group = groups[held_out]
    sizes = np.bincount(group, minlength=len(names))
    if np.any(sizes < 2):
        raise ValueError(f"Missing held-out reference cells for variance estimation: {donor}")

    gene_index = {gene.encode("utf-8"): index for index, gene in enumerate(genes)}
    remaining = set(gene_index)
    counts = np.empty(len(labels))
    variance = np.empty((len(genes), len(names)))
    with (donor / "singleCellExpr.txt").open("rb", buffering=2**20) as stream:
        barcodes = stream.readline().decode("utf-8-sig").rstrip("\r\n").split("\t")
        if barcodes[0].strip('"').lower() in {"", "gene", "gene_id"}:
            barcodes = barcodes[1:]
        if len(barcodes) != len(labels) or len(set(barcodes)) != len(labels):
            raise ValueError(f"Unexpected cell barcodes in {donor}")
        for number, line in enumerate(stream, 2):
            gene = line[:line.find(b"\t")].strip(b'"')
            if gene not in gene_index:
                continue
            if gene not in remaining:
                raise ValueError(f"Duplicate selected gene {gene!r} in {donor}")
            remaining.remove(gene)
            read_counts(line, counts, number)
            values = counts[held_out]
            sums = np.bincount(group, weights=values, minlength=len(names))
            squares = np.bincount(group, weights=values**2, minlength=len(names))
            variance[gene_index[gene]] = np.maximum(0, (squares - sums**2 / sizes) / (sizes - 1))
    if remaining:
        raise ValueError(f"Missing {len(remaining)} bulk genes from {donor}")
    return variance


def prepare_sample(donor):
    bulk = pd.read_csv(donor / "bulk.txt", sep="\t", index_col=0)
    truth = pd.read_csv(donor / "bulkRatio.txt", sep="\t", index_col=0).loc[:, bulk.columns]
    names = truth.index.tolist()
    ref = pd.read_csv(donor / "cellTypeExpr.txt", sep="\t", index_col=0).loc[bulk.index, names]
    variance = reference_variance(donor, bulk.index, names)
    nmf.SEED = SEED
    matrix = np.ascontiguousarray(bulk.to_numpy().T)
    for limit in (MAX_ITERATIONS, RETRY_ITERATIONS):
        nmf.NMF_MAX_ITER = limit
        with warnings.catch_warnings(record=True) as notes:
            warnings.simplefilter("always", ConvergenceWarning)
            proportions, profiles = nmf.fit_components(matrix, len(names))
        if not any(issubclass(note.category, ConvergenceWarning) for note in notes):
            break
    else:
        raise RuntimeError(f"NMF did not converge for {donor}")
    markers = pd.read_csv(donor / "markers.txt", sep="\t").drop_duplicates(["cell_type", "gene"])
    marked = pd.crosstab(markers["gene"], markers["cell_type"]).reindex(
        index=bulk.index, columns=names, fill_value=0,
    ).to_numpy() > 0
    return dict(
        bulk=bulk.to_numpy(), truth=truth.to_numpy(), reference=ref.to_numpy(),
        names=np.asarray(names), genes=bulk.index.to_numpy(dtype=str), mixtures=bulk.columns.to_numpy(dtype=str),
        marker=marked, variance=variance, proportions=proportions.T, profiles=profiles,
    )


