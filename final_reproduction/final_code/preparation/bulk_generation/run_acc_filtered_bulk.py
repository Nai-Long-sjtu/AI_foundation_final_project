"""Filter the current ACC annotation, generate clean bulk and match its NMF spectra."""

from final_code.paths import EXPERIMENTS, PROJECT

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from threadpoolctl import threadpool_limits

SOURCE = PROJECT / "Anterior_Cingulate_Cortex"
ORIGINAL = EXPERIMENTS / "acc_bulk_experiment" / "original"
EXCLUDED = ("cerebral_cortex_endothelial_cell", "vascular_leptomeningeal_cell")
SEED = 42

from final_code.preparation.bulk_generation.generate_bulk import EXPERIMENT_CELLS_PER_BULK, weighted_expression, write_table
from final_code.preparation.bulk_generation.generate_train_samples import (
    MIXTURES, draw_quotas, mean_weights, pooled_cell_type_expression, sampling_pools,
)
from final_code.preparation.bulk_generation.single_cell import read_counts, read_labels
from final_code.deconvolution.acc_decomposition import decompose


def table(path):
    return pd.read_csv(path, sep="\t", index_col=0)


def filter_cells(source_dir, stage):
    labels = read_labels(source_dir / "singleCellLabels.txt")
    if not set(EXCLUDED) <= set(labels):
        raise ValueError("Expected both cell types to be present in the source.")
    keep = np.flatnonzero(~np.isin(labels, EXCLUDED))
    selected = labels[keep]
    names = pd.Index(table(source_dir / "cellTypeExpr.txt").columns).drop(list(EXCLUDED))
    groups = names.get_indexer(selected)
    assert (groups >= 0).all() and len(set(selected)) == len(names)
    sizes = np.bincount(groups)
    counts = np.empty(len(labels))
    genes, means = [], []
    with (source_dir / "singleCellExpr.txt").open("rb", buffering=2**20) as source, (
        stage / "singleCellExpr.txt"
    ).open("wb", buffering=2**20) as output:
        barcodes = source.readline().rstrip(b"\r\n").split(b"\t")
        if barcodes[0].strip(b'"').lower() in (b"", b"gene", b"gene_id"):
            barcodes = barcodes[1:]
        assert len(barcodes) == len(set(barcodes)) == len(labels)
        columns = (keep + 1).tolist()
        output.write(b"\t".join(barcodes[i] for i in keep) + b"\n")
        for number, line in enumerate(source, 2):
            row = line.rstrip(b"\r\n").split(b"\t")
            read_counts(line, counts, number)
            genes.append(row[0].decode("utf-8").strip('"'))
            means.append(np.bincount(groups, weights=counts[keep]) / sizes)
            output.write(b"\t".join([row[0], *(row[i] for i in columns)]) + b"\n")
    assert len(genes) == len(set(genes))
    profiles = pd.DataFrame(means, index=genes, columns=names)
    markers = pd.read_csv(source_dir / "markers.txt", sep="\t", dtype=str)
    markers = markers[markers.cell_type.isin(names)]
    assert set(markers.cell_type) == set(names) and set(markers.gene) <= set(genes)
    marker_set = set(markers.gene)
    marker_genes = [gene for gene in genes if gene in marker_set]

    pd.DataFrame({"value": selected}).to_csv(stage / "singleCellLabels.txt", sep="\t", index=False)
    profiles.to_csv(stage / "cellTypeExpr.txt", sep="\t", index_label=False, float_format="%.12g")
    markers.to_csv(stage / "markers.txt", sep="\t", index=False)
    pd.DataFrame({"value": markers.gene.drop_duplicates()}).to_csv(stage / "sigGenes.txt", sep="\t", index=False)
    profiles.loc[marker_genes].to_csv(stage / "signature.txt", sep="\t", index_label=False, float_format="%.12g")
    (stage / "nCellTypes.txt").write_text(f"value\n{len(names)}\n", encoding="utf-8")
    removed = {name: int(np.count_nonzero(labels == name)) for name in EXCLUDED}
    print(f"Removed {removed}. Kept {len(selected):,} cells, {len(names)} types and {len(marker_genes)} markers.",
          flush=True)
    return names, groups, marker_genes


def generate(stage, names, groups, genes, *, single_cell_matrix=None):
    rank = len(names)
    pools = sampling_pools(groups, rank)
    fractions_rng = np.random.default_rng(np.random.SeedSequence([SEED, 1, 1]))
    cells_rng = np.random.default_rng(np.random.SeedSequence([SEED, 2, 1]))
    quotas = draw_quotas(fractions_rng, rank, set())
    rows = len(MIXTURES)
    proportions = quotas / EXPERIMENT_CELLS_PER_BULK
    mixture_weights = mean_weights(pools, quotas, len(groups), cells_rng)
    held_out = np.ones(len(groups), dtype=bool)
    held_out[np.concatenate(pools)] = False
    indices = np.flatnonzero(held_out)
    ref_groups = groups[indices]
    ref_weights = csr_matrix((1 / np.bincount(ref_groups)[ref_groups], (indices, ref_groups)),
                             shape=(len(groups), rank))
    weights = hstack((mixture_weights, ref_weights), format="csr")
    matrix_path = stage / "singleCellExpr.txt" if single_cell_matrix is None else single_cell_matrix
    values = weighted_expression(matrix_path, genes, weights)
    means = values[:, :rows*rank].reshape(len(genes), rows, rank)
    bulk = np.einsum("gmc,mc->gm", means, proportions)
    reference = values[:, rows*rank:]
    assert rows == 100 and (quotas > 0).all() and len(np.unique(quotas, axis=0)) == 100
    assert (quotas.sum(axis=1) == EXPERIMENT_CELLS_PER_BULK).all() and (bulk.sum(axis=0) > 0).all()
    write_table(stage / "bulk.txt", "gene", genes, MIXTURES, bulk)
    write_table(stage / "bulkRatio.txt", "cell_type", names, MIXTURES, proportions.T)
    write_table(stage / "referenceExpr.txt", "gene", genes, names, reference)
    return bulk, reference, pooled_cell_type_expression(means, quotas)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ORIGINAL)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".acc_bulk_", dir=output.parent) as temp, threadpool_limits(2):
        stage = Path(temp) / "filtered"
        stage.mkdir()
        names, groups, genes = filter_cells(args.source, stage)
        bulk, reference, truth = generate(stage, names, groups, genes)
        write_table(stage / "trueExpr.txt", "gene", genes, names, truth)
        decompose(stage, names, genes, bulk, reference)
        stage.rename(output)


if __name__ == "__main__":
    main()
