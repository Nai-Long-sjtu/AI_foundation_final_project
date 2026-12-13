"""Rebuild the existing clean ACC mixtures on the 800-gene model input."""

from final_code.paths import FINAL_CODE

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from final_code.preparation.bulk_generation.run_acc_filtered_bulk import SOURCE, decompose, generate, table
from final_code.preparation.bulk_generation.generate_bulk import write_table
from final_code.preparation.bulk_generation.generate_singleCell_marker_umap import MARKER_COUNT, select_markers
from final_code.preparation.bulk_generation.generate_train_samples import MIXTURES
from final_code.preparation.bulk_generation.single_cell import read_labels

OUTPUT = FINAL_CODE / "preparation" / "acc_e1d0"


def prepare(source, output):
    original = table(source / "bulk.txt")
    original_ratios = table(source / "bulkRatio.txt").loc[:, original.columns]
    names = original_ratios.index
    reference = table(source / "cellTypeExpr.txt").loc[:, names]
    labels = read_labels(source / "singleCellLabels.txt")
    groups = names.get_indexer(labels)
    assert (groups >= 0).all() and set(original.index) <= set(reference.index)
    ordered = select_markers(reference.to_numpy())
    original_genes = set(original.index)
    additions = []
    # Retain the original panel and fill the remaining slots across types.
    for row in range(max(map(len, ordered))):
        for indices in ordered:
            if row < len(indices):
                gene = reference.index[indices[row]]
                if gene not in original_genes:
                    additions.append(gene)
    selected = original_genes | set(additions[:MARKER_COUNT - len(original_genes)])
    genes = [gene for gene in reference.index if gene in selected]
    assert len(genes) == MARKER_COUNT

    output.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(2):
        x, r, truth = generate(output, names, groups, genes, single_cell_matrix=source / "singleCellExpr.txt")
        expanded = pd.DataFrame(x, index=genes, columns=MIXTURES)
        np.testing.assert_allclose(expanded.loc[original.index, original.columns], original,
                                   rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(table(output / "bulkRatio.txt"), original_ratios, rtol=0, atol=1e-12)
        write_table(output / "trueExpr.txt", "gene", genes, names, truth)
        decompose(output, names, genes, x, r, render=False)
    print(f"Replayed {x.shape[1]} clean mixtures and verified the {len(original_genes)} original marker rows.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    prepare(args.source, args.output)
