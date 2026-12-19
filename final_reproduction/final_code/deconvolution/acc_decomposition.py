"""NMF and reference pairing for the filtered external tissue."""

import warnings

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.exceptions import ConvergenceWarning

from final_code.preparation.bulk_generation.generate_bulk import write_table
from final_code.preparation.bulk_generation.generate_train_samples import MIXTURES
from final_code.plot.common import draw_heatmap, setup
from .NMF import nmf
from .NMF.generate_pairing_rmse_heatmap import MAX_ITERATIONS, RETRY_ITERATIONS, SEED
from .NMF.pair_celltype import order_for_display, pair_rmse


def decompose(stage, names, genes, bulk, reference, *, render=True):
    rank = len(names)
    nmf.SEED = SEED
    for limit in (MAX_ITERATIONS, RETRY_ITERATIONS):
        nmf.NMF_MAX_ITER = limit
        with warnings.catch_warnings(record=True) as observed:
            warnings.simplefilter("always", ConvergenceWarning)
            proportions, profiles = nmf.fit_components(np.ascontiguousarray(bulk.T), rank)
        if not any(issubclass(note.category, ConvergenceWarning) for note in observed):
            break
    else:
        raise RuntimeError("NMF did not converge at the retry iteration limit.")
    assert np.isfinite(profiles).all() and np.allclose(proportions.sum(axis=1), 1)
    components = [f"Component{i}" for i in range(1, rank + 1)]
    rmse = cdist(profiles.T, reference.T) / np.sqrt(len(genes))
    pairs = pair_rmse(rmse)
    pair_matrix = np.zeros((rank, rank), dtype=int)
    for row, col, _ in pairs:
        pair_matrix[row, col] = 1
    write_table(stage / "nmfExpr.txt", "gene", genes, components, profiles)
    write_table(stage / "nmfRatio.txt", "component", components, MIXTURES, proportions.T)
    write_table(stage / "pairingMatrix.txt", "component", components, names, pair_matrix)
    write_table(stage / "expressionRMSE.txt", "component", components, names, rmse)
    if render:
        record = order_for_display({"rmse": rmse, "types": names}, pairs)
        setup()
        draw_heatmap(record["rmse"], [f"Component{i}" for i in record["component_labels"]],
                     record["types"], len(pairs), "Anterior Cingulate Cortex",
                     f"No added noise  |  100 bulks  |  Fixed rank {rank}", stage / "paired_nmf_rmse.png",
                     marker_count=len(genes), column_width=1.14)
    print(f"NMF converged at rank {rank}. Matched {len(pairs)}/{rank} components.", flush=True)
