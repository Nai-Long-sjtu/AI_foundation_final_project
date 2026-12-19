"""Estimate component counts and decompose pseudo-bulk expression matrices."""

from final_code.paths import PROJECT

from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear, nnls
from sklearn.decomposition import NMF
from threadpoolctl import threadpool_limits
from final_code.preparation.bulk_generation.single_cell import read_marker_genes


BULK_INPUT_FILES = (
    (PROJECT / "combined_CELLxGENE" / "Vasculature" / "TSP25" / "bulk.txt"),
)
# Applies to all configured bulk files. Set to None to use all bulk genes.
MARKER_INPUT_FILE = (PROJECT / "combined_CELLxGENE" / "Vasculature" / "TSP25" / "markers.txt")
OUTPUT_DIR = (PROJECT / "NMF_results" / "marker_only")
USE_COMPONENT_COUNT_SELECTOR = False
REFERENCE_INPUT_FILE = (PROJECT / "combined_CELLxGENE" / "Vasculature" / "TSP25" / "signature.txt")
N_COMPONENTS = 7  # Used when USE_COMPONENT_COUNT_SELECTOR is False.
ABSENT_TYPE_CUTOFF = 0.15
EXTRA_COMPONENT_CUTOFF = 8.0
RELATIVE_SINGULAR_VALUE_CUTOFF = 0.04  # Calibrated on the test_bulk simulations.
GENE_WEIGHT_POWER = 0.25  # Temper the influence of very highly expressed genes.
NMF_MAX_ITER = 3000
SEED = 42
THREADS = 2


def estimate_rank(matrix):
    """Count singular values above the configured fraction of the largest one."""
    singular_values = np.linalg.svd(matrix, compute_uv=False)
    relative = singular_values / singular_values[0]
    return int(np.count_nonzero(relative >= RELATIVE_SINGULAR_VALUE_CUTOFF)), relative


def fit_components(matrix, n_components):
    """Return sample-by-component proportions and gene-by-component profiles."""
    mean_expression = matrix.mean(axis=0)
    floor = np.quantile(mean_expression[mean_expression > 0], 0.25)
    gene_scales = np.maximum(mean_expression, floor) ** GENE_WEIGHT_POWER
    model = NMF(
        n_components=n_components, init="nndsvdar", solver="cd",
        max_iter=NMF_MAX_ITER, tol=1e-4, random_state=SEED,
    )
    loadings = model.fit_transform(matrix / gene_scales)
    column_means = loadings.mean(axis=0)
    if np.any(column_means <= 0):
        raise RuntimeError("NMF returned an unused component. Check the selected component count.")

    # NMF components have arbitrary scales. Estimate positive per-component
    # scales that put the sample weights near the sum-to-one constraint.
    scaled = loadings / column_means
    calibration = lsq_linear(scaled, np.ones(len(scaled)), bounds=(1e-8, np.inf))
    if not calibration.success:
        raise RuntimeError(f"Component scale calibration failed: {calibration.message}")
    scaled *= calibration.x
    totals = scaled.sum(axis=1, keepdims=True)
    if np.any(totals <= 0):
        raise RuntimeError("NMF assigned no components to at least one sample.")
    proportions = scaled / totals

    # Fit a nonnegative profile on the original expression scale for each gene
    # using the reported proportions as the mixture coefficients.
    profiles = np.vstack([nnls(proportions, gene)[0] for gene in matrix.T])
    return proportions, profiles


def reference_evidence(bulk, reference):
    """Measure weak reference contribution and coherent residual variation."""
    x = np.asarray(bulk, dtype=float)
    ref = np.asarray(reference, dtype=float)
    if (x.ndim != 2 or ref.ndim != 2 or x.shape[1] != ref.shape[1]
            or min(x.shape) < len(ref) + 1 or len(ref) < 2):
        raise ValueError("Need aligned bulk and reference matrices with room for all three candidate ranks.")
    if (not np.isfinite(x).all() or not np.isfinite(ref).all()
            or np.any(x < 0) or np.any(ref < 0)
            or np.any(x.sum(axis=1) == 0) or np.any(ref.sum(axis=1) == 0)):
        raise ValueError("Each bulk sample and reference type must have nonzero, finite, nonnegative expression.")
    mean = np.maximum(x.mean(axis=0), ref.mean(axis=0))
    scale = np.maximum(mean, np.quantile(mean[mean > 0], .25))**.5
    x, ref = x/scale, ref/scale
    coefficients = np.vstack([nnls(ref.T, row)[0] for row in x])
    residual = x - coefficients @ ref
    centered = residual - residual.mean(axis=0)
    singular = np.linalg.svd(centered, compute_uv=False)
    return {
        "min_mean": float(len(ref)*coefficients.mean(axis=0).min()),
        "tail_res": float(singular[0]/max(np.median(singular), 1e-12)),
    }


def select_reference_rank(bulk, reference, absent_cutoff=.15, residual_cutoff=8):
    """Favor the higher rank near the thresholds while still requiring evidence."""
    if not np.isfinite([absent_cutoff, residual_cutoff]).all() or absent_cutoff <= 0 or residual_cutoff <= 0:
        raise ValueError("Component-count thresholds must be finite and positive.")
    n = len(reference)
    evidence = reference_evidence(bulk, reference)
    if evidence["min_mean"] < absent_cutoff:
        return n-1
    return n+1 if evidence["tail_res"] >= residual_cutoff else n


def decompose(input_path, output_path, marker_genes=None, *, reference=None):
    bulk = pd.read_csv(input_path, sep="\t", index_col=0)
    if bulk.empty or not bulk.index.is_unique:
        raise ValueError(f"Expected a nonempty gene-by-sample matrix with unique genes: {input_path}")
    if marker_genes is not None:
        bulk = bulk.loc[bulk.index.isin(marker_genes)]
        if bulk.empty:
            raise ValueError(f"No marker gene IDs match the bulk matrix: {input_path}")
        print(f"{input_path}: using {len(bulk):,} shared marker genes")
    matrix = np.ascontiguousarray(bulk.to_numpy(dtype=np.float64).T)
    if not np.isfinite(matrix).all() or np.any(matrix < 0) or np.any(matrix.sum(axis=1) <= 0):
        raise ValueError(f"Every sample must contain finite, nonnegative and nonzero expression on the selected genes: {input_path}")

    if reference is not None:
        shared = bulk.index[bulk.index.isin(reference.index)]
        if shared.empty:
            raise ValueError(f"No reference genes match the selected bulk genes: {input_path}")
        n_components = select_reference_rank(
            bulk.loc[shared].to_numpy(dtype=float).T,
            reference.loc[shared].to_numpy(dtype=float).T,
            ABSENT_TYPE_CUTOFF, EXTRA_COMPONENT_CUTOFF,
        )
        rank_details = f"reference types={len(reference.columns)}, shared genes={len(shared)}, selected {n_components}"
    elif N_COMPONENTS is None:
        n_components, relative = estimate_rank(matrix)
        spectrum = ", ".join(f"{value:.4f}" for value in relative[:n_components + 2])
        rank_details = f"selected {n_components} by SVD, leading relative singular values [{spectrum}]"
    else:
        n_components = N_COMPONENTS
        rank_details = f"fixed at {n_components}"
    if not 1 <= n_components <= min(matrix.shape):
        raise ValueError(f"Invalid number of components for {input_path}: {n_components}")
    proportions, profiles = fit_components(matrix, n_components)
    component_names = [f"Component{i}" for i in range(1, n_components + 1)]
    ratio_table = pd.DataFrame(proportions.T, index=component_names, columns=bulk.columns)
    ratio_table.index.name = "component"
    expression_table = pd.DataFrame(profiles, index=bulk.index, columns=component_names)
    expression_table.index.name = "gene"

    output_path.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_path) as staging:
        ratio_path = Path(staging) / "componentRatio.txt"
        expression_path = Path(staging) / "componentExpr.txt"
        ratio_table.to_csv(ratio_path, sep="\t", float_format="%.12g")
        expression_table.to_csv(expression_path, sep="\t", float_format="%.12g")
        ratio_path.replace(output_path / ratio_path.name)
        expression_path.replace(output_path / expression_path.name)

    error = np.linalg.norm(matrix - proportions @ profiles.T) / np.linalg.norm(matrix)
    print(f"{input_path.name} in {input_path.parent.name}: {rank_details}")
    print(f"  Relative reconstruction error {error:.2%}")
    print(f"  Saved proportions and expression to {output_path}")


def main():
    reference = None
    if USE_COMPONENT_COUNT_SELECTOR:
        reference = pd.read_csv(REFERENCE_INPUT_FILE, sep="\t", index_col=0)
        if reference.empty or not reference.index.is_unique:
            raise ValueError(f"Expected a reference with unique genes: {REFERENCE_INPUT_FILE}")
    elif N_COMPONENTS is not None and (not isinstance(N_COMPONENTS, int) or N_COMPONENTS < 1):
        raise ValueError("Set N_COMPONENTS to a positive integer when the selector is off.")
    marker_genes = read_marker_genes(MARKER_INPUT_FILE) if MARKER_INPUT_FILE is not None else None
    with threadpool_limits(limits=THREADS):
        for input_path in BULK_INPUT_FILES:
            decompose(input_path, OUTPUT_DIR / input_path.parent.name, marker_genes, reference=reference)


if __name__ == "__main__":
    main()
