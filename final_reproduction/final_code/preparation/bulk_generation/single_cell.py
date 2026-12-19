"""Shared readers, normalization and three-panel plots for single-cell exports."""

from collections import Counter
import math
from pathlib import Path
from tempfile import NamedTemporaryFile
from textwrap import fill

import numpy as np
import pandas as pd
from numba import njit


SEED = 42
TARGET_SUM = 10_000


@njit
def parse_integer_row(raw, counts):
    """Fill the reusable row buffer and return False for noninteger TSV."""
    index = 0
    for column in range(len(counts)):
        if index >= len(raw):
            return False
        value = int(raw[index]) - 48
        if not 0 <= value <= 9:
            return False
        index += 1
        while index < len(raw) and raw[index] != 9:
            digit = int(raw[index]) - 48
            if not 0 <= digit <= 9 or value > 900_719_925_474_098:
                return False
            value = value * 10 + digit
            index += 1
        counts[column] = value
        if column < len(counts) - 1:
            if index == len(raw):
                return False
            index += 1
    return index == len(raw)


def read_counts(line, buffer, row_number):
    separator = line.find(b"\t")
    if separator < 1:
        raise ValueError(f"Missing gene or counts on expression row {row_number}")
    start = separator + 1
    end = len(line)
    if line.endswith(b"\n"):
        end -= 2 if line.endswith(b"\r\n") else 1
    raw = np.frombuffer(line, dtype=np.uint8, count=end - start, offset=start)
    if parse_integer_row(raw, buffer):
        return
    try:
        parsed = np.asarray(line[start:end].split(b"\t"), dtype=np.float64)
    except ValueError as exc:
        raise ValueError(f"Invalid count on expression row {row_number}") from exc
    if parsed.size != buffer.size or not np.isfinite(parsed).all() or (parsed < 0).any():
        raise ValueError(f"Invalid counts or column count on expression row {row_number}")
    buffer[:] = parsed


def read_labels(path):
    with path.open(encoding="utf-8-sig") as source:
        if source.readline().strip().strip('"') != "value":
            raise ValueError(f"Expected a 'value' header in {path.name}")
        return np.asarray(
            [line.strip().strip('"') or "Unannotated" for line in source],
            dtype=object,
        )


def read_marker_genes(marker_path):
    markers = pd.read_csv(marker_path, sep="\t", encoding="utf-8-sig", dtype=str)
    # markers.txt uses 'gene'; the one-column sigGenes.txt uses 'value'.
    column = "gene" if "gene" in markers else "value"
    if column not in markers:
        raise ValueError(f"Expected a 'gene' or 'value' column in marker file: {marker_path}")
    genes = set(markers[column].dropna().str.strip()) - {""}
    if not genes:
        raise ValueError(f"Marker file contains no gene IDs: {marker_path}")
    return genes


def select_variable_genes(means, variances, limit):
    """Rank dispersion within expression-mean bins as in Seurat's HVG method."""
    candidates = np.flatnonzero((means > 0) & (variances > 0))
    if candidates.size <= limit:
        return candidates
    dispersion = np.log(variances[candidates] / means[candidates])
    bins = pd.cut(np.log1p(means[candidates]), bins=20)
    groups = pd.Series(dispersion).groupby(bins, observed=True)
    mean = groups.transform("mean").to_numpy()
    deviation = groups.transform("std").to_numpy()
    normalized = np.ones_like(dispersion)
    np.divide(dispersion - mean, deviation, out=normalized, where=deviation > 0)
    normalized[deviation == 0] = 0
    ranking = np.argsort(-normalized, kind="stable")
    return np.sort(candidates[ranking[:limit]])


def load_expression(path, n_labels, gene_limit):
    """Read the variable genes without storing the full dense expression matrix."""
    with path.open("rb", buffering=2**20) as source:
        header = source.readline().decode("utf-8-sig").rstrip("\r\n").split("\t")
        if header and header[0].strip('"').lower() in {"", "gene", "gene_id"}:
            header = header[1:]
        if len(header) != n_labels or len(set(header)) != len(header):
            raise ValueError(f"Expected {n_labels} distinct barcodes, found {len(header)} columns")
        first_gene = source.tell()
        counts = np.empty(len(header), dtype=np.float64)
        totals = np.zeros_like(counts)
        for row, line in enumerate(source, start=2):
            read_counts(line, counts, row)
            totals += counts

        keep = totals > 0
        n_cells = int(keep.sum())
        if n_cells < 4:
            raise ValueError(f"UMAP and PCA require at least 4 nonempty cells, found {n_cells}")
        scale = np.zeros_like(counts)
        np.divide(TARGET_SUM, totals, out=scale, where=keep)

        source.seek(first_gene)
        offset = first_gene
        offsets, means, variances = [], [], []
        for row, line in enumerate(source, start=2):
            read_counts(line, counts, row)
            counts *= scale
            mean = counts.sum() / n_cells
            variance = (np.dot(counts, counts) - n_cells * mean**2) / (n_cells - 1)
            offsets.append(offset)
            means.append(mean)
            variances.append(variance)
            offset += len(line)

        genes = select_variable_genes(np.asarray(means), np.asarray(variances), gene_limit)
        if genes.size < 3:
            raise ValueError(f"Three principal components require at least 3 variable genes, found {genes.size}")
        matrix = np.empty((genes.size, n_cells), dtype=np.float32)
        for position, gene in enumerate(genes):
            source.seek(offsets[gene])
            read_counts(source.readline(), counts, int(gene) + 2)
            counts *= scale
            np.log1p(counts, out=counts)
            matrix[position] = counts[keep]
    return matrix.T, keep


def run_pca(expression):
    from sklearn.decomposition import PCA

    n_cells, n_genes = expression.shape
    n_components = min(30, n_cells - 1, n_genes)
    pca = PCA(
        n_components=n_components, svd_solver="randomized", iterated_power=4,
        copy=False, random_state=SEED,
    )
    return np.ascontiguousarray(pca.fit_transform(expression)), pca.explained_variance_ratio_


def embed_and_cluster(coordinates, resolution):
    import scanpy as sc
    from anndata import AnnData

    adata = AnnData(shape=(len(coordinates), 0))
    adata.obsm["X_pca"] = coordinates
    sc.pp.neighbors(adata, n_neighbors=min(15, len(coordinates) - 1), use_rep="X_pca", random_state=SEED)
    sc.tl.leiden(adata, resolution=resolution, flavor="igraph", n_iterations=2, directed=False)
    sc.tl.umap(adata, random_state=SEED)
    return adata


def save_figure(adata, variance, labels, tissue, donor, output, color_by):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_hex
    from matplotlib.lines import Line2D

    names = sorted(set(labels), key=str.casefold)
    tab20 = plt.get_cmap("tab20").colors
    palette = list(tab20[::2] + tab20[1::2])
    if len(names) > len(palette):
        palette.extend(plt.get_cmap("tab20b").colors)
        palette.extend(plt.get_cmap("tab20c").colors)
    if len(names) > len(palette):
        palette.extend(plt.get_cmap("hsv")(np.linspace(0, 1, len(names) - len(palette), endpoint=False)))
    colors = dict(zip(names, map(to_hex, palette)))
    sizes = Counter(labels)
    order = sorted(names, key=lambda name: -sizes[name])
    point_size = float(np.clip(6000 / len(labels), 2, 15))
    legend_columns = min(5, len(names))
    legend_names = [fill(name.replace("_", " "), width=29) for name in names]
    legend_height = 0.30 * math.ceil(len(names) / legend_columns)
    if any("\n" in name for name in legend_names):
        legend_height *= 1.45
    height = 5.7 + legend_height
    fig, axes = plt.subplots(1, 3, figsize=(16.8, height), facecolor="white")
    try:
        fig.suptitle(f"{tissue.replace('_', ' ')}  ·  {donor}", fontsize=17, fontweight="bold", y=1 - 0.22 / height)
        fig.text(0.5, 1 - 0.54 / height, f"{len(labels):,} cells", ha="center", color="#4b5563", fontsize=10)
        pca = adata.obsm["X_pca"]
        pc1, pc2, pc3 = [f"PC{i + 1} ({fraction:.1%})" for i, fraction in enumerate(variance[:3])]
        panels = [
            (adata.obsm["X_umap"], "UMAP", "UMAP 1", "UMAP 2"),
            (pca[:, :2], "PCA · PC1 vs PC2", pc1, pc2),
            (pca[:, 1:3], "PCA · PC2 vs PC3", pc2, pc3),
        ]
        for ax, (coordinates, title, xlabel, ylabel) in zip(axes, panels):
            for name in order:
                points = coordinates[labels == name]
                ax.scatter(points[:, 0], points[:, 1], s=point_size, c=colors[name], alpha=0.8, linewidths=0)
            ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(labelsize=9)
        handles = [
            Line2D([], [], marker="o", linestyle="none", color=colors[name], markersize=5)
            for name in names
        ]
        fig.legend(
            handles, legend_names, loc="lower center", bbox_to_anchor=(0.5, 0.10 / height),
            ncol=legend_columns, fontsize=8, frameon=False, title=color_by,
            handletextpad=0.45, columnspacing=1.4,
        )
        fig.subplots_adjust(left=0.075, right=0.975, wspace=0.30,
                            top=1 - 0.96 / height, bottom=(0.82 + legend_height) / height)
        output.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=output.parent, suffix=".tmp", delete=False) as temp:
            temporary = Path(temp.name)
        try:
            fig.savefig(temporary, format="jpeg", dpi=200, pil_kwargs={"quality": 92})
            temporary.replace(output)
        finally:
            temporary.unlink(missing_ok=True)
    finally:
        plt.close(fig)
