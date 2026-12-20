"""Shared styles and plot primitives for the final figures."""

import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors, patheffects
from matplotlib.patches import Rectangle
from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator
import numpy as np

ATTENTION_LABEL = "Attention Model"
SCENES = {
    "regular": "Same donor, full match",
    "masked": "Same donor, masked",
    "cross_donor": "Cross-donor, full match",
    "cross_donor_unknown": "Cross-donor, unknown type",
}
ONE_UNKNOWN_TYPE = "1 unknown type"
COMPARISON_SCENES = {
    "regular": "Same donor",
    "masked": f"Same donor, {ONE_UNKNOWN_TYPE}",
    "cross_donor": "Cross-donor",
    "cross_donor_unknown": f"Cross-donor, {ONE_UNKNOWN_TYPE}",
}
ARCH_COLORS = {
    "E1D0": "#00766c", "E1D1": "#4e64a2", "E2D0": "#93609d", "E2D1": "#bc5e3d",
    "Single-cell input": "#956200", "Bulk input": "#3b7e45",
}
METHOD_COLORS = {
    "E1D0": ARCH_COLORS["E1D0"], "Alternating solver": "#a75a2f",
    "NMF": "#4a6287", "Dual Simplex": "#4a6287", "CDSeqR": "#4a6287",
    "MuSiC": "#704b96", "BayesPrism": "#704b96", "DWLS": "#704b96",
    "PREDE": "#376e42", "SECRET": "#376e42", "EPIC": "#376e42",
}
METHOD_LABELS = {"Alternating solver": "Alternating Solver", "E1D0": ATTENTION_LABEL}
MISSING_PROPORTION_METHODS = (
    "Dual Simplex", "CDSeqR", "PREDE", "SECRET", "EPIC", "Alternating solver", "E1D0",
)
INK = "#152538"
MUTED = "#526176"
GRID = "#e4eaf1"
METRICS = ("Proportion MAE (percentage points)", "Expression MAE")
RMSE_COLORMAP = colors.LinearSegmentedColormap.from_list(
    "rmse_white_to_blue", ["#ffffff", "#dbeafe", "#8cb9f0", "#377dcd", "#084594"]
)

def save(fig, path):
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


def setup():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
        "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": INK,
        "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False,
        "axes.spines.left": False, "axes.titleweight": "bold",
        "axes.axisbelow": True, "figure.facecolor": "white",
        "savefig.facecolor": "white", "pdf.fonttype": 42,
    })


def draw_heatmap(rmse, row_labels, col_labels, n_matched, title, subtitle, path, *, marker_count=800,
                 column_width=0.67):
    n_rows, n_cols = rmse.shape
    fig_w = max(6.4, 2.4 + column_width * n_cols)
    fig_h = max(5.1, 3.0 + 0.47 * n_rows)
    fig = plt.figure(figsize=(fig_w, fig_h))
    left, bottom, right, top = 1.34, 1.63, 0.91, 0.97
    ax = fig.add_axes([left / fig_w, bottom / fig_h, 1 - (left + right) / fig_w,
                       1 - (bottom + top) / fig_h])
    cax = fig.add_axes([1 - 0.64 / fig_w, bottom / fig_h, 0.15 / fig_w,
                        1 - (bottom + top) / fig_h])
    plot_rmse_matrix(ax, cax, rmse, row_labels, col_labels, n_matched)
    fig.text(0.045, 1 - 0.27 / fig_h, title, fontsize=17, weight="bold", va="top")
    fig.text(0.045, 1 - 0.58 / fig_h, subtitle, fontsize=9, color=MUTED, va="top")
    fig.text(0.045, 0.17 / fig_h,
             f"Outlined cells show the {n_matched} assigned matches. RMSE uses {marker_count:,} marker genes.",
             fontsize=8, color=MUTED)
    save(fig, path)


def plot_rmse_matrix(ax, cax, rmse, row_labels, col_labels, n_matched, *, label_width=15, label_size=8,
                     row_label_size=9):
    n_rows, n_cols = rmse.shape
    vmax = max(rmse.max(), np.finfo(float).eps)
    mesh = ax.imshow(rmse, cmap=RMSE_COLORMAP, vmin=0, vmax=vmax, aspect="auto")
    fig = ax.get_figure()
    colorbar = fig.colorbar(mesh, cax=cax)
    colorbar.locator = MaxNLocator(5)
    colorbar.update_ticks()
    cax.set_title("RMSE", fontsize=9, pad=6)
    colorbar.outline.set_visible(False)
    labels = [s.replace("_", " ") for s in col_labels]
    if label_width is not None:
        labels = [textwrap.fill(s, label_width) for s in labels]
    ax.set_xticks(range(n_cols), labels, fontsize=label_size)
    ax.set_yticks(range(n_rows), [s.replace("Component", "Component ") for s in row_labels], fontsize=row_label_size)
    ax.tick_params(axis="both", length=0, pad=5)
    ax.set_xlabel("Reference cell type", labelpad=10)
    ax.set_ylabel("NMF component", labelpad=8)
    for row, col in np.ndindex(rmse.shape):
        value = rmse[row, col]
        r, g, b, _ = mesh.cmap(mesh.norm(value))
        shade = "#fff" if 0.2126 * r + 0.7152 * g + 0.0722 * b < 0.5 else "#101820"
        ax.text(col, row, f"{value:.2f}", color=shade, ha="center", va="center", fontsize=8.5,
                weight="bold" if row == col and row < n_matched else "normal")
    for i in range(n_matched):
        rect = Rectangle((i - 0.48, i - 0.48), 0.96, 0.96, fill=False,
                         edgecolor="white", linewidth=1.5)
        rect.set_path_effects([patheffects.withStroke(linewidth=2.7, foreground="#162030"),
                               patheffects.Normal()])
        ax.add_patch(rect)


def boxes(ax, values, positions, palette, *, horizontal, width):
    for errs in values:
        assert len(errs) and np.isfinite(errs).all() and min(errs) >= 0
    artists = ax.boxplot(values, positions=positions, widths=width, orientation=(
        "horizontal" if horizontal else "vertical"), manage_ticks=False, patch_artist=True,
        showfliers=False,
        medianprops={"color": INK, "linewidth": 1.45},
        whiskerprops={"color": MUTED, "linewidth": 0.9},
        capprops={"color": MUTED, "linewidth": 0.9})
    for box, color in zip(artists["boxes"], palette):
        box.set_facecolor(colors.to_rgba(color, 0.24))
        box.set_edgecolor(color)
        box.set_linewidth(1.2)


def error_scale(axes, values, metric, *, horizontal):
    cap = 1.06 * max(max(errs) for errs in values)
    threshold = (1.0, 0.15)[metric]
    ticks = ([0, 0.5, 1, 2, 5, 10, 20, 50, 100] if metric == 0
             else [0, 0.075, 0.15, 0.3, 0.6, 1, 2, 5, 10, 20, 50, 100])
    for ax in axes:
        axis = ax.xaxis if horizontal else ax.yaxis
        if cap > 6 * threshold:
            set_scale = ax.set_xscale if horizontal else ax.set_yscale
            set_scale("symlog", linthresh=threshold, linscale=0.85)
            axis.set_major_locator(FixedLocator([v for v in ticks if v <= cap]))
        else:
            axis.set_major_locator(MaxNLocator(6))
        axis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
        (ax.set_xlim if horizontal else ax.set_ylim)(0, cap)
        ax.grid(axis="x" if horizontal else "y", color=GRID, linewidth=0.8)
        ax.tick_params(axis="both", length=0, pad=5)


def format_error_axis(ax, ticks, *, headroom=False):
    ax.set_yticks(ticks)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    upper = ticks[-1]
    if headroom:
        # The limits of the drawn boxes and whiskers exclude hidden fliers.
        upper = max(upper, ax.dataLim.ymax)
        transform = ax.yaxis.get_transform()
        upper = transform.inverted().transform([1.07 * transform.transform([upper])[0]])[0]
    ax.set_ylim(0, upper)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.tick_params(axis="both", length=0, pad=5)
    ax.tick_params(axis="y", which="minor", length=0)


def linear_error_scale(ax, maximum, tick_step, *, headroom=False):
    ax.set_yscale("linear")
    ticks = np.linspace(0, maximum, round(maximum / tick_step) + 1)
    format_error_axis(ax, ticks, headroom=headroom)


def label_panels(fig, panels, letters, *, top_offset=2, fontsize=14, align_left=False):
    """Right-align each panel letter to the left of all its axis content."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    pixels_per_point = fig.dpi / 72
    left_edges = [panel.get_tightbbox(renderer).x0 for panel in panels]
    labels = []
    for panel, letter, left in zip(panels, letters, left_edges, strict=True):
        guide = min(left_edges) if align_left else left
        top = panel.get_window_extent(renderer).y1
        x, y = fig.transFigure.inverted().transform(
            (guide - 6 * pixels_per_point, top + top_offset * pixels_per_point)
        )
        text = fig.text(x, y, letter, ha="right", va="bottom", fontsize=fontsize, fontweight="bold")
        labels.append((text, left))
    fig.canvas.draw()
    for text, left in labels:
        extent = text.get_window_extent(renderer)
        assert 0 <= extent.x0 < extent.x1 < left, text.get_text()
