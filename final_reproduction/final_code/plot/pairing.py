"""Draw the selected RMSE heatmaps using their shared panel geometry."""

from math import isclose

import numpy as np

from .common import label_panels, plot_rmse_matrix, plt, save


def pairing_comparison(records, output):
    line_breaks = {
        "CD8_positive_alpha_beta_T_cell": "CD8 positive\nalpha beta T cell",
        "retinal_blood_vessel_endothelial_cell": "retinal blood vessel\nendothelial cell",
    }
    panel_width, gap = 5.55, 2.30
    left, right = 1.93, .79
    fig_width = left + len(records) * panel_width + (len(records) - 1) * gap + right
    fig = plt.figure(figsize=(fig_width, 8.0))
    outer = fig.add_gridspec(1, 3, left=left / fig_width, right=1 - right / fig_width,
                             bottom=.12, top=.911, wspace=gap / panel_width)
    panels, colorbars = [], []
    height = None
    for slot, record in zip(outer, records, strict=True):
        inner = slot.subgridspec(1, 2, width_ratios=[1, .034], wspace=.07)
        ax = fig.add_subplot(inner[0])
        cax = fig.add_subplot(inner[1])
        labels = [line_breaks.get(name, name) for name in record["columns"]]
        data = (np.asarray(record["rmse"]), record["rows"], labels, record["matches"])
        n_rows, n_cols = data[0].shape
        plot_rmse_matrix(ax, cax, *data, label_width=None, label_size=12, row_label_size=12)
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
        ax.xaxis.label.set_size(12)
        ax.yaxis.label.set_size(12)
        ax.yaxis.labelpad = 14
        box = ax.get_position()
        colorbar = cax.get_position()
        if height is None:
            height = box.width * fig.get_figwidth() / fig.get_figheight() * n_rows / n_cols
        ax.set_position([box.x0, box.y1 - height, box.width, height])
        cax.set_position([colorbar.x0, box.y1 - height, colorbar.width, height])
        ax.annotate(record["title"], xy=(0, 1), xycoords="axes fraction", xytext=(0, 14),
                    textcoords="offset points", va="bottom", fontsize=15, weight="bold")
        panels.append(ax)
        colorbars.append(cax)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    lowest_tick = min(label.get_window_extent(renderer).y0 for ax in panels for label in ax.get_xticklabels())
    for ax in panels:
        ax.xaxis.set_label_coords(.5, (lowest_tick - .13 * fig.dpi - ax.bbox.y0) / ax.bbox.height)
    fig.canvas.draw()
    first = panels[0].get_window_extent(renderer)
    for ax in panels:
        grid = ax.get_window_extent(renderer)
        assert isclose(grid.width, first.width, rel_tol=1e-9)
        assert isclose(grid.height, first.height, rel_tol=1e-9)
        labels = [label.get_window_extent(renderer) for label in ax.get_xticklabels()]
        assert all(label.x0 >= 0 and label.x1 <= fig.bbox.width for label in labels)
        xlabel = ax.xaxis.label.get_window_extent(renderer)
        assert 0 < xlabel.y0 < xlabel.y1 < min(label.y0 for label in labels)
    label_panels(fig, panels, "ABC", top_offset=14, fontsize=15)
    for previous_bar, letter in zip(colorbars[:-1], fig.texts[1:], strict=True):
        gap_px = letter.get_window_extent(renderer).x0 - previous_bar.get_tightbbox(renderer).x1
        assert gap_px > fig.dpi / 6, letter.get_text()
    save(fig, output / "1.pairing.png")
