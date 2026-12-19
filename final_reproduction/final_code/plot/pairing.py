"""Draw the selected RMSE heatmaps using their shared panel geometry."""

from math import isclose

import numpy as np

from .common import MUTED, label_panels, plot_rmse_matrix, plt, save


def pairing_comparison(records, output):
    panel_width, gap = 5.2, 2.06
    left, right = 1.69, .79
    fig_width = left + len(records) * panel_width + (len(records) - 1) * gap + right
    fig = plt.figure(figsize=(fig_width, 7.15))
    outer = fig.add_gridspec(1, 3, left=left / fig_width, right=1 - right / fig_width,
                             bottom=.12, top=.844, wspace=gap / panel_width)
    panels, colorbars = [], []
    height = None
    for slot, record in zip(outer, records, strict=True):
        inner = slot.subgridspec(1, 2, width_ratios=[1, .034], wspace=.07)
        ax = fig.add_subplot(inner[0])
        cax = fig.add_subplot(inner[1])
        data = (np.asarray(record["rmse"]), record["rows"], record["columns"], record["matches"])
        n_rows, n_cols = data[0].shape
        plot_rmse_matrix(ax, cax, *data, label_width=13, label_size=7.4)
        box = ax.get_position()
        colorbar = cax.get_position()
        if height is None:
            height = box.width * fig.get_figwidth() / fig.get_figheight() * n_rows / n_cols
        ax.set_position([box.x0, box.y1 - height, box.width, height])
        cax.set_position([colorbar.x0, box.y1 - height, colorbar.width, height])
        ax.xaxis.set_label_coords(.5, -.16)
        ax.annotate(record["title"], xy=(0, 1), xycoords="axes fraction", xytext=(0, 31),
                    textcoords="offset points", va="bottom", fontsize=15, weight="bold")
        subtitle = record["subtitle"].split("|", 1)[-1].strip()
        ax.annotate(subtitle, xy=(0, 1), xycoords="axes fraction",
                    xytext=(0, 14), textcoords="offset points", va="bottom", fontsize=8.6, color=MUTED)
        panels.append(ax)
        colorbars.append(cax)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    first = panels[0].get_window_extent(renderer)
    for ax in panels:
        grid = ax.get_window_extent(renderer)
        assert isclose(grid.width, first.width, rel_tol=1e-9)
        assert isclose(grid.height, first.height, rel_tol=1e-9)
        labels = [label.get_window_extent(renderer) for label in ax.get_xticklabels()]
        assert all(left.x1 + 2 < right.x0 for left, right in zip(labels, labels[1:]))
        assert ax.xaxis.label.get_window_extent(renderer).y0 > 0
    label_panels(fig, panels, "ABC", top_offset=31, fontsize=15)
    for previous_bar, letter in zip(colorbars[:-1], fig.texts[1:], strict=True):
        gap_px = letter.get_window_extent(renderer).x0 - previous_bar.get_tightbbox(renderer).x1
        assert gap_px > fig.dpi / 6, letter.get_text()
    save(fig, output / "1.pairing.png")
