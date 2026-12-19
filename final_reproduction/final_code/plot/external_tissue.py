"""Draw the per-bulk clean anterior cingulate cortex comparison."""

from .common import label_panels, linear_error_scale, matplotlib, plt


def external_tissue_comparison(test, acc, output):
    groups = [
        (1, f"Anterior cingulate cortex\n({len(acc)} bulks)", acc, "#00766c"),
        (2, f"Test set\n({len(test)} bulks, {test.batch.nunique()} batches)", test, "#35689a"),
    ]
    metrics = [("proportion_mae_pp", "Proportion MAE (percentage points)", 2.5, .5),
               ("unweighted_relative_expression_mae_pct", "Unweighted relative expression MAE (%)", 25, 5)]
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.25))
    fig.subplots_adjust(left=.105, right=.97, top=.876, bottom=.153, wspace=.235)
    for ax, (key, ylabel, maximum, tick_step) in zip(axes, metrics, strict=True):
        for position, _, subset, hue in groups:
            ax.boxplot(subset[key], positions=[position], orientation="vertical", widths=.44,
                       patch_artist=True, manage_ticks=False, showfliers=False,
                       boxprops=dict(edgecolor=hue, facecolor=matplotlib.colors.to_rgba(hue, .15)),
                       medianprops=dict(color=hue, linewidth=1.6),
                       whiskerprops=dict(color=hue), capprops=dict(color=hue))
        ax.set_ylabel(ylabel)
        ax.set_xticks([pos for pos, *_ in groups], [label for _, label, *_ in groups])
        ax.set_xlim(.5, 2.5)
        linear_error_scale(ax, maximum, tick_step)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
    label_panels(fig, axes, "AB", top_offset=5)
    fig.savefig(output / "7.external_tissue.png", dpi=210, facecolor="white")
    plt.close(fig)
