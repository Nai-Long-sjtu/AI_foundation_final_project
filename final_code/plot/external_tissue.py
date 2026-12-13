"""Draw the per-bulk clean anterior cingulate cortex comparison."""

from .common import label_panels, matplotlib, plt


def external_tissue_comparison(test, acc, output):
    groups = [
        (1, f"Anterior cingulate cortex\n({len(acc)} bulks)", acc, "#00766c"),
        (2, f"Test set\n({len(test)} bulks, {test.batch.nunique()} batches)", test, "#35689a"),
    ]
    metrics = [("proportion_mae_pp", "Proportion MAE (percentage points)"),
               ("relative_expression_mae_pct", "Relative expression MAE (%)")]
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.25))
    fig.subplots_adjust(left=.105, right=.97, top=.876, bottom=.153, wspace=.235)
    for ax, (key, ylabel) in zip(axes, metrics, strict=True):
        for position, _, subset, hue in groups:
            ax.boxplot(subset[key], positions=[position], orientation="vertical", widths=.44,
                       patch_artist=True, manage_ticks=False,
                       boxprops=dict(edgecolor=hue, facecolor=matplotlib.colors.to_rgba(hue, .15)),
                       medianprops=dict(color=hue, linewidth=1.6),
                       whiskerprops=dict(color=hue), capprops=dict(color=hue),
                       flierprops=dict(marker="o", markersize=3, markerfacecolor=hue,
                                       markeredgewidth=0, alpha=.4))
        ax.set_ylabel(ylabel)
        ax.set_xticks([pos for pos, *_ in groups], [label for _, label, *_ in groups])
        ax.set_xlim(.5, 2.5)
        ax.set_ylim(0, 1.06 * max(test[key].max(), acc[key].max()))
        ax.grid(axis="y", color="#e4eaf1")
        ax.set_axisbelow(True)
        ax.tick_params(axis="both", length=0, pad=5)
        ax.spines[["top", "right", "left"]].set_visible(False)
    label_panels(fig, axes, "AB", top_offset=5)
    fig.savefig(output / "7.external_tissue.png", dpi=210, facecolor="white")
    plt.close(fig)
