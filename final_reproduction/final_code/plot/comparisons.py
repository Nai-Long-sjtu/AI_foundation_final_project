"""Draw the base, architecture, baseline and noise comparisons."""

from matplotlib.patches import Patch
import numpy as np

from .common import (
    ARCH_COLORS, ATTENTION_LABEL, COMPARISON_SCENES, GRID, METHOD_COLORS, METHOD_LABELS,
    METRICS, MISSING_PROPORTION_METHODS, ONE_UNKNOWN_TYPE, SCENES, boxes, colors, error_scale, label_panels, plt,
    save,
)

BASE_METHODS = ("NMF", "Alternating solver", "E1D0")
FULL_PROPORTION_METHODS = ("MuSiC", "BayesPrism", "DWLS", "PREDE", "SECRET", "EPIC", "Alternating solver", "E1D0")
FULL_EXPRESSION_METHODS = ("SECRET", "BayesPrism", "Alternating solver", "E1D0")
UNKNOWN_EXPRESSION_METHODS = ("Dual Simplex", "CDSeqR", "SECRET", "Alternating solver", "E1D0")


def diptych(metrics, scenes, output):
    names = BASE_METHODS
    display = {"Alternating solver": "Alternating Solver", "E1D0": ATTENTION_LABEL}
    palette = [METHOD_COLORS[name] for name in names]
    fig, panels = plt.subplots(1, 2, figsize=(13.7, 5.8))
    fig.subplots_adjust(left=0.08, right=0.965, top=0.925, bottom=0.15, wspace=0.20)
    handles = [Patch(facecolor=colors.to_rgba(color, 0.24), edgecolor=color,
                     label=display.get(name, name)) for name, color in zip(names, palette)]
    for metric, panel in enumerate(panels):
        panel.legend(handles=handles, ncol=3, frameon=False, loc="upper left",
                     bbox_to_anchor=(.012, .986), fontsize=9, handlelength=1.15,
                     handletextpad=.4, columnspacing=.9, borderaxespad=.15)
        data = [metrics[scene][name][metric] for scene in SCENES for name in names]
        positions = [group + offset for group in range(len(SCENES)) for offset in (-0.22, 0, 0.22)]
        boxes(panel, data, positions, palette * len(SCENES), horizontal=False, width=0.18)
        error_scale([panel], data, metric, horizontal=False)
        if metric == 1:
            panel.set_ylim(0, 5)
            ticks = panel.get_yticks()
            panel.set_yticks(ticks[(ticks >= 0) & (ticks < 5)])
        panel.set_xlim(-0.5, len(SCENES) - 0.5)
        panel.set_ylabel(METRICS[metric])
        panel.set_xticks(range(len(SCENES)), [label.replace(", ", "\n") + f"\n(n={scenes[scene]})"
                                             for scene, label in COMPARISON_SCENES.items()], fontsize=9)
    label_panels(fig, panels, "AB")
    save(fig, output / "2.compare_base.png")


def architecture_comparison(metrics, scenes, output):
    names = list(ARCH_COLORS)
    palette = list(ARCH_COLORS.values())
    handles = [Patch(facecolor=colors.to_rgba(color, 0.24), edgecolor=color, label=name)
               for name, color in ARCH_COLORS.items()]
    groups = np.arange(len(SCENES))
    offsets = (np.arange(len(names)) - (len(names) - 1) / 2) * 0.127
    positions = (groups[:, None] + offsets).ravel()
    tick_labels = [label.replace(", ", "\n") + f"\n(n={scenes[scene]})"
                   for scene, label in COMPARISON_SCENES.items()]
    fig, panels = plt.subplots(2, 1, figsize=(11.7, 8.7))
    fig.subplots_adjust(left=.111, right=.967, top=.924, bottom=.095, hspace=.36)
    for metric, panel in enumerate(panels):
        data = [metrics[scene][name][metric] for scene in SCENES for name in names]
        boxes(panel, data, positions, palette * len(SCENES), horizontal=False, width=.107)
        error_scale([panel], data, metric, horizontal=False)
        panel.tick_params(axis="y", which="minor", length=0)
        panel.set_xlim(-.5, len(SCENES) - .5)
        panel.set_ylabel(METRICS[metric])
        panel.set_xticks(groups, tick_labels, fontsize=9)
        panel.legend(handles=handles, ncol=len(handles), frameon=False, loc="lower left",
                     bbox_to_anchor=(.01, 1.013), fontsize=9, handlelength=1.15,
                     handletextpad=.4, columnspacing=1, borderaxespad=.15)
    label_panels(fig, panels, "AB", align_left=True)
    save(fig, output / "3.compare_architecture.png")


def method_boxes(panel, names, data, palette, max_methods):
    locations = np.arange(len(names))
    boxes(panel, data, locations, [palette[name] for name in names],
          horizontal=False, width=0.57 * len(names) / max_methods)
    labels = [METHOD_LABELS.get(name, name).replace(" ", "\n") for name in names]
    panel.set_xticks(locations, labels, fontsize=8.5)
    panel.set_xlim(-0.55, len(names) - 0.45)


def method_legend(fig, palette):
    categories = {"Full reference": "MuSiC", "Semi-reference": "PREDE", "Reference-free": "Dual Simplex",
                  **{label: name for name, label in METHOD_LABELS.items()}}
    if "Original" in palette:
        categories = {"Original": "Original", **categories}
    fig.legend(handles=[Patch(facecolor=colors.to_rgba(palette[key], 0.24),
                              edgecolor=palette[key], label=label)
                        for label, key in categories.items()],
               ncol=len(categories), frameon=False, loc="upper left", bbox_to_anchor=(0.043, 0.98))


def method_comparison(metrics, scenes, output):
    full_match = FULL_PROPORTION_METHODS
    proportion = {
        "regular": full_match,
        "masked": MISSING_PROPORTION_METHODS,
        "cross_donor": full_match,
        "cross_donor_unknown": MISSING_PROPORTION_METHODS,
    }
    fig, grid = plt.subplots(2, 2, figsize=(14.0, 7.3))
    fig.subplots_adjust(left=0.085, right=0.97, top=0.89, bottom=0.115, wspace=0.26, hspace=0.36)
    method_legend(fig, METHOD_COLORS)
    panels = grid.ravel()
    all_values = []
    for (scene, names), panel in zip(proportion.items(), panels, strict=True):
        data = [metrics[scene][name][0] for name in names]
        all_values.extend(data)
        method_boxes(panel, names, data, METHOD_COLORS, len(full_match))
        panel.set_title(f"{COMPARISON_SCENES[scene]} (n={scenes[scene]})", loc="left", fontsize=11, pad=9)
        panel.set_ylabel(METRICS[0], labelpad=7)
    error_scale(panels, all_values, 0, horizontal=False)
    label_panels(fig, panels, "ABCD", top_offset=9)
    save(fig, output / "4.compare_method_proportion.png")


def expression_comparison(metrics, scenes, original, errors, output):
    n_full = scenes["cross_donor"]
    n_unknown = scenes["cross_donor_unknown"]
    full_names = FULL_EXPRESSION_METHODS
    all_names = UNKNOWN_EXPRESSION_METHODS
    missing_names = [name for name in MISSING_PROPORTION_METHODS if name in errors and errors[name][1]]
    missing_data = [errors[name][1] for name in missing_names]
    assert all(len(values) == n_unknown for values in missing_data)
    comparisons = (
        (f"{COMPARISON_SCENES['cross_donor']} (n={n_full})", ("Original", *full_names),
         [original, *(metrics["cross_donor"][name][1] for name in full_names)]),
        (f"{COMPARISON_SCENES['cross_donor_unknown']} (n={n_unknown})", all_names,
         [metrics["cross_donor_unknown"][name][1] for name in all_names]),
        (f"Cross donor, {ONE_UNKNOWN_TYPE} (n={n_unknown})", missing_names, missing_data),
    )
    palette = {**METHOD_COLORS, "Original": "#a78906"}
    fig, panels = plt.subplots(1, 3, figsize=(19.5, 4.6))
    fig.subplots_adjust(left=0.062, right=0.978, top=0.81, bottom=0.17, wspace=0.29)
    method_legend(fig, palette)
    all_values = []
    for (title, names, data), panel in zip(comparisons, panels, strict=True):
        all_values.extend(data)
        method_boxes(panel, names, data, palette, len(missing_names))
        panel.set_title(title, loc="left", fontsize=11, pad=9)
        panel.set_ylabel(METRICS[1], labelpad=7)
    panels[2].set_ylabel(f"Expression MAE ({ONE_UNKNOWN_TYPE} only)", labelpad=7)
    error_scale(panels, all_values, 1, horizontal=False)
    for panel in panels:
        panel.tick_params(axis="y", which="minor", length=0)
    label_panels(fig, panels, "ABC", top_offset=9)
    save(fig, output / "5.compare_method_expression.png")


def noise_figure(noise, output):
    overall = noise.query("scene == 'overall'").sort_values("sigma_over_rms")
    assert overall.batches.nunique() == 1 and overall.sigma_over_rms.is_unique
    fig, panels = plt.subplots(1, 2, figsize=(13.2, 4.45))
    fig.subplots_adjust(left=0.095, right=0.96, top=0.933, bottom=0.152, wspace=0.24)
    x = overall.sigma_over_rms.to_numpy()
    noise_ticks = [0, 0.01, 0.05, 0.15, 0.45, 1, x[-1]]
    for i, (panel, key) in enumerate(zip(panels, ("proportion_mae_pp", "expression_mae"))):
        color = ("#35689a", "#00766c")[i]
        panel.fill_between(x, overall[f"{key}_q25"], overall[f"{key}_q75"], color=color, alpha=0.19)
        panel.plot(x, overall[key], color=color, linewidth=2.2, marker="o", markersize=3.6)
        panel.set_xscale("symlog", linthresh=0.01)
        panel.set_xticks(noise_ticks, [f"{value:g}" for value in noise_ticks])
        panel.set_xlabel("Gaussian noise SD / clean bulk RMS")
        panel.set_ylabel(METRICS[i])
        panel.set_ylim(bottom=0)
        panel.grid(axis="y", color=GRID)
        panel.tick_params(axis="both", length=0, pad=5)
    save(fig, output / "6.noise.png")
