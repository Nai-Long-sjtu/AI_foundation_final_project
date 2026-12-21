"""Evaluate and plot the E1D0 ablations on the held-out test batches."""

import argparse
import json
from pathlib import Path

import numpy as np
from matplotlib.patches import Patch

from final_code.paths import FINAL_CODE, MODEL_DIR, PROJECT
from final_code.preparation.balanced_split import OUTPUT as DATA
from .common import (ARCH_COLORS, ATTENTION_LABEL, COMPARISON_SCENES, METRICS,
                     SCENES, boxes, colors, format_error_axis, plt, save, setup)


INPUT = FINAL_CODE / "plot/inputs/ablation.json"
MODELS = {
    "E1D0": (f"Full {ATTENTION_LABEL}", ARCH_COLORS["E1D0"]),
    "no_orthogonal_projection": ("No orthogonal projection", "#93609d"),
    "stage1": ("Frozen attention", "#3b7e45"),
}


def evaluate(dataset, model_dir=MODEL_DIR):
    import torch
    from final_code.deconvolution.models.train import predict, read_sample
    from final_code.deconvolution.predict import load_model

    torch.set_num_threads(1)
    records = json.loads((dataset / "split_records.json").read_text(encoding="utf-8"))["Test"]
    samples = [read_sample(dataset / "Test" / f"T{i:03d}") for i in range(1, len(records) + 1)]
    scenes = {scene: sum(row["scenario"] == scene for row in records) for scene in SCENES}
    metrics = {scene: {} for scene in SCENES}

    with torch.inference_mode():
        for name in MODELS:
            checkpoint = model_dir / ("L_E1D0.pt" if name == "E1D0" else f"ablation/{name}.pt")
            model = load_model(name, checkpoint)
            assert model.proportion_normalization == "clip_normalize"
            for row, sample in zip(records, samples, strict=True):
                result = predict(model, sample)
                proportion = (100 * (result.proportions - sample.ratio).abs().numpy()).mean(axis=1)
                expression = (result.refined_profiles - sample.expression).abs().mean(dim=1).numpy()
                target = metrics[row["scenario"]].setdefault(name, [[], []])
                target[0].extend(proportion.tolist())
                target[1].extend(expression.tolist())
            print(name, "complete", flush=True)
    return dict(scenes=scenes, metrics=metrics)


def draw(snapshot, output, *, models=MODELS):
    metrics, scenes = snapshot["metrics"], snapshot["scenes"]
    groups = np.arange(len(SCENES))
    spacing = min(.22, .86 / len(models))
    offsets = (np.arange(len(models)) - (len(models) - 1) / 2) * spacing
    positions = (groups[:, None] + offsets).ravel()
    palette = [color for _, color in models.values()]
    handles = [Patch(facecolor=colors.to_rgba(color, .24), edgecolor=color, label=label)
               for label, color in models.values()]
    tick_labels = [label.replace(", ", "\n") + f"\n(n={scenes[scene]})"
                   for scene, label in COMPARISON_SCENES.items()]

    fig, panel = plt.subplots(figsize=(13.4, 4.6))
    fig.subplots_adjust(left=.102, right=.969, top=.83, bottom=.19)
    fig.legend(handles=handles, ncol=len(handles), loc="upper center", bbox_to_anchor=(.53, .982),
               frameon=False, fontsize=9, handlelength=1.15, handletextpad=.4, columnspacing=1.1)
    data = [metrics[scene][name][0] for scene in SCENES for name in models]
    boxes(panel, data, positions, palette * len(SCENES), horizontal=False, width=min(.18, spacing * .85))
    panel.set_yscale("symlog", linthresh=1, linscale=.85)
    format_error_axis(panel, [0, .5, 1, 2, 5, 10, 20, 40], headroom=True)
    panel.set_xlim(-.5, len(SCENES) - .5)
    panel.set_ylabel(METRICS[0])
    panel.set_xticks(groups, tick_labels, fontsize=9)
    output.mkdir(parents=True, exist_ok=True)
    save(fig, output / "8.ablation.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATA)
    parser.add_argument("--input", type=Path, default=INPUT)
    parser.add_argument("--output", type=Path, default=PROJECT / "final_figure")
    parser.add_argument("--evaluate", action="store_true", help="Recompute errors from the model weights.")
    args = parser.parse_args()
    if args.evaluate or not args.input.is_file():
        snapshot = evaluate(args.dataset)
        args.input.parent.mkdir(parents=True, exist_ok=True)
        args.input.write_text(json.dumps(snapshot, allow_nan=False), encoding="utf-8")
    else:
        snapshot = json.loads(args.input.read_text(encoding="utf-8"))
    setup()
    draw(snapshot, args.output)
