"""Render the final figures from the saved numeric inputs."""

import argparse
import json
from pathlib import Path

import pandas as pd

from final_code.paths import FINAL_CODE, PROJECT
from .ablation import MODELS as ABLATION_MODELS, draw as ablation_figure
from .common import plt, setup
from .comparisons import architecture_comparison, diptych, expression_comparison, method_comparison, noise_figure
from .external_tissue import external_tissue_comparison
from .pairing import pairing_comparison


def render(inputs, output, *, ablation_models=ABLATION_MODELS):
    snapshot = json.loads((inputs / "comparisons.json").read_text(encoding="utf-8"))
    metrics, scenes = snapshot["metrics"], snapshot["scenes"]
    noise = pd.read_csv(inputs / "noise.csv")
    tissue = pd.read_csv(inputs / "external_tissue.csv")
    output.mkdir(parents=True, exist_ok=True)

    with plt.rc_context():
        setup()
        pairing_comparison(snapshot["pairing"], output)
        diptych(metrics, scenes, output)
        architecture_comparison(metrics, scenes, output)
        method_comparison(metrics, scenes, output)
        expression_comparison(metrics, scenes, snapshot["original_expression_mae"],
                              snapshot["unknown_expression_errors"], output)
        noise_figure(noise, output)
        if (inputs / "ablation.json").is_file():
            ablation_figure(json.loads((inputs / "ablation.json").read_text(encoding="utf-8")), output,
                            models=ablation_models)
    with plt.rc_context():
        external_tissue_comparison(tissue[tissue.cohort.eq("Test")], tissue[tissue.cohort.eq("ACC")], output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=FINAL_CODE / "plot" / "inputs")
    parser.add_argument("--output", type=Path, default=PROJECT / "final_figure")
    args = parser.parse_args()
    render(args.inputs, args.output)
