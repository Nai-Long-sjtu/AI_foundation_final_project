"""Run one local two-stage experiment with configurable self-attention depth."""

import argparse
import json
from pathlib import Path

import torch
from torch import nn

from model import ProjectionAttention, base
from train import DATA, ROOT, SEED, evaluate, fit, read_splits, timestamp, write_json


DEFAULT_OUTPUT = ROOT / "local_runs"


class BulkAttentionStack(nn.ModuleList):
    def forward(self, tokens, _sources):
        for layer in self:
            tokens = layer(tokens, tokens)
        return tokens


class LocalModel(ProjectionAttention):
    def __init__(self, *, space, encoder_layers, bulk_layers):
        if encoder_layers < 1 or bulk_layers < 0:
            raise ValueError("Encoder depth must be positive and bulk depth must be nonnegative.")
        super().__init__(space)
        self.encoder.extend(base.ResidualAttention(base.GENES) for _ in range(encoder_layers - 1))
        if bulk_layers != 1:
            layers = [self.bulk_attention] if bulk_layers else []
            layers.extend(base.ResidualAttention(base.GENES) for _ in range(bulk_layers - 1))
            self.bulk_attention = BulkAttentionStack(layers)
        self.set_stage(1)


def load_local_model(checkpoint_path, *, device="cpu"):
    path = Path(checkpoint_path)
    config = json.loads((path.parent / "run_config.json").read_text(encoding="utf-8"))
    checkpoint = torch.load(path, weights_only=True, map_location=device)
    model = LocalModel(**config["model"]).to(device)
    model.load_state_dict(checkpoint["model"])
    model.set_stage(checkpoint["stage"])
    return model.eval()


def run(config, output, splits, *, smoke=False):
    torch.manual_seed(config["seed"])
    model = LocalModel(**config["model"])
    minimum = 1 if smoke else None
    maximum = 1 if smoke else None
    first = fit(model, splits, output, 1, minimum_epochs=minimum, max_epochs=maximum)
    start = torch.load(output / "stage1_best.pt", weights_only=True, map_location="cpu")
    model.load_state_dict(start["model"])
    second = fit(model, splits, output, 2, minimum_epochs=minimum, max_epochs=maximum)
    test = evaluate(load_local_model(output / "stage2_best.pt"), splits["Test"])
    summary = {
        **config,
        "stage1": {key: value for key, value in first.items() if key != "epochs"},
        "stage2": {key: value for key, value in second.items() if key != "epochs"},
        "test": test,
    }
    write_json(output / "summary.json", summary)
    write_json(output / "status.json", {
        "state": "complete", "updated": timestamp(), "model": config["model"],
        "smoke": smoke, "limit": config.get("limit", 0),
    })
    print(json.dumps(test, indent=2), flush=True)
    if smoke:
        print("SMOKE OK", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoder-layers", type=int, default=1, help="Encoder self-attention depth (at least one).")
    parser.add_argument("--bulk-layers", type=int, default=1, help="Decoder bulk self-attention depth (zero disables it).")
    parser.add_argument("--space", choices=("compact", "wide"), default="compact")
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--smoke", action="store_true",
                        help="Run one epoch on a small subset to verify the whole pipeline.")
    parser.add_argument("--limit", type=int, default=0,
                        help="Use at most this many samples per split (0 = all; smoke defaults to 4).")
    args = parser.parse_args()
    if args.encoder_layers < 1 or args.bulk_layers < 0 or args.threads < 1 or args.limit < 0:
        parser.error("Use encoder-layers >= 1, bulk-layers >= 0, threads >= 1, and limit >= 0.")

    limit = args.limit
    if args.smoke and limit == 0:
        limit = 4
    suffix = "_smoke" if args.smoke else ""
    output = (args.output or DEFAULT_OUTPUT / (
        f"{args.space}_enc{args.encoder_layers}_bulk{args.bulk_layers}{suffix}")).resolve()
    data = args.data.resolve()
    model_config = {
        "space": args.space, "encoder_layers": args.encoder_layers, "bulk_layers": args.bulk_layers,
    }
    config = {
        "model": model_config, "data": str(data), "seed": SEED, "threads": args.threads,
        "smoke": args.smoke, "limit": limit,
    }
    config_path = output / "run_config.json"
    if output.exists() and not output.is_dir():
        parser.error("The output path must be a directory.")
    if config_path.is_file():
        saved = json.loads(config_path.read_text(encoding="utf-8"))
        if saved != config:
            parser.error("Choose a separate output directory when changing the run configuration.")
    elif output.exists() and any(output.iterdir()):
        parser.error("Choose an empty output directory for a new run.")

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    output.mkdir(parents=True, exist_ok=True)
    write_json(config_path, config)
    write_json(output / "status.json", {"state": "loading_data", "updated": timestamp(), "model": model_config})
    splits = read_splits(data, limit=limit or None)
    run(config, output, splits, smoke=args.smoke)


if __name__ == "__main__":
    main()
