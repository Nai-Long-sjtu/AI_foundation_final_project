"""Run one local two-stage experiment with configurable self-attention depth."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from torch import nn

from model import ProjectionAttention, base
from train import DATA, ROOT, SEED, evaluate, fit, read_splits, timestamp, train_epoch_batched, write_json


DEFAULT_OUTPUT = ROOT / "local_runs"


def data_fingerprint(data):
    """Stable short hash of the split files, to avoid resuming a run on different data."""
    digest = hashlib.sha256()
    for split in ("Train", "Validation", "Test"):
        for sample in sorted((data / split).glob("T*")):
            if not sample.is_dir():
                continue
            for path in sorted(sample.glob("*.txt")):
                digest.update(str(path.relative_to(data)).encode("utf-8"))
                with path.open("rb") as handle:
                    for chunk in iter(lambda: handle.read(1 << 20), b""):
                        digest.update(chunk)
    return digest.hexdigest()[:16]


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


def run(config, output, splits, *, smoke=False, device="cpu", batched=False, batch_size=8,
        expression_weight=0.01):
    device = torch.device(device)
    torch.manual_seed(config["seed"])
    model = LocalModel(**config["model"]).to(device)
    minimum = 1 if smoke else None
    maximum = 1 if smoke else None
    if batched:
        def train_fn(model, optimizer, samples, epoch, status, device=None, expression_weight=None):
            return train_epoch_batched(
                model, optimizer, samples, epoch, status, device=device, batch_size=batch_size,
                expression_weight=expression_weight,
            )
    else:
        train_fn = None
    first = fit(model, splits, output, 1, minimum_epochs=minimum, max_epochs=maximum,
                device=device, train_fn=train_fn, expression_weight=expression_weight)
    start = torch.load(output / "stage1_best.pt", weights_only=True, map_location=device)
    model.load_state_dict(start["model"])
    second = fit(model, splits, output, 2, minimum_epochs=minimum, max_epochs=maximum,
                 device=device, train_fn=train_fn, expression_weight=expression_weight)
    test = evaluate(load_local_model(output / "stage2_best.pt", device=device), splits["Test"],
                    expression_weight=expression_weight)
    summary = {
        **config,
        "device": str(device),
        "stage1": {key: value for key, value in first.items() if key != "epochs"},
        "stage2": {key: value for key, value in second.items() if key != "epochs"},
        "test": test,
    }
    write_json(output / "summary.json", summary)
    write_json(output / "status.json", {
        "state": "complete", "updated": timestamp(), "model": config["model"],
        "device": str(device), "smoke": smoke, "limit": config.get("limit", 0),
        "expression_weight": expression_weight,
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
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto",
                        help="auto uses CUDA when available; cpu/cuda force a device.")
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--smoke", action="store_true",
                        help="Run one epoch on a small subset to verify the whole pipeline.")
    parser.add_argument("--limit", type=int, default=0,
                        help="Use at most this many samples per split (0 = all; smoke defaults to 4).")
    parser.add_argument("--batched", action="store_true",
                        help="Group samples by K and train in batches (compact space only).")
    parser.add_argument("--batch-size", type=int, default=8,
                        help="Samples per batched step when --batched is set.")
    parser.add_argument("--expression-weight", type=float, default=0.01,
                        help="Stage-two expression MSE weight (lambda); default 0.01.")
    args = parser.parse_args()
    if args.encoder_layers < 1 or args.bulk_layers < 0 or args.threads < 1 or args.limit < 0:
        parser.error("Use encoder-layers >= 1, bulk-layers >= 0, threads >= 1, and limit >= 0.")
    if args.batch_size < 1:
        parser.error("batch-size must be positive.")
    if args.expression_weight < 0:
        parser.error("expression-weight must be nonnegative.")
    if args.batched and args.space != "compact":
        parser.error("Batched training currently supports --space compact only.")

    limit = args.limit
    if args.smoke and limit == 0:
        limit = 4
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is not available in this Python environment.")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    suffix = ("_smoke" if args.smoke else "") + ("_gpu" if device.type == "cuda" else "")
    suffix += "_batched" if args.batched else ""
    if args.expression_weight != base.EXPRESSION_WEIGHT:
        suffix += f"_lam{args.expression_weight:g}"
    output = (args.output or DEFAULT_OUTPUT / (
        f"{args.space}_enc{args.encoder_layers}_bulk{args.bulk_layers}{suffix}")).resolve()
    data = args.data.resolve()
    fingerprint = data_fingerprint(data)
    model_config = {
        "space": args.space, "encoder_layers": args.encoder_layers, "bulk_layers": args.bulk_layers,
    }
    config = {
        "model": model_config, "data": str(data), "data_fingerprint": fingerprint,
        "seed": SEED, "threads": args.threads,
        "smoke": args.smoke, "limit": limit, "batched": args.batched, "batch_size": args.batch_size,
        "expression_weight": args.expression_weight,
    }
    config_path = output / "run_config.json"
    if output.exists() and not output.is_dir():
        parser.error("The output path must be a directory.")
    if config_path.is_file():
        saved = json.loads(config_path.read_text(encoding="utf-8"))
        saved.setdefault("expression_weight", base.EXPRESSION_WEIGHT)
        if saved != config:
            parser.error("Choose a separate output directory when changing the run configuration.")
    elif output.exists() and any(output.iterdir()):
        parser.error("Choose an empty output directory for a new run.")

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    print(f"device={device}  cuda_available={torch.cuda.is_available()}", flush=True)
    if device.type == "cuda":
        print(f"gpu={torch.cuda.get_device_name(0)}", flush=True)
    print(f"data={data}  fingerprint={fingerprint}", flush=True)
    output.mkdir(parents=True, exist_ok=True)
    write_json(config_path, config)
    write_json(output / "status.json", {
        "state": "loading_data", "updated": timestamp(), "model": model_config, "device": str(device),
        "batched": args.batched, "batch_size": args.batch_size, "data_fingerprint": fingerprint,
        "expression_weight": args.expression_weight,
    })
    splits = read_splits(data, limit=limit or None, device=device)
    run(config, output, splits, smoke=args.smoke, device=device,
        batched=args.batched, batch_size=args.batch_size, expression_weight=args.expression_weight)


if __name__ == "__main__":
    main()
