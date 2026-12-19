"""Train a queued architecture independently using the new shared initialization."""

import argparse
import json

import torch

from final.prepare_dataset import DATASET
from final.train import TRAINING, publish
from final_code.deconvolution.models.model_variants import base
from final_code.deconvolution.models.train import SEED, read_sample
from final_code.deconvolution.models.train_clip_normalize_variants import MODELS, NORMALIZATION, train_variant


def run(name):
    destination = TRAINING / name
    staging = TRAINING / f"parallel_{name}"
    if destination.exists():
        raise RuntimeError(f"The main training process already owns {name}.")
    staging.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.set_flush_denormal(True)
    torch.manual_seed(SEED)
    records = json.loads((DATASET / "split_records.json").read_text(encoding="utf-8"))
    split = {key: [read_sample(DATASET / key / f"T{i:03d}") for i in range(1, len(rows)+1)]
             for key, rows in records.items()}
    initial = TRAINING / "projection/phase2_initial.pt"
    state = torch.load(initial, map_location="cpu", weights_only=True)
    primary = base.DeconvolutionTransformer(encoder_layers=1, bulk_attention=False, proportion_normalization=NORMALIZATION)
    primary.load_state_dict(state["state_dict"], strict=True)
    train_variant(name, staging, split, records, primary.orthogonalizer.state_dict(), initial, DATASET)
    if not destination.exists():
        staging.rename(destination)
        publish(name, destination / "final_model.pt")
    else:
        print("The main trainer already owns the destination; the independent run is retained.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    run(parser.parse_args().model)
