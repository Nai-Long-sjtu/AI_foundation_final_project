"""Train the independent no-orthogonal-projection ablation in parallel."""

import json

import torch

from final.prepare_dataset import DATASET
from final.train import TRAINING, ablation, publish
from final_code.deconvolution.models.train import SEED, fit, read_sample
from final_code.deconvolution.models.tail_encoding import TAIL_CONFIG, build_tail_model


def run():
    name = "no_orthogonal_projection"
    destination = TRAINING / name
    staging = TRAINING / "parallel_no_orthogonal_projection"
    if destination.exists():
        raise RuntimeError("The main training process already owns this model.")
    staging.mkdir(exist_ok=True)
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    torch.set_flush_denormal(True)
    torch.manual_seed(SEED)
    records = json.loads((DATASET / "split_records.json").read_text(encoding="utf-8"))
    split = {key: [read_sample(DATASET / key / f"T{i:03d}") for i in range(1, len(rows)+1)]
             for key, rows in records.items()}
    model = build_tail_model(name)
    result = fit(staging, "phase2", split, float("inf"), kind=name, model=model)
    best = torch.load(staging / "phase2/best.pt", map_location="cpu", weights_only=True)
    assert result["stop_reason"] == "validation_plateau" and best["epoch"] == result["best_epoch"]
    ablation(name, model, split, records, staging, {**best, "stage": 2, "variant": name, "config": TAIL_CONFIG})
    # Publish the complete run in one rename so the sequential trainer can reuse it.
    if not destination.exists():
        staging.rename(destination)
        publish(name, destination / "final_model.pt")
    else:
        print("The main trainer already owns the destination; the independent run is retained.", flush=True)


if __name__ == "__main__":
    run()
