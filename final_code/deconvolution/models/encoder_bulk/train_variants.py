"""Train one of the encoder bulk variants through the existing phase-two loop."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import torch

from final_code.deconvolution.models.encoder_bulk.model import ARCHITECTURE, BULK_COUNTS, SELECTION_SEED, base, initialize
from final_code.preparation.split_dataset import SPLITS
from final_code.deconvolution.models.train import DATA, POLICY, SEED, fit, read_sample, save, stamp, validate_split_counts, write_json


OUTPUT = Path(__file__).resolve().parent


def run(bulk_count, threads):
    torch.set_flush_denormal(True)
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(SEED)
    folder = OUTPUT / f"bulk{bulk_count}"
    folder.mkdir(exist_ok=True)
    status = folder / "status.json"
    checkpoint_path = base.INITIAL_CHECKPOINT
    paths = {name: sorted((DATA / name).glob("T*")) for name in SPLITS}
    counts = {name: len(samples) for name, samples in paths.items()}
    validate_split_counts(counts)
    config = dict(architecture=ARCHITECTURE, encoder_bulk_count=bulk_count, decoder_bulk_count=base.BULKS,
                  encoding={"nmf": [1, 0], "reference": [0, 1], "bulk": [0, 0], "component_bits": 14},
                  train_sampling="uniform_without_replacement_per_batch_and_epoch",
                  evaluation_sampling="fixed_nested_seeded_subset", evaluation_seed=SELECTION_SEED,
                  dataset=str(DATA), counts=counts, seed=SEED, expression_weight=base.EXPRESSION_WEIGHT,
                  encoder_layers=1, encoder_heads=1, bulk_attention_layers=0, bulk_attention_heads=0,
                  phase2_initialization=str(checkpoint_path),
                  phase2_initialization_sha256=sha256(checkpoint_path.read_bytes()).hexdigest(),
                  policy=POLICY)
    config_file = folder / "config.json"
    if config_file.exists() and json.loads(config_file.read_text(encoding="utf-8")) != config:
        raise RuntimeError("The experiment configuration changed since the previous run.")
    write_json(config_file, config)
    write_json(status, dict(state="loading_splits", updated=stamp(), encoder_bulk_count=bulk_count))
    split = {name: [read_sample(path) for path in samples] for name, samples in paths.items()}
    model = initialize(bulk_count, checkpoint_path)
    result = fit(folder, "phase2", split, float("inf"), kind="encoder_bulk", model=model)
    best = torch.load(folder / "phase2" / "best.pt", map_location="cpu", weights_only=True)
    if result["stop_reason"] != "validation_plateau" or result["best_epoch"] != best["epoch"]:
        raise RuntimeError("The selected checkpoint does not match the completed training run.")
    final = dict(architecture=ARCHITECTURE, encoder_bulk_count=bulk_count, stage=2,
                 state_dict=best["model"], expression_weight=base.EXPRESSION_WEIGHT,
                 epoch=best["epoch"], validation=best["validation"], test=result["test"])
    save(folder / "final_model.pt", lambda path: torch.save(final, path))
    write_json(folder / "summary.json", {**config, **{k: v for k, v in result.items() if k != "epochs"}})
    write_json(status, dict(state="complete", updated=stamp(), encoder_bulk_count=bulk_count,
                            last_epoch=result["last_epoch"], best_epoch=result["best_epoch"],
                            best=result["best"], test=result["test"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("encoder_bulk_count", type=int, choices=BULK_COUNTS)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive.")
    run(args.encoder_bulk_count, args.threads)
