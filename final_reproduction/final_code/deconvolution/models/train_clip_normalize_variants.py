"""Train all six plotted attention variants on the donor-balanced split."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import traceback

import torch

from final_code.deconvolution.predict import load_model
from final_code.deconvolution.score_architectures import ARCHITECTURES
from final_code.paths import EXPERIMENTS
from final_code.preparation.balanced_split import OUTPUT as BALANCED_DATA, SCENARIOS
from final_code.preparation.split_dataset import SPLITS
from .cell_data import CELLS_PER_TYPE, with_cells
from .encoder_bulk.model import ARCHITECTURE as BULK_ARCHITECTURE, EncoderBulkModel
from .model_variants import CellEncoder, CellModel, base
from .train import POLICY, SEED, fit, read_sample, save, stamp, write_json
from .train_base_initializations import PHASE1, train_projection
from .train_e1d0_clip_normalize import NORMALIZATION, test_metrics


OUTPUT = EXPERIMENTS / "balanced_attention_clip_normalize"
MODELS = ("E1D0", "E1D1", "E2D0", "E2D1", "bulk", "single-cell")
BULK_COUNT = 10


def initialize(name, projection):
    torch.manual_seed(SEED)
    if name == "single-cell":
        model = CellModel(**base.BASE_CONFIG, proportion_normalization=NORMALIZATION)
        model.encoder[0] = CellEncoder(model.encoder[0], type_bits=2)
    elif name == "bulk":
        model = EncoderBulkModel(BULK_COUNT, proportion_normalization=NORMALIZATION)
    else:
        layers, bulk_attention = ARCHITECTURES[name]
        model = base.DeconvolutionTransformer(encoder_layers=layers, bulk_attention=bulk_attention,
                                              proportion_normalization=NORMALIZATION)
    model.orthogonalizer.load_state_dict(projection, strict=True)
    model.set_stage(2)
    return model


def train_variant(name, folder, split, records, projection, projection_path, dataset):
    folder.mkdir(exist_ok=True)
    status = folder / "status.json"
    write_json(status, dict(state="loading_model", updated=stamp()))
    if name == "single-cell":
        write_json(status, dict(state="preparing_cells", updated=stamp()))
        split = with_cells(split, folder / "cells_cache", float("inf"), dataset=dataset)
        if split is None:
            raise RuntimeError("Could not prepare the full single-cell token cache.")
    model = initialize(name, projection)
    kind = {"single-cell": "cells", "bulk": "encoder_bulk"}.get(name, name)
    result = fit(folder, "phase2", split, float("inf"), kind=kind, model=model)
    best = torch.load(folder / "phase2" / "best.pt", map_location="cpu", weights_only=True)
    if result["stop_reason"] != "validation_plateau" or result["best_epoch"] != best["epoch"]:
        raise RuntimeError("Selected checkpoint does not match the finished run.")
    final = {**best, "stage": 2, "bulk_attention": model.bulk_attention is not None}
    if name == "bulk":
        final.update(architecture=BULK_ARCHITECTURE, encoder_bulk_count=BULK_COUNT,
                     state_dict=final.pop("model"))
    checkpoint = folder / "final_model.pt"
    save(checkpoint, lambda target: torch.save(final, target))
    trained = load_model(name, checkpoint)
    if trained.proportion_normalization != NORMALIZATION:
        raise RuntimeError("The exported checkpoint did not restore clipped normalization.")
    test = test_metrics(trained, split["Test"])
    test_groups = {scene: [] for scene in SCENARIOS}
    for batch, row in zip(split["Test"], records["Test"], strict=True):
        test_groups[row["scenario"]].append(batch)
    test_scenarios = {scene: dict(batches=len(batches), **test_metrics(trained, batches))
                      for scene, batches in test_groups.items()}
    summary = dict(model=name, proportion_normalization=NORMALIZATION, seed=SEED,
                   dataset=str(dataset), projection_checkpoint=str(projection_path),
                   counts={k: len(v) for k, v in split.items()},
                   encoder_layers=len(model.encoder), bulk_attention=model.bulk_attention is not None,
                   encoder_bulk_count=BULK_COUNT if name == "bulk" else None,
                   cells_per_visible_type=CELLS_PER_TYPE if name == "single-cell" else None,
                   best_epoch=best["epoch"], last_epoch=result["last_epoch"], validation=best["validation"],
                   test=test, test_scenarios=test_scenarios, phase2_policy=POLICY)
    write_json(folder / "summary.json", summary)
    write_json(status, dict(state="complete", updated=stamp(), best_epoch=best["epoch"]))
    return summary


def run(models, output, dataset, threads):
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    torch.set_flush_denormal(True)
    records_file = (dataset / "split_records.json").read_bytes()
    records = json.loads(records_file)
    counts = {name: len(records[name]) for name in SPLITS}
    output.mkdir(parents=True, exist_ok=True)
    config = dict(dataset=str(dataset), records_sha256=sha256(records_file).hexdigest(), counts=counts,
                  proportion_normalization=NORMALIZATION, seed=SEED, phase1_policy=PHASE1, phase2_policy=POLICY)
    config_path = output / "config.json"
    if config_path.exists() and json.loads(config_path.read_text(encoding="utf-8")) != config:
        raise ValueError("Cannot resume training with a different dataset or configuration.")
    write_json(config_path, config)
    status_file = output / "status.json"
    states = {name: "queued" for name in models}
    write_json(status_file, dict(state="loading_splits", updated=stamp(), models=states))
    paths = {name: sorted((dataset / name).glob("T*")) for name in SPLITS}
    for name, directories in paths.items():
        if [p.name for p in directories] != [f"T{i:03d}" for i in range(1, counts[name] + 1)]:
            raise ValueError(f"Split directories do not match the assignments for {name}.")
    split = {name: [read_sample(path) for path in directories] for name, directories in paths.items()}
    projection_folder = output / "projection"
    projection_folder.mkdir(exist_ok=True)
    write_json(status_file, dict(state="training_projection", updated=stamp(), models=states))
    torch.manual_seed(SEED)
    primary = base.DeconvolutionTransformer(encoder_layers=1, bulk_attention=False,
                                           proportion_normalization=NORMALIZATION)
    primary = train_projection(projection_folder, primary, split)
    projection = primary.orthogonalizer.state_dict()
    projection_path = projection_folder / "phase2_initial.pt"
    summaries = {}
    for name in models:
        folder = output / name
        summary = folder / "summary.json"
        states[name] = "running"
        write_json(status_file, dict(state="training", updated=stamp(), current_model=name, models=states))
        try:
            if summary.exists():
                summaries[name] = json.loads(summary.read_text(encoding="utf-8"))
            else:
                summaries[name] = train_variant(name, folder, split, records, projection, projection_path,
                                                dataset)
            states[name] = "complete"
        except Exception as error:
            states[name] = "failed"
            write_json(folder / "status.json", dict(state="failed", updated=stamp(), error=str(error)))
            traceback.print_exc()
    write_json(output / "summary.json", summaries)
    write_json(status_file, dict(state="complete" if len(summaries) == len(models) else "failed",
                                 updated=stamp(), models=states))
    if len(summaries) != len(models):
        raise RuntimeError("Some variants failed. Check their status and the training log.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, action="append")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--dataset", type=Path, default=BALANCED_DATA)
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive.")
    run(tuple(dict.fromkeys(args.model or MODELS)), args.output.resolve(), args.dataset.resolve(), args.threads)
