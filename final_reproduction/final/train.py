"""Train the six architectures and two ablations from fresh initialization."""

import json
import time
from hashlib import sha256
from pathlib import Path
from shutil import copy2

import torch
import psutil

from final.prepare_dataset import ROOT, DATASET
from final_code.deconvolution.models.train import POLICY, SEED, fit, read_sample, save, stamp, write_json
from final_code.deconvolution.models.train_base_initializations import PHASE1, train_projection
from final_code.deconvolution.models.train_clip_normalize_variants import MODELS, NORMALIZATION, train_variant
from final_code.deconvolution.models.tail_encoding import TAIL_CONFIG, build_tail_model
from final_code.deconvolution.models.train_e1d0_clip_normalize import test_metrics
from final_code.preparation.balanced_split import SCENARIOS


TRAINING = ROOT / "results/training"
MODEL = ROOT / "model"
NAMES = (*MODELS, "no_orthogonal_projection", "stage1")
FILENAMES = {**{name: f"L_{name}.pt" for name in MODELS[:4]}, "bulk": "bulk_input.pt",
             "single-cell": "single_cell_input.pt", "no_orthogonal_projection": "ablation/no_orthogonal_projection.pt",
             "stage1": "ablation/stage1.pt"}


def publish(name, checkpoint):
    path = MODEL / FILENAMES[name]
    path.parent.mkdir(parents=True, exist_ok=True)
    save(path, lambda temporary: copy2(checkpoint, temporary))


def parallel_is_running(name):
    metadata = TRAINING / f"parallel_{name}_process.json"
    if not metadata.is_file():
        return False
    pid = json.loads(metadata.read_text(encoding="utf-8-sig"))["process_id"]
    try:
        process = psutil.Process(pid)
        return process.is_running() and "final.train_architecture" in process.cmdline() and name in process.cmdline()
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return False


def claim_architecture(name):
    """Wait for the parallel run, or continue its saved checkpoint if it stopped."""
    folder = TRAINING / name
    staging = TRAINING / f"parallel_{name}"
    while staging.exists() and parallel_is_running(name):
        time.sleep(15)
    if staging.exists() and not folder.exists():
        staging.rename(folder)
    folder.mkdir(exist_ok=True)
    return folder


def ablation(name, model, split, records, folder, state):
    folder.mkdir(exist_ok=True)
    model.load_state_dict(state["model"], strict=True)
    model.set_stage(state["stage"])
    test = test_metrics(model, split["Test"])
    groups = {scene: [] for scene in SCENARIOS}
    for batch, row in zip(split["Test"], records["Test"], strict=True):
        groups[row["scenario"]].append(batch)
    scores = dict(**TAIL_CONFIG, variant=name, counts={key: len(rows) for key, rows in split.items()},
                  normalization=NORMALIZATION, best_epoch=state["epoch"], test=test,
                  validation=state.get("validation"),
                  test_scenarios={scene: dict(batches=len(rows), **test_metrics(model, rows)) for scene, rows in groups.items()})
    save(folder / "final_model.pt", lambda p: torch.save(state, p))
    write_json(folder / "summary.json", scores)
    write_json(folder / "status.json", dict(state="complete", updated=stamp(), best_epoch=state["epoch"]))
    return scores


def run():
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    torch.set_flush_denormal(True)
    torch.manual_seed(SEED)
    raw = (DATASET / "split_records.json").read_bytes()
    records = json.loads(raw)
    TRAINING.mkdir(parents=True, exist_ok=True)
    config = dict(**TAIL_CONFIG, records_sha256=sha256(raw).hexdigest(), models=list(NAMES), normalization=NORMALIZATION,
                  seed=SEED, phase1=PHASE1, phase2=POLICY)
    cfg = TRAINING / "config.json"
    if cfg.exists() and json.loads(cfg.read_text(encoding="utf-8")) != config:
        raise ValueError("Training configuration changed.")
    write_json(cfg, config)
    states = {name: "queued" for name in NAMES}
    status = TRAINING / "status.json"

    def update(state, name=None):
        for variant in NAMES:
            if (TRAINING / variant / "summary.json").is_file():
                states[variant] = "complete"
            elif parallel_is_running(variant):
                states[variant] = "running"
        write_json(status, dict(state=state, current_model=name, updated=stamp(), models=states))

    update("loading")
    split = {name: [read_sample(DATASET / name / f"T{i:03d}") for i in range(1, len(rows)+1)]
             for name, rows in records.items()}
    update("training_projection")
    project = TRAINING / "projection"
    project.mkdir(exist_ok=True)
    primary = build_tail_model("E1D0")
    primary.set_stage(1)
    primary = train_projection(project, primary, split)
    projection = primary.orthogonalizer.state_dict()
    initial = project / "phase2_initial.pt"
    initialized = torch.load(initial, map_location="cpu", weights_only=True)
    summaries = {}
    # The frozen-attention model is the freshly trained Stage 1 checkpoint.
    name = "stage1"
    folder = TRAINING / name
    states[name] = "running"
    update("training", name)
    frozen = build_tail_model(name)
    frozen.orthogonalizer.load_state_dict(projection, strict=True)
    state = dict(model=frozen.state_dict(), stage=1, variant=name, proportion_normalization=NORMALIZATION,
                 config=TAIL_CONFIG,
                 epoch=initialized["from_stage1_epoch"], validation=initialized["validation"])
    if (folder / "summary.json").is_file():
        summaries[name] = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    else:
        summaries[name] = ablation(name, frozen, split, records, folder, state)
    publish(name, folder / "final_model.pt")
    states[name] = "complete"
    for name in (*MODELS, "no_orthogonal_projection"):
        states[name] = "running"
        update("training", name)
        folder = claim_architecture(name)
        try:
            if (folder / "summary.json").exists():
                summaries[name] = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
            elif name in MODELS:
                summaries[name] = train_variant(name, folder, split, records, projection, initial, DATASET)
            else:
                torch.manual_seed(SEED)
                model = build_tail_model(name)
                result = fit(folder, "phase2", split, float("inf"), kind=name, model=model)
                best = torch.load(folder / "phase2/best.pt", map_location="cpu", weights_only=True)
                assert result["stop_reason"] == "validation_plateau" and best["epoch"] == result["best_epoch"]
                summaries[name] = ablation(name, model, split, records, folder,
                                           {**best, "stage": 2, "variant": name, "config": TAIL_CONFIG})
            publish(name, folder / "final_model.pt")
            states[name] = "complete"
            write_json(TRAINING / "summary.json", summaries)
            update("training", name)
        except Exception:
            states[name] = "failed"
            update("failed", name)
            raise
    update("complete")


if __name__ == "__main__":
    run()
