"""Train four E1D0 ablations on the balanced donor split with clipped normalization."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import traceback

import torch
from torch import nn

from final_code.paths import EXPERIMENTS
from final_code.preparation.balanced_split import OUTPUT as DATA, SCENARIOS
from final_code.preparation.split_dataset import SPLITS
from .model_variants import base
from .train import POLICY, SEED, fit, read_sample, save, stamp, write_json
from .train_base_initializations import PHASE1, train_projection
from .train_e1d0_clip_normalize import NORMALIZATION, test_metrics


OUTPUT = EXPERIMENTS / "balanced_ablation"
VARIANTS = ("encoder_identity", "no_orthogonal_projection", "cross_identity", "no_information_encoding")


class RawSpectrumCoordinates(nn.Module):
    """Use direct, scale-normalized spectral dot products without orthogonalization."""

    def forward(self, profiles, bulk):
        dual = profiles.T / profiles.square().sum(dim=1).clamp_min(1e-6)
        return profiles @ dual, bulk @ dual


class AblatedE1D0(base.DeconvolutionTransformer):
    def __init__(self, variant):
        super().__init__(encoder_layers=1, bulk_attention=False, proportion_normalization=NORMALIZATION)
        if variant not in VARIANTS:
            raise ValueError(variant)
        self.variant = variant
        if variant == "no_orthogonal_projection":
            self.orthogonalizer = RawSpectrumCoordinates()

    def set_stage(self, stage):
        super().set_stage(stage)
        variant = getattr(self, "variant", None)
        if variant == "encoder_identity":
            self.encoder.requires_grad_(False)
        if variant == "cross_identity":
            self.cross_query.requires_grad_(False)
            self.cross_key.requires_grad_(False)

    def encode(self, profiles, references, pairs):
        if self.variant == "encoder_identity":
            return profiles
        if self.variant != "no_information_encoding" or self.stage == 1:
            return super().encode(profiles, references, pairs)
        _, columns = pairs.nonzero(as_tuple=True)
        sources = torch.cat((profiles, references.index_select(0, columns)), dim=0)
        return self.encoder[0](profiles, sources).clamp_min(0)


def run(output, dataset, threads):
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    torch.set_flush_denormal(True)
    torch.manual_seed(SEED)
    raw_records = (dataset / "split_records.json").read_bytes()
    records = json.loads(raw_records)
    counts = {name: len(records[name]) for name in SPLITS}
    output.mkdir(parents=True, exist_ok=True)
    config = dict(dataset=str(dataset), records_sha256=sha256(raw_records).hexdigest(), counts=counts,
                  proportion_normalization=NORMALIZATION, seed=SEED, phase1_policy=PHASE1, phase2_policy=POLICY)
    if (output / "config.json").exists() and json.loads((output / "config.json").read_text(encoding="utf-8")) != config:
        raise ValueError("Existing training state belongs to a different configuration.")
    write_json(output / "config.json", config)
    statuses = {name: "queued" for name in VARIANTS}
    status = output / "status.json"
    write_json(status, dict(state="loading", updated=stamp(), models=statuses))
    split = {name: [read_sample(p) for p in sorted((dataset / name).glob("T*"))] for name in SPLITS}
    assert {name: len(rows) for name, rows in split.items()} == counts
    init = output / "projection"
    init.mkdir(exist_ok=True)
    write_json(status, dict(state="training_projection", updated=stamp(), models=statuses))
    full = base.DeconvolutionTransformer(encoder_layers=1, bulk_attention=False,
                                        proportion_normalization=NORMALIZATION)
    projection = train_projection(init, full, split).orthogonalizer.state_dict()
    results = {}
    for name in VARIANTS:
        folder = output / name
        folder.mkdir(exist_ok=True)
        statuses[name] = "running"
        write_json(status, dict(state="training", updated=stamp(), current_model=name, models=statuses))
        try:
            summary = folder / "summary.json"
            if summary.exists():
                results[name] = json.loads(summary.read_text(encoding="utf-8"))
            else:
                torch.manual_seed(SEED)
                model = AblatedE1D0(name)
                if name != "no_orthogonal_projection":
                    model.orthogonalizer.load_state_dict(projection, strict=True)
                model.set_stage(2)
                result = fit(folder, "phase2", split, float("inf"), kind=name, model=model)
                best = torch.load(folder / "phase2/best.pt", map_location="cpu", weights_only=True)
                if result["stop_reason"] != "validation_plateau" or best["epoch"] != result["best_epoch"]:
                    raise RuntimeError("The selected checkpoint does not match the completed run.")
                model.load_state_dict(best["model"], strict=True)
                test = test_metrics(model, split["Test"])
                groups = {scene: [] for scene in SCENARIOS}
                for batch, record in zip(split["Test"], records["Test"], strict=True):
                    groups[record["scenario"]].append(batch)
                metrics = {scene: dict(batches=len(group), **test_metrics(model, group))
                           for scene, group in groups.items()}
                save(folder / "final_model.pt", lambda p: torch.save({**best, "stage": 2, "variant": name}, p))
                results[name] = dict(variant=name, counts=counts, normalization=NORMALIZATION,
                                     best_epoch=best["epoch"], last_epoch=result["last_epoch"],
                                     validation=best["validation"], test=test, test_scenarios=metrics)
                write_json(summary, results[name])
            write_json(folder / "status.json", dict(state="complete", updated=stamp(),
                                                     best_epoch=results[name]["best_epoch"]))
            statuses[name] = "complete"
        except Exception as error:
            statuses[name] = "failed"
            write_json(folder / "status.json", dict(state="failed", updated=stamp(), error=str(error)))
            traceback.print_exc()
    write_json(output / "summary.json", results)
    write_json(status, dict(state="complete" if len(results) == len(VARIANTS) else "failed",
                            updated=stamp(), models=statuses))
    if len(results) != len(VARIANTS):
        raise RuntimeError("One or more ablations failed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--dataset", type=Path, default=DATA)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    run(args.output.resolve(), args.dataset.resolve(), args.threads)
