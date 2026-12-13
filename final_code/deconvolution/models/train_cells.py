"""Train the single-cell encoder experiment to a validation plateau."""

import argparse
from collections import Counter
import json
from pathlib import Path
import time

import torch

from final_code.deconvolution.models.cell_data import CELLS_PER_TYPE, with_cells
from final_code.deconvolution.models.model_variants import base, build_model
from final_code.deconvolution.models.train import DATA, POLICY, ROOT, SEED, fit, read_sample, stamp, validate_split_counts, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--type-bits", type=int, choices=(2, 3), default=2)
    parser.add_argument("--max-cells", type=int, help="Cap cells per type and sample without replacement.")
    parser.add_argument("--encoder-layers", type=int, default=1)
    parser.add_argument("--select-encoding", action="store_true")
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--after", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--initial-checkpoint", type=Path, default=base.INITIAL_CHECKPOINT)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive.")
    if args.encoder_layers < 1:
        parser.error("--encoder-layers must be positive.")
    if args.max_cells is not None and args.max_cells < 1:
        parser.error("--max-cells must be positive.")
    if args.select_encoding and (args.after is None or args.encoder_layers != 2 or args.cache is None):
        parser.error("--select-encoding needs --after, --cache and --encoder-layers 2.")
    torch.set_flush_denormal(True)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(SEED)

    default_name = "single_cells_3bit" if args.type_bits == 3 else "single_cells"
    if args.encoder_layers > 1:
        default_name += f"_encoder{args.encoder_layers}"
    if args.select_encoding:
        default_name = "single_cells_selected_encoder2"
    if args.max_cells is not None:
        default_name += f"_cap{args.max_cells}"
    default_output = ROOT / f"results_{default_name}"
    folder = (args.output or default_output).resolve()
    cache = args.cache.resolve() if args.cache else folder / "cells_cache"
    prerequisite = args.after.resolve() if args.after else None
    if prerequisite is not None and (prerequisite == folder or not prerequisite.is_dir()):
        parser.error("--after must be a different, existing experiment folder.")
    folder.mkdir(parents=True, exist_ok=True)
    status = folder / "status.json"
    type_bits = args.type_bits
    selection = None
    if prerequisite is not None:
        waiting = "waiting_for_encoding_comparison" if args.select_encoding else "waiting_for_encoder2"
        write_json(status, {"state": waiting, "updated": stamp(),
                            "prerequisite": str(prerequisite)})
        required_summary = prerequisite / "summary.json"
        while not required_summary.is_file():
            time.sleep(15)
        previous = json.loads(required_summary.read_text(encoding="utf-8"))
        if previous["result"]["stop_reason"] != "validation_plateau":
            raise RuntimeError("The prerequisite experiment has not reached its validation plateau.")
        if args.select_encoding:
            original = json.loads((ROOT / "results_single_cells" / "summary.json").read_text(encoding="utf-8"))
            if (original["result"]["kind"] != "cells" or previous["result"]["kind"] != "cells_3bit"
                    or original["result"]["stop_reason"] != "validation_plateau"):
                raise RuntimeError("Expected two completed single-layer encoding experiments.")
            scores = {2: original["result"]["best"]["loss"], 3: previous["result"]["best"]["loss"]}
            type_bits = min(scores, key=scores.get)
            selection = {"criterion": "validation_combined_loss", "scores_by_type_bits": scores,
                         "selected_type_bits": type_bits, "selected_component_bits": 16 - type_bits}
            write_json(folder / "selection.json", selection)
    kind = "cells_3bit" if type_bits == 3 else "cells"
    name = "single_cells_3bit" if type_bits == 3 else "single_cells"
    if args.encoder_layers > 1:
        name += f"_encoder{args.encoder_layers}"
    if args.max_cells is not None:
        name += f"_cap{args.max_cells}"
    started = stamp()
    write_json(status, {"state": "loading_splits", "updated": started})
    split = {name: [read_sample(p) for p in sorted((DATA / name).glob("T*"))]
             for name in ("Train", "Validation", "Test")}
    counts = {name: len(samples) for name, samples in split.items()}
    validate_split_counts(counts)
    write_json(status, {"state": "preparing_cells", "updated": stamp()})
    augmented = with_cells(split, cache, float("inf"), max_cells=args.max_cells)
    if augmented is None:
        raise RuntimeError("Could not prepare the full single-cell data cache.")
    cell_counts = {
        subset: Counter(count for sample in batch for count in sample.cells[1].sum(dim=1).tolist())
        for subset, batch in augmented.items()
    }
    write_json(folder / "cell_counts.json", cell_counts)
    initial_checkpoint = args.initial_checkpoint.resolve()
    model = build_model(kind, SEED, encoder_layers=args.encoder_layers, initial_checkpoint=initial_checkpoint)
    result = fit(folder, name, augmented, float("inf"), kind=kind, encoder_layers=args.encoder_layers, model=model)
    summary = {
        "started": started, "completed": stamp(), "dataset": str(DATA), "counts": counts,
        "seed": SEED, "cells_per_visible_type": args.max_cells or CELLS_PER_TYPE,
        "cell_counts_by_split": cell_counts, "cell_sampling": "without_replacement" if args.max_cells else "legacy",
        "cell_cache": str(cache), "type_bits": type_bits, "component_bits": 16 - type_bits,
        "encoder_layers": args.encoder_layers, "bulk_self_attention": True, "encoding_selection": selection,
        "initial_checkpoint": str(initial_checkpoint),
        "expression_weight": base.EXPRESSION_WEIGHT, "policy": POLICY,
        "result": {key: value for key, value in result.items() if key != "epochs"},
    }
    write_json(folder / "summary.json", summary)
    write_json(status, {"state": "complete", "updated": stamp()})


if __name__ == "__main__":
    main()
