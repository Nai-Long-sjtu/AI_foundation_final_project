"""Apply a final tail-encoding model to a prepared case."""

import argparse
from pathlib import Path

import numpy as np
import torch

from final_code.paths import MODEL_DIR
from .models.tail_encoding import build_tail_model, NORMALIZATION
from .score_architectures import ARCHITECTURES, table


WEIGHTS = {
    **{name: MODEL_DIR / f"L_{name}.pt" for name in ARCHITECTURES},
    "single-cell": MODEL_DIR / "single_cell_input.pt",
    "bulk": MODEL_DIR / "bulk_input.pt",
    "no_orthogonal_projection": MODEL_DIR / "ablation/no_orthogonal_projection.pt",
    "stage1": MODEL_DIR / "ablation/stage1.pt",
}


def tensor(values):
    return torch.from_numpy(np.ascontiguousarray(values, dtype=np.float32))


def load_model(name, checkpoint=None):
    path = WEIGHTS[name] if checkpoint is None else checkpoint
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("variant", name) != name:
        raise ValueError(f"Unexpected checkpoint for {name}")
    model = build_tail_model(name, proportion_normalization=state.get("proportion_normalization", NORMALIZATION))
    model.set_stage(state.get("stage", 1 if name == "stage1" else 2))
    model.load_state_dict(state["model"] if "model" in state else state["state_dict"], strict=True)
    return model.eval()


@torch.inference_mode()
def predict_case(name, folder, bulk_file, output, checkpoint=None, cells_file=None):
    bulk = table(bulk_file)
    nmf = table(folder / "nmfExpr.txt").loc[bulk.index]
    refs = table(folder / "referenceExpr.txt").loc[bulk.index]
    pair = table(folder / "pairingMatrix.txt").loc[nmf.columns, refs.columns]
    inputs = tuple(tensor(frame.to_numpy()) for frame in (nmf.T, refs.T, pair, bulk.T))
    model = load_model(name, checkpoint)
    if name == "single-cell":
        cells = tensor(np.load(cells_file, allow_pickle=False))
        valid = torch.ones(cells.shape[:2], dtype=torch.bool)
        result = model(*inputs, cells=cells, valid=valid)
    else:
        result = model(*inputs)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, expression=result.refined_profiles.numpy(),
                        proportion=result.proportions.numpy(), genes=bulk.index.to_numpy(dtype=str),
                        components=nmf.columns.to_numpy(dtype=str), bulks=bulk.columns.to_numpy(dtype=str))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=WEIGHTS)
    parser.add_argument("folder", type=Path)
    parser.add_argument("bulk_file", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--cells", type=Path, help="Forwarded reference-cell tensors in reference column order.")
    args = parser.parse_args()
    if args.model == "single-cell" and args.cells is None:
        parser.error("--cells is required for the single-cell input model.")
    torch.set_num_threads(2)
    predict_case(args.model, args.folder, args.bulk_file, args.output, args.checkpoint, args.cells)
