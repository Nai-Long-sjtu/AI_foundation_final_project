"""Apply one of the six plotted attention configurations to a prepared case."""

import argparse
from pathlib import Path

import numpy as np
import torch

from final_code.paths import MODEL_DIR
from .models.model_variants import base, CellEncoder, CellModel
from .models.encoder_bulk.model import load_model as load_bulk_model
from .score_architectures import ARCHITECTURES, table


WEIGHTS = {
    **{name: MODEL_DIR / f"L_{name}.pt" for name in ARCHITECTURES},
    "single-cell": MODEL_DIR / "single_cell_input.pt",
    "bulk": MODEL_DIR / "bulk_input.pt",
}


def tensor(values):
    return torch.from_numpy(np.ascontiguousarray(values, dtype=np.float32))


def load_model(name, checkpoint=None):
    path = WEIGHTS[name] if checkpoint is None else checkpoint
    if name == "bulk":
        return load_bulk_model(path).eval()
    state = torch.load(path, map_location="cpu", weights_only=True)
    if name == "single-cell":
        model = CellModel(**base.BASE_CONFIG,
                          proportion_normalization=state.get("proportion_normalization", "simplex"))
        type_bits = 3 if state["kind"] == "cells_3bit" else 2
        model.encoder[0] = CellEncoder(model.encoder[0], type_bits=type_bits)
        for _ in range(1, state["encoder_layers"]):
            model.encoder.append(CellEncoder(base.ResidualAttention(base.GENES), type_bits=type_bits))
    else:
        layers, bulk_attention = ARCHITECTURES[name]
        model = base.DeconvolutionTransformer(
            encoder_layers=layers, bulk_attention=bulk_attention,
            proportion_normalization=state.get("proportion_normalization", "simplex"),
        )
    model.set_stage(2)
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
