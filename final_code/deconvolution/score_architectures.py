"""Score the four layer checkpoints against the frozen test cases."""

import numpy as np
import pandas as pd

from final_code.paths import MODEL_DIR


ARCHITECTURES = {"E1D0": (1, False), "E1D1": (1, True), "E2D0": (2, False), "E2D1": (2, True)}


def table(path):
    return pd.read_csv(path, sep="\t", index_col=0)


def score_architectures(metrics, cases):
    from pathlib import Path

    import torch
    from final_code.deconvolution.models.model_variants import base

    torch.set_num_threads(2)
    nets = {}
    for name, (layers, bulk_attention) in ARCHITECTURES.items():
        checkpoint = torch.load(MODEL_DIR / f"L_{name}.pt",
                                map_location="cpu", weights_only=True)
        assert checkpoint["stage"] == 2 and checkpoint["space"] == "compact"
        net = base.DeconvolutionTransformer(encoder_layers=layers, bulk_attention=bulk_attention)
        net.load_state_dict(checkpoint["model"], strict=True)
        net.set_stage(2)
        nets[name] = net.eval()

    def tensor(array):
        return torch.from_numpy(np.ascontiguousarray(array, dtype=np.float32))

    observations = {scene: {name: [[], []] for name in nets} for scene in cases.scene.unique()}
    with torch.inference_mode():
        for case in cases.itertuples(index=False):
            folder = Path(case.folder)
            bulk = table(case.bulk)
            nmf = table(folder / "nmfExpr.txt").loc[bulk.index]
            refs = table(folder / "referenceExpr.txt").loc[bulk.index]
            pairs = table(folder / "pairingMatrix.txt").loc[nmf.columns, refs.columns]
            truth = table(folder / "truthPairingMatrix.txt").loc[nmf.columns]
            assert (truth.sum(axis=0) == 1).all() and (truth.sum(axis=1) == 1).all()
            order = truth.idxmax(axis=1)
            true_p = table(folder / "trueRatio.txt").loc[order, bulk.columns].to_numpy(dtype=np.float32).T
            true_e = table(folder / "trueExpr.txt").loc[bulk.index, order].to_numpy(dtype=np.float32).T
            args = tuple(tensor(x) for x in (nmf.to_numpy().T, refs.to_numpy().T,
                                            pairs.to_numpy(), bulk.to_numpy().T))
            for name, net in nets.items():
                prediction = net(*args)
                p, e = observations[case.scene][name]
                p.extend(100 * np.abs(prediction.proportions.numpy() - true_p).mean(axis=1))
                e.extend(np.abs(prediction.refined_profiles.numpy() - true_e).mean(axis=1))

    for scene, values in observations.items():
        for fresh, previous in zip(values["E1D0"], metrics[scene]["E1D0"]):
            assert np.allclose(fresh, previous, rtol=1e-5, atol=2e-5), scene
        metrics[scene].update(values)
    print("Scored four encoder/decoder configurations and verified the cached E1D0 baseline.", flush=True)
