"""Reconstruct the true expression profile of each cell type within each clean bulk."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from final_code.paths import PROJECT
from .bulk_generation.generate_bulk import EXPERIMENT_CELLS_PER_BULK, read_marker_inputs, weighted_expression
from .bulk_generation.generate_train_samples import mean_weights, pooled_cell_type_expression, sampling_pools
from .bulk_generation.run_acc_filtered_bulk import SEED as ACC_SEED, SOURCE as ACC_SOURCE
from .bulk_generation.single_cell import read_labels
from .split_dataset import SAMPLE_ROOT, choose_splits


def read(path):
    return pd.read_csv(path, sep="\t", index_col=0)


def replay_case(matrix_path, folder, bulk_path, ratio_file, groups, source_types, cell_seed, output):
    bulk = read(bulk_path)
    ratio = read(folder / ratio_file).loc[:, bulk.columns]
    proportions = ratio.to_numpy().T
    quotas = np.rint(proportions * EXPERIMENT_CELLS_PER_BULK).astype(int)
    assert (quotas > 0).all() and (quotas.sum(axis=1) == EXPERIMENT_CELLS_PER_BULK).all()
    np.testing.assert_allclose(quotas / EXPERIMENT_CELLS_PER_BULK, proportions, atol=1e-12)

    pools = dict(zip(source_types, sampling_pools(groups, len(source_types)), strict=True))
    weights = mean_weights([pools[name] for name in ratio.index], quotas, len(groups),
                           np.random.default_rng(cell_seed))
    means = weighted_expression(matrix_path, bulk.index.tolist(), weights)
    means = means.reshape(len(bulk), len(bulk.columns), len(ratio))

    # Check the replay against both the observed clean mixtures and the original batch-level targets.
    np.testing.assert_allclose(np.einsum("gmc,mc->gm", means, proportions), bulk.to_numpy(),
                               atol=2e-7, rtol=1e-9, err_msg=str(bulk_path))
    pooled_truth = read(folder / "trueExpr.txt").loc[bulk.index, ratio.index].to_numpy()
    np.testing.assert_allclose(pooled_cell_type_expression(means, quotas), pooled_truth,
                               atol=2e-7, rtol=1e-9, err_msg=str(folder))
    np.savez(output, expression=means, genes=bulk.index.to_numpy(dtype=str),
             bulks=bulk.columns.to_numpy(dtype=str), cell_types=ratio.index.to_numpy(dtype=str))


def replay(acc_input, output, dataset=None):
    output.mkdir(parents=True, exist_ok=True)
    if dataset is None:
        manifest = json.loads((SAMPLE_ROOT / "manifest.json").read_text(encoding="utf-8"))
        splits = choose_splits(manifest["records"])
        generation_seed = manifest["seed"]
    else:
        splits = json.loads((dataset / "split_records.json").read_text(encoding="utf-8"))
        metadata = json.loads((dataset / "split_summary.json").read_text(encoding="utf-8"))
        if "generation_seed" in metadata:
            generation_seed = metadata["generation_seed"]
        else:
            original = SAMPLE_ROOT / "manifest.json"
            if not original.is_file():
                original = PROJECT / "cross_donor_overlap/train_sample/manifest.json"
            generation_seed = json.loads(original.read_text(encoding="utf-8"))["seed"]
    with threadpool_limits(1):
        acc_types = read(acc_input / "bulkRatio.txt").index
        groups = acc_types.get_indexer(read_labels(ACC_SOURCE / "singleCellLabels.txt"))
        assert (groups >= 0).all()
        replay_case(ACC_SOURCE / "singleCellExpr.txt", acc_input, acc_input / "bulk.txt", "bulkRatio.txt",
                    groups, acc_types, np.random.SeedSequence([ACC_SEED, 2, 1]), output / "ACC.npz")
        print("Replayed ACC's 100 clean bulks.", flush=True)
        for i, record in enumerate(splits["Test"], 1):
            if record["replicate"] != "without_noise" or record["scenario"] != "regular":
                continue
            source = PROJECT / "combined_CELLxGENE" / record["tissue"] / record["bulk_donor"]
            names, groups, _ = read_marker_inputs(source)
            if dataset is None:
                batch = SAMPLE_ROOT / record["path"]
                bulk = Path(manifest["bulk_root"]) / record["path"] / manifest["bulk_file"]
            else:
                batch = dataset / "Test" / f"T{i:03d}"
                bulk = batch / "bulk.txt"
            seed = np.random.SeedSequence([generation_seed, 2, record["random_stream"]])
            replay_case(source / "singleCellExpr.txt", batch, bulk, "trueRatio.txt",
                        groups, names, seed, output / f"T{i:03d}.npz")
            print(f"Replayed T{i:03d}'s 100 clean bulks.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("acc_input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--dataset", type=Path)
    args = parser.parse_args()
    replay(args.acc_input, args.output, args.dataset)
