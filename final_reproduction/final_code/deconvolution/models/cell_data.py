"""Prepare held-out single-cell reference tokens for each visible cell type."""

from final_code.paths import PROJECT

import os
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import subprocess
import sys
from tempfile import NamedTemporaryFile
import time

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
DATA = PROJECT / "train_sample_splitted_balanced"
SOURCE = PROJECT / "combined_CELLxGENE"
MANIFEST = PROJECT / "train_sample" / "manifest.json"
H5AD = PROJECT / "Tabula-Sapiens-v2" / "Tabula-Sapiens-v2-All-Cells.h5ad"
DECONV = os.environ.get("COURSE_DECONV_PYTHON", sys.executable)
CELLS_PER_TYPE = 10
UNITS = 100_000  # Match the five decimal places in the single-cell export.


def plans(dataset=DATA):
    from final_code.preparation.split_dataset import choose_splits

    split_records = dataset / "split_records.json"
    if split_records.is_file():
        splits = json.loads(split_records.read_text(encoding="utf-8"))
    else:
        manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
        splits = choose_splits(manifest["records"])
    selected = defaultdict(list)
    for split, rows in splits.items():
        for i, record in enumerate(rows, 1):
            name = f"{split}_T{i:03d}"
            batch = dataset / split / f"T{i:03d}"
            original = MANIFEST.parent / record["path"] / "trueRatio.txt"
            if original.exists() and (batch / "trueRatio.txt").read_bytes() != original.read_bytes():
                raise ValueError(f"Manifest does not match split sample {name}")
            ratio = pd.read_csv(batch / "trueRatio.txt", sep="\t", index_col=0)
            reference = pd.read_csv(batch / "referenceExpr.txt", sep="\t", index_col=0)
            if ratio.index.tolist() != record["bulk_types"] or reference.columns.tolist() != record["reference_types"]:
                raise ValueError(f"Cell type labels do not match split sample {name}")
            selected[(record["tissue"], record["reference_donor"])].append((name, batch))
    return selected


def fixed_counts(values):
    expected = 10_000 * UNITS
    fraction = expected / values.sum(dtype=np.float64)
    counts = np.rint(values.astype(np.float64) * fraction).astype(np.int64)
    counts[np.argmax(values)] += expected - counts.sum()
    return counts / UNITS


def prepare(cache, stop, limit=None, *, max_cells=None, cases_file=None, dataset=DATA):
    import h5py

    extension = ".npy" if max_cells is None else ".npz"
    cache.mkdir(parents=True, exist_ok=True)
    if cases_file is None:
        tasks = sorted(plans(dataset).items())
    else:
        manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
        records = {record["path"]: record for record in manifest["records"]}
        selected = defaultdict(list)
        for case in pd.read_csv(cases_file, sep="\t").itertuples(index=False):
            folder = Path(case.folder)
            record = records[folder.relative_to(MANIFEST.parent).as_posix()]
            selected[(record["tissue"], record["reference_donor"])].append((case.id, folder))
        tasks = sorted(selected.items())
    with h5py.File(H5AD, "r") as atlas:
        obs = {barcode: pos for pos, barcode in enumerate(atlas["obs/_index"].asstr()[:])}
        genes = {gene: pos for pos, gene in enumerate(atlas["raw/var/_index"].asstr()[:])}
        counts = atlas["raw/X"]
        ptr = counts["indptr"][:]
        for number, ((tissue, donor), cases) in enumerate(tasks, 1):
            if limit is not None and number > limit:
                return False
            if time.time() >= stop:
                return False
            if all((cache / f"{name}{extension}").exists() for name, _ in cases):
                continue
            source = SOURCE / tissue / donor
            with (source / "singleCellExpr.txt").open(encoding="utf-8-sig") as file:
                barcodes = file.readline().strip().split("\t")
                if barcodes[0].lower() in {"", "gene", "gene_id"}:
                    barcodes = barcodes[1:]
            labels = pd.read_csv(source / "singleCellLabels.txt", sep="\t", dtype=str)["value"].to_numpy()
            if len(barcodes) != len(labels):
                raise ValueError(f"Cell labels and expression columns disagree: {source}")
            labels_unique, group = np.unique(labels, return_inverse=True)
            # Match the pseudo-bulk generator's cell ordering and RNG, then use its held-out half.
            split_rng = np.random.default_rng(42)
            rng = np.random.default_rng(1207)
            additional_rng = np.random.default_rng(1208)
            cells = {}
            undersized = 0
            for i, label in enumerate(labels_unique):
                positions = split_rng.permutation(np.flatnonzero(group == i))
                held_out = positions[:len(positions)//2]
                if not len(held_out):
                    raise ValueError(f"No held-out cells for {source}/{label}")
                small = len(held_out) < CELLS_PER_TYPE
                if max_cells is None:
                    undersized += int(small)
                    picked = rng.choice(held_out, CELLS_PER_TYPE, replace=small)
                else:
                    undersized += int(len(held_out) < max_cells)
                    # Retain the previous draw when it contains ten distinct cells.
                    first = rng.choice(held_out, min(CELLS_PER_TYPE, len(held_out)), replace=False)
                    picked = first[:max_cells]
                    extra = min(max_cells, len(held_out)) - len(picked)
                    if extra > 0:
                        remaining = held_out[~np.isin(held_out, picked)]
                        picked = np.concatenate((picked, additional_rng.choice(remaining, extra, replace=False)))
                cells[label] = [obs[barcodes[j].strip('"')] for j in picked]

            axes = []
            gene_union = set()
            requested = set()
            for name, batch in cases:
                ref = pd.read_csv(batch / "referenceExpr.txt", sep="\t", index_col=0)
                marker = [genes[g] for g in ref.index]
                visible = [cells[label] for label in ref.columns]
                requested.update(cell for row in visible for cell in row)
                gene_union.update(marker)
                axes.append((name, marker, visible))
            marker_union = np.array(sorted(gene_union))
            mapping = {gene: index for index, gene in enumerate(marker_union)}
            tab = {}
            for cell in sorted(requested):
                lo, hi = int(ptr[cell]), int(ptr[cell + 1])
                raw = counts["data"][lo:hi]
                col = counts["indices"][lo:hi]
                valued = fixed_counts(raw)
                lookup = np.searchsorted(marker_union, col).clip(max=len(marker_union)-1)
                keep = marker_union[lookup] == col
                row = np.zeros(len(marker_union), dtype=np.float32)
                row[lookup[keep]] = valued[keep]
                tab[cell] = row
            for name, marker, visible in axes:
                active = [mapping[g] for g in marker]
                width = CELLS_PER_TYPE if max_cells is None else max_cells
                values = np.zeros((len(visible), width, len(active)), dtype=np.float32)
                valid = np.zeros(values.shape[:2], dtype=bool)
                for i, row in enumerate(visible):
                    values[i, :len(row)] = np.stack([tab[cell][active] for cell in row])
                    valid[i, :len(row)] = True
                with NamedTemporaryFile(dir=cache, suffix=".tmp", delete=False) as handle:
                    temporary = Path(handle.name)
                    if max_cells is None:
                        np.save(handle, values)
                    else:
                        np.savez(handle, cells=values, valid=valid)
                try:
                    temporary.replace(cache / f"{name}{extension}")
                finally:
                    temporary.unlink(missing_ok=True)
            label = "replacement groups" if max_cells is None else "below-cap groups"
            print(f"Cell tokens {number}/{len(tasks)} {tissue}/{donor}, {label}={undersized}", flush=True)
    return True


def with_cells(split, cache, stop, *, max_cells=None, dataset=DATA):
    import torch

    if max_cells is None and not (cache / "complete.json").is_file():
        cache = PROJECT / "assets/cells_cache"
    complete = cache / "complete.json"
    if complete.exists() and json.loads(complete.read_text(encoding="utf-8")).get("max_cells") != max_cells:
        raise ValueError(f"Cell cache sampling does not match this experiment: {cache}")
    extension = ".npy" if max_cells is None else ".npz"
    missing = any(
        not (cache / f"{subset}_T{i:03d}{extension}").is_file()
        for subset, samples in split.items() for i in range(1, len(samples) + 1)
    )
    if not complete.exists() or missing:
        raise FileNotFoundError(f"Required single-cell token assets are incomplete: {cache}")
    if json.loads(complete.read_text(encoding="utf-8")).get("max_cells") != max_cells:
        raise ValueError(f"Cell cache sampling does not match this experiment: {cache}")
    output = {}
    for subset, samples in split.items():
        rows = []
        for i, sample in enumerate(samples, 1):
            path = cache / f"{subset}_T{i:03d}"
            if max_cells is None:
                cells = torch.from_numpy(np.load(path.with_suffix(".npy")))
                valid = torch.ones(cells.shape[:2], dtype=torch.bool)
            else:
                with np.load(path.with_suffix(".npz")) as cached:
                    cells = torch.from_numpy(cached["cells"])
                    valid = torch.from_numpy(cached["valid"])
            expected = (len(sample.references), max_cells or CELLS_PER_TYPE, len(sample.genes))
            if tuple(cells.shape) != expected or tuple(valid.shape) != expected[:2] or valid.dtype != torch.bool:
                raise ValueError(f"Cell token shape mismatch for {subset}/T{i:03d}")
            rows.append(sample._replace(cells=(cells, valid)))
        output[subset] = rows
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, default=DATA)
    parser.add_argument("--stop", type=float, default=math.inf)
    parser.add_argument("--cases", type=Path, help="Use benchmark case IDs in place of split-relative IDs.")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--max-cells", type=int)
    args = parser.parse_args()
    if args.max_cells is not None and args.max_cells < 1:
        parser.error("--max-cells must be positive.")
    if not prepare(args.cache, args.stop, args.limit, max_cells=args.max_cells, cases_file=args.cases,
                   dataset=args.dataset):
        sys.exit(2)
    metadata = {"cells_per_type": args.max_cells or CELLS_PER_TYPE, "seed": 1207}
    if args.max_cells is not None:
        metadata.update(max_cells=args.max_cells, additional_seed=1208, replacement=False)
    (args.cache / "complete.json").write_text(json.dumps(metadata)+"\n", encoding="utf-8")
