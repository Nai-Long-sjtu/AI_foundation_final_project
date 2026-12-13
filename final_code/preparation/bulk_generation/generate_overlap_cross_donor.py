"""Generate shared-type and missing-reference batches from different donors."""

from final_code.paths import PROJECT

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from final_code.deconvolution.batch_pairing import SEED, decompose
from final_code.preparation.bulk_generation.generate_bulk import EXPERIMENT_CELLS_PER_BULK, write_table
from final_code.preparation.bulk_generation.generate_train_samples import (
    Batch, Donor, MIXTURES, NOISE_RANGES, REFERENCE_FILE, TRUE_EXPRESSION_FILE,
    TRUE_RATIO_FILE, draw_quotas, export_donor, export_references, initialize_worker,
)


SOURCE = (PROJECT / "combined_CELLxGENE")
EXISTING_SAMPLE = (PROJECT / "train_sample")
EXISTING_SPLITS = (PROJECT / "train_sample_splitted")
OUTPUT = (PROJECT / "cross_donor_overlap")
MIN_SHARED = 4
SPLITS = ("Train", "Validation", "Test")
NMF_FILE = "nmfExpr.txt"
INPUT_PAIR_FILE = "pairingMatrix.txt"
TRUTH_PAIR_FILE = "truthPairingMatrix.txt"


def digest(path):
    return sha256(path.read_bytes()).digest()


def load_existing(sample_root, split_root):
    """Recover the existing donor partition from the flat copies on disk."""
    manifest = json.loads((sample_root / "manifest.json").read_text(encoding="utf-8"))
    ratio_file = manifest["true_ratio_file"]
    by_digest = {}
    used = defaultdict(set)
    for row in manifest["records"]:
        path = sample_root / row["path"] / ratio_file
        key = digest(path)
        if "eligible_existing_split" not in row or row["eligible_existing_split"] in SPLITS:
            if key in by_digest:
                raise ValueError(f"Existing training batches have identical proportion files: {path}")
            by_digest[key] = row
        ratios = pd.read_csv(path, sep="\t", index_col=0)
        counts = np.rint(ratios.to_numpy().T * EXPERIMENT_CELLS_PER_BULK).astype(int)
        used[len(ratios)].update(map(tuple, counts))

    donor_splits = {}
    seen = set()
    for split in SPLITS:
        for path in (split_root / split).glob(f"*/{ratio_file}"):
            key = digest(path)
            if key not in by_digest or key in seen:
                raise ValueError(f"Cannot match existing split sample uniquely: {path}")
            seen.add(key)
            row = by_digest[key]
            for donor in (row["bulk_donor"], row["reference_donor"]):
                if donor_splits.setdefault(donor, split) != split:
                    raise ValueError(f"Existing donor {donor} appears in more than one split.")
    if seen != set(by_digest):
        raise ValueError("The existing split directories and manifest cover different batches.")
    return manifest, used, donor_splits


def plan(source, manifest, used, min_shared):
    original = manifest["records"]
    seed = manifest["seed"]
    stream = max(row["random_stream"] for row in original)
    historical_unmatched = {
        (row["tissue"], row["bulk_donor"]): tuple(row["original_baseline_unmatched_types"])
        for row in original if row.get("original_baseline_unmatched_types")
    }
    tissues = defaultdict(list)
    for path in sorted(source.glob("*/*/bulkRatio.txt")):
        ratios = pd.read_csv(path, sep="\t", index_col=0)
        donor_dir = path.parent
        tissue = donor_dir.parent.name
        counts = np.rint(ratios.to_numpy().T * EXPERIMENT_CELLS_PER_BULK).astype(int)
        old_quotas = tuple(map(tuple, counts))
        used[len(ratios)].update(old_quotas)
        notes = historical_unmatched.get((tissue, donor_dir.name), ())
        tissues[tissue].append(Donor(donor_dir, tuple(ratios.index), notes, old_quotas))

    plans = defaultdict(list)
    metadata = {}
    pair_index = 0
    for tissue, donors in tissues.items():
        for a in donors:
            bulk_types = set(a.types)
            for b in donors:
                if a.path == b.path:
                    continue
                ref_types = set(b.types)
                shared = tuple(name for name in a.types if name in ref_types)
                if len(shared) < min_shared:
                    continue
                pair_index += 1
                extra = tuple(name for name in a.types if name not in ref_types)
                rng = np.random.default_rng(np.random.SeedSequence([seed, 4, pair_index]))
                if extra:
                    unknown_type = extra[rng.integers(len(extra))]
                    unknown_bulk = tuple(name for name in a.types if name in shared or name == unknown_type)
                    hidden = None
                    unknown_mode = "bulk_extra_type"
                else:
                    unknown_type = shared[rng.integers(len(shared))]
                    unknown_bulk = shared
                    hidden = unknown_type
                    unknown_mode = "masked_shared_reference"

                pair = f"{a.path.name}_to_{b.path.name}"
                reference = replace(b, types=shared)
                cases = (
                    ("cross_donor", shared, None, None, "shared_only"),
                    ("cross_donor_unknown", unknown_bulk, hidden, unknown_type, unknown_mode),
                )
                for scenario, types, mask, unavailable, mode in cases:
                    for noisy in (False, True):
                        stream += 1
                        draw = np.random.default_rng(np.random.SeedSequence([seed, 1, stream]))
                        quotas = draw_quotas(draw, len(types), used[len(types)])
                        replicate = "with_noise" if noisy else "without_noise"
                        relative = Path(tissue) / pair / replicate / scenario
                        plans[a.path].append(Batch(relative, replace(a, types=types), reference,
                                                   scenario, noisy, mask, stream, quotas))
                        metadata[relative.as_posix()] = dict(
                            cross_donor_variant=mode, shared_types=list(shared),
                            unknown_cell_type=unavailable, bulk_source_types=list(a.types),
                            reference_source_types=list(b.types),
                            bulk_type_coverage=len(shared) / len(bulk_types),
                            reference_type_coverage=len(shared) / len(ref_types),
                        )
    return plans, metadata, pair_index


def annotate(row, donor_splits, context):
    bulk_types, reference_types = set(row["bulk_types"]), set(row["reference_types"])
    expected = {context["unknown_cell_type"]} if context["unknown_cell_type"] is not None else set()
    if bulk_types - reference_types != expected or reference_types - bulk_types:
        raise ValueError(f"Inconsistent reference coverage at {row['path']}")
    bulk_split = donor_splits[row["bulk_donor"]]
    reference_split = donor_splits[row["reference_donor"]]
    row.update(
        **context,
        bulk_only_types=sorted(bulk_types - reference_types),
        existing_bulk_split=bulk_split, existing_reference_split=reference_split,
        eligible_existing_split=bulk_split if bulk_split == reference_split else None,
    )


def read_table(path):
    return pd.read_csv(path, sep="\t", index_col=0)


def generate(source, sample_root, split_root, output, workers, min_shared):
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    master, used, donor_splits = load_existing(sample_root, split_root)
    plans, contexts, pair_count = plan(source, master, used, min_shared)
    if not plans:
        raise ValueError("No cross-donor pairs share the required number of cell types.")
    total = sum(map(len, plans.values()))
    print(f"Planned {pair_count} directed donor pairs, {total} batches, {total * len(MIXTURES)} bulks.", flush=True)

    with TemporaryDirectory(dir=output.parent, prefix=".cross_donor_overlap_") as work, \
            ProcessPoolExecutor(max_workers=workers, initializer=initialize_worker) as executor:
        staging = Path(work) / "dataset"
        samples = staging / "train_sample"
        bulks = staging / "train_bulk"
        samples.mkdir(parents=True)
        bulks.mkdir()
        ordered = sorted(plans, key=lambda p: (p / "singleCellExpr.txt").stat().st_size, reverse=True)
        jobs = [executor.submit(export_donor, path, plans[path], master["seed"], samples) for path in ordered]
        records = []
        for count, job in enumerate(as_completed(jobs), 1):
            records.extend(job.result())
            if count % 10 == 0 or count == len(jobs):
                print(f"Generated {count}/{len(jobs)} bulk sources, {len(records)}/{total} batches.", flush=True)

        export_references(samples, source, records)
        jobs = {executor.submit(decompose, samples / row["path"], row): row for row in records}
        for count, job in enumerate(as_completed(jobs), 1):
            row = jobs[job]
            row["nmf"] = job.result()
            annotate(row, donor_splits, contexts[row["path"]])
            destination = bulks / row["path"]
            destination.mkdir(parents=True)
            (samples / row["path"] / "bulk.txt").rename(destination / "bulk.txt")
            if count % 25 == 0 or count == total:
                print(f"Completed NMF and pairing for {count}/{total} batches.", flush=True)
        split_counts = Counter(row["eligible_existing_split"] or "cross_split" for row in records)
        metadata = dict(
            seed=master["seed"], source=str(source), parent_manifest=str(sample_root / "manifest.json"),
            source_splits=str(split_root), samples=len(plans), directed_pairs=pair_count, batches=total,
            mixtures=total * len(MIXTURES), cells_per_mixture=EXPERIMENT_CELLS_PER_BULK,
            min_shared_types=min_shared,
            noise_sigma_over_clean_rms=NOISE_RANGES["other"],
            counts_by_existing_split=dict(split_counts),
            counts_by_cross_donor_variant=dict(Counter(row["cross_donor_variant"] for row in records)),
            training_eligibility="A batch belongs to an existing split only if both donors belong to it.",
            case_definition=("Regular uses the shared cell types on both sides. Unknown uses one bulk-only "
                             "type, or hides one shared reference when the bulk donor has no private type."),
            mean_expression_granularity="sample",
            expression_truth="Ratio and expression include all bulk types before noise, including the unknown type.",
            reference_expression_file=REFERENCE_FILE, true_ratio_file=TRUE_RATIO_FILE,
            true_expression_file=TRUE_EXPRESSION_FILE, bulk_file="bulk.txt",
            nmf_expression_file=NMF_FILE, pairing_matrix_file=INPUT_PAIR_FILE,
            truth_pairing_matrix_file=TRUTH_PAIR_FILE, nmf_seed=SEED,
            nmf_pairing="RMSE dual minima followed by single minima using visible reference spectra",
            truth_pairing="Minimum total RMSE between NMF spectra and the true bulk-donor spectra",
            bulk_root=str(output / "train_bulk"),
            records=sorted(records, key=lambda row: row["path"]),
        )
        (samples / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        staging.rename(output)
    print(f"Published {total} batches to {output}: {dict(split_counts)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--existing-sample", type=Path, default=EXISTING_SAMPLE)
    parser.add_argument("--existing-splits", type=Path, default=EXISTING_SPLITS)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--min-shared", type=int, default=MIN_SHARED)
    args = parser.parse_args()
    if args.workers < 1 or args.min_shared < 2:
        parser.error("Expected positive workers and at least two shared cell types.")
    generate(args.source.resolve(), args.existing_sample.resolve(), args.existing_splits.resolve(),
             args.output.resolve(), args.workers, args.min_shared)


if __name__ == "__main__":
    main()
