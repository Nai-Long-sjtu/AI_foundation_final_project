"""Build a donor-disjoint split balanced across deconvolution scenarios."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import random
from shutil import copy2
from tempfile import TemporaryDirectory

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix

from final_code.paths import PROJECT
from .split_dataset import SAMPLE_FILES, SAMPLE_ROOT, SEED, SPLITS


OUTPUT = PROJECT / "train_sample_splitted_balanced"
SCENARIOS = ("regular", "masked", "cross_donor", "cross_donor_unknown")
TARGET = np.array((.70, .15, .15))
MIN_CROSS_PAIRS = 2


def allocate(records, tolerance, time_limit):
    pairs = [tuple(sorted({row["bulk_donor"], row["reference_donor"]})) for row in records]
    donors = sorted({donor for pair in pairs for donor in pair})
    groups = [(donor,) for donor in donors] + sorted({pair for pair in pairs if len(pair) == 2})
    group_ids = {group: index for index, group in enumerate(groups)}
    counts = np.zeros((len(SCENARIOS), len(groups)))
    for record, pair in zip(records, pairs, strict=True):
        counts[SCENARIOS.index(record["scenario"]), group_ids[pair]] += 1

    n_splits = len(SPLITS)
    memberships = np.arange(len(groups) * n_splits).reshape(len(groups), n_splits)
    deviation = memberships.size + np.arange(len(SCENARIOS) * n_splits).reshape(len(SCENARIOS), n_splits)
    n_variables = memberships.size + deviation.size
    coefficients, lower, upper = [], [], []

    def constrain(indices, weights, minimum, maximum):
        row = np.zeros(n_variables)
        row[indices] = weights
        coefficients.append(row)
        lower.append(minimum)
        upper.append(maximum)

    for donor in donors:
        constrain(memberships[group_ids[donor,]], 1, 1, 1)
    for a, b in groups[len(donors):]:
        indices = memberships[[group_ids[a,], group_ids[b,], group_ids[a, b]]]
        for i, j, pair in indices.T:
            constrain([pair, i], [1, -1], -np.inf, 0)
            constrain([pair, j], [1, -1], -np.inf, 0)
            constrain([pair, i, j], [1, -1, -1], -1, np.inf)

    # Validation and test are interchangeable at equal targets. Break that symmetry.
    constrain(memberships[:len(donors), 1:].ravel(),
              np.repeat(np.arange(1, len(donors) + 1), 2) * np.tile([1, -1], len(donors)), 0, np.inf)

    totals = counts.sum(axis=1)
    objective = np.zeros(n_variables)
    objective[memberships] = -counts.sum(axis=0)[:, None]
    for sc, weights in enumerate(counts):
        all_splits = np.repeat(weights, n_splits)
        for split_id, target in enumerate(TARGET):
            own = np.zeros_like(all_splits)
            own[split_id::n_splits] = weights
            constrain(memberships[:, split_id], weights, 1, np.inf)
            if SCENARIOS[sc].startswith("cross_donor"):
                observed_pairs = memberships[len(donors):, split_id][weights[len(donors):] > 0]
                constrain(observed_pairs, 1, MIN_CROSS_PAIRS, np.inf)
            constrain(memberships.ravel(), own - (target - tolerance) * all_splits, 0, np.inf)
            constrain(memberships.ravel(), own - (target + tolerance) * all_splits, -np.inf, 0)
            diff = own - target * all_splits
            indices = np.r_[memberships.ravel(), deviation[sc, split_id]]
            constrain(indices, np.r_[diff, -1], -np.inf, 0)
            constrain(indices, np.r_[-diff, -1], -np.inf, 0)
            # The tie-break costs less than one retained batch over the full feasible range.
            objective[deviation[sc, split_id]] = 1 / (len(SCENARIOS) * n_splits * totals[sc])

    result = milp(
        objective, integrality=np.r_[np.ones(memberships.size), np.zeros(deviation.size)],
        bounds=Bounds(0, np.r_[np.ones(memberships.size), np.full(deviation.size, np.inf)]),
        constraints=LinearConstraint(csr_matrix(coefficients), lower, upper),
        options={"time_limit": time_limit, "mip_rel_gap": 0.0},
    )
    if result.x is None:
        raise RuntimeError(f"No feasible donor allocation found: {result.message}")
    assignments = {donor: SPLITS[int(np.argmax(result.x[memberships[group_ids[donor,]]]))] for donor in donors}
    splits, excluded = partition(records, assignments, tolerance)
    return splits, excluded, assignments, dict(status=int(result.status), gap=float(result.mip_gap))


def partition(records, assignments, tolerance):
    donors = {record[key] for record in records for key in ("bulk_donor", "reference_donor")}
    if donors != set(assignments) or not set(assignments.values()) <= set(SPLITS):
        raise ValueError("Donor assignments must cover the complete corpus.")
    splits = {key: [] for key in SPLITS}
    excluded = []
    for record in records:
        bulk = assignments[record["bulk_donor"]]
        reference = assignments[record["reference_donor"]]
        if bulk == reference:
            splits[bulk].append(record)
        else:
            excluded.append(record)
    for scenario in SCENARIOS:
        scenario_counts = np.array([sum(row["scenario"] == scenario for row in rows) for rows in splits.values()])
        if np.any(scenario_counts == 0) or np.any(np.abs(scenario_counts / scenario_counts.sum() - TARGET) > tolerance + 1e-8):
            raise RuntimeError(f"The donor allocation missed its targets for {scenario}.")

    rng = random.Random(SEED)
    for rows in splits.values():
        rows.sort(key=lambda row: row["path"])
        rng.shuffle(rows)
    return splits, excluded


def export(sample_root, output, tolerance, time_limit, donor_file=None):
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    manifest = json.loads((sample_root / "manifest.json").read_text(encoding="utf-8"))
    records = manifest["records"]
    if donor_file is None:
        splits, excluded, donors, optimization = allocate(records, tolerance, time_limit)
    else:
        groups = json.loads(donor_file.read_text(encoding="utf-8"))
        donors = {donor: name for name, members in groups.items() for donor in members}
        if set(groups) != set(SPLITS) or len(donors) != sum(map(len, groups.values())):
            raise ValueError("Each donor must belong to exactly one split.")
        optimization = None
        splits, excluded = partition(records, donors, tolerance)
    bulk_root = Path(manifest["bulk_root"])
    files = [manifest[key] for key in SAMPLE_FILES]
    bulk_file = manifest["bulk_file"]
    info = dict(
        seed=SEED, target=dict(zip(SPLITS, TARGET.tolist())), tolerance=tolerance,
        grouping="donor-disjoint, excluding cross-split pairs", source_batch_count=len(records),
        min_cross_pairs_per_scenario_and_split=MIN_CROSS_PAIRS,
        counts={name: len(rows) for name, rows in splits.items()},
        scenario_counts={name: dict(Counter(row["scenario"] for row in rows)) for name, rows in splits.items()},
        noise_counts={name: dict(Counter(row["replicate"] for row in rows)) for name, rows in splits.items()},
        donors={name: sorted(donor for donor, group in donors.items() if group == name) for name in SPLITS},
        excluded_counts=dict(Counter(row["scenario"] for row in excluded)), optimization=optimization,
    )
    print(json.dumps(info, indent=2), flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".balanced_split_") as staging:
        stage = Path(staging) / "dataset"
        assignment_rows = []
        for name, rows in splits.items():
            for i, row in enumerate(rows, 1):
                sample_id = f"T{i:03d}"
                folder = stage / name / sample_id
                folder.mkdir(parents=True)
                source = Path(row["path"])
                for file in files:
                    copy2(sample_root / source / file, folder / file)
                copy2(bulk_root / source / bulk_file, folder / bulk_file)
                assignment_rows.append(dict(split=name, sample=sample_id, **row))
        assignment_rows.extend(dict(split="Excluded", sample="", **row) for row in excluded)
        fields = ("split", "sample", "path", "tissue", "bulk_donor", "reference_donor", "scenario", "replicate")
        with (stage / "assignments.tsv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fields, dialect="excel-tab", extrasaction="ignore")
            writer.writeheader()
            writer.writerows(assignment_rows)
        (stage / "split_summary.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
        (stage / "split_records.json").write_text(json.dumps(splits, indent=2) + "\n", encoding="utf-8")
        stage.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-root", type=Path, default=SAMPLE_ROOT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--tolerance", type=float, default=.05)
    parser.add_argument("--time-limit", type=float, default=90)
    parser.add_argument("--donors", type=Path, help="Reproduce a saved donor assignment.")
    args = parser.parse_args()
    if not 0 < args.tolerance < min(TARGET) or args.time_limit <= 0:
        parser.error("Expected tolerance between zero and 0.15 and a positive time limit.")
    export(args.sample_root, args.output, args.tolerance, args.time_limit, args.donors)
