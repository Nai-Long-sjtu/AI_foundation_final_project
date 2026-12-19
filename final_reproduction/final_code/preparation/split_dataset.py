"""Export anonymous, donor-disjoint copies of the preprocessed training data."""

from final_code.paths import PROJECT

from collections import Counter, defaultdict
import argparse
from itertools import combinations
import json
from pathlib import Path
import random
from shutil import copy2
from tempfile import TemporaryDirectory


OUTPUT = PROJECT / "train_sample_splitted"
SAMPLE_ROOT = PROJECT / "train_sample"
SEED = 42
SPLITS = ("Train", "Validation", "Test")
SAMPLE_FILES = (
    "reference_expression_file", "true_ratio_file", "true_expression_file",
    "nmf_expression_file", "pairing_matrix_file", "truth_pairing_matrix_file",
)


def donor_groups(records):
    links = defaultdict(set)
    for row in records:
        a, b = row["bulk_donor"], row["reference_donor"]
        links[a].add(b)
        links[b].add(a)
    by_donor = defaultdict(list)
    for row in records:
        by_donor[row["bulk_donor"]].append(row)
    unseen = set(links)
    groups = []
    while unseen:
        pending = [min(unseen)]
        members = set()
        while pending:
            donor = pending.pop()
            if donor in unseen:
                unseen.remove(donor)
                members.add(donor)
                pending.extend(links[donor] & unseen)
        groups.append([row for donor in sorted(members) for row in by_donor[donor]])
    return sorted(groups, key=len, reverse=True)


def choose_splits(records):
    original = [row for row in records if "eligible_existing_split" not in row]
    train, *held_out = donor_groups(original)
    rng = random.Random(SEED)
    rng.shuffle(held_out)
    candidates = [index for index, group in enumerate(held_out)
                  if all(row["scenario"] != "cross_donor" for row in group)]
    target = sum(map(len, held_out)) / 2
    choices = (combo for size in range(1, len(candidates)+1) for combo in combinations(candidates, size)
               if len(combo) < len(held_out))
    validation_groups = set(min(choices, key=lambda combo: abs(target-sum(len(held_out[i]) for i in combo))))
    validation = [row for i, group in enumerate(held_out) if i in validation_groups for row in group]
    test = [row for i, group in enumerate(held_out) if i not in validation_groups for row in group]
    result = dict(zip(SPLITS, (train, validation, test)))
    for name, group in result.items():
        rng.shuffle(group)
        group.extend(row for row in records if row.get("eligible_existing_split") == name)
    return result


def export_splits(sample_root, output):
    manifest = json.loads((sample_root / "manifest.json").read_text(encoding="utf-8"))
    splits = choose_splits(manifest["records"])
    donors = {name: {row[key] for row in rows for key in ("bulk_donor", "reference_donor")}
              for name, rows in splits.items()}
    if any(donors[a] & donors[b] for a, b in combinations(SPLITS, 2)):
        raise RuntimeError("A donor appears in multiple splits.")
    assigned = sum("eligible_existing_split" not in row or row["eligible_existing_split"] in SPLITS
                   for row in manifest["records"])
    if sum(map(len, splits.values())) != assigned:
        raise RuntimeError("A sample was lost while splitting.")
    paths = [output / name for name in SPLITS]
    if any(p.exists() for p in paths):
        raise FileExistsError("A split already exists.")

    bulk_root = Path(manifest["bulk_root"])
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output, prefix=".split_staging_") as staging:
        stage = Path(staging)
        for name, rows in splits.items():
            for i, row in enumerate(rows, 1):
                destination = stage / name / f"T{i:03d}"
                destination.mkdir(parents=True)
                relative = Path(row["path"])
                for key in SAMPLE_FILES:
                    file = manifest[key]
                    copy2(sample_root / relative / file, destination / file)
                bulk_file = manifest["bulk_file"]
                copy2(bulk_root / relative / bulk_file, destination / bulk_file)
            counts = Counter(row["scenario"] for row in rows)
            print(f"{name}: {len(rows)} samples, {len(donors[name])} donors, {dict(counts)}", flush=True)
        info = {"seed": SEED, "grouping": "donor components joined through cross-donor pairs",
                "counts": {name: len(rows) for name, rows in splits.items()}}
        (stage / "split_summary.json").write_text(json.dumps(info, indent=2)+"\n", encoding="utf-8")
        for name in SPLITS:
            (stage / name).rename(output / name)
        (stage / "split_summary.json").rename(output / "split_summary.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-root", type=Path, default=SAMPLE_ROOT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    export_splits(args.sample_root, args.output)
