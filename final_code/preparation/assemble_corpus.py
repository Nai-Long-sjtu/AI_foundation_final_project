"""Assemble the base and overlap data into a new, non-destructive sample tree."""

import argparse
from collections import Counter
import json
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory

import pandas as pd

from .split_dataset import SAMPLE_FILES, choose_splits


def read_manifest(samples):
    return json.loads((samples / "manifest.json").read_text(encoding="utf-8"))


def passes_unknown_pairing(samples, record):
    unknown = record["unknown_cell_type"]
    if unknown is None:
        return True
    folder = samples / record["path"]
    truth = pd.read_csv(folder / "truthPairingMatrix.txt", sep="\t", index_col=0)
    reference = pd.read_csv(folder / "pairingMatrix.txt", sep="\t", index_col=0)
    component = truth[unknown].idxmax()
    return not reference.loc[component].any()


def assemble(base, overlap, output):
    if output.exists():
        raise FileExistsError(output)
    original, supplemental = read_manifest(base), read_manifest(overlap)
    retained = [entry for entry in supplemental["records"] if passes_unknown_pairing(overlap, entry)]
    added = [{**row, "path": f"cross_donor_overlap/{row['path']}", "dataset_extension": "cross_donor_overlap"}
             for row in retained]
    records = [*original["records"], *added]
    assert len({row["path"] for row in records}) == len(records)
    old_split, new_split = choose_splits(original["records"]), choose_splits(records)
    assert all(new_split[key][:len(values)] == values for key, values in old_split.items())
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".assemble_") as temporary:
        stage = Path(temporary) / "dataset"
        for new, source, metadata, old in zip(
                records,
                [base] * len(original["records"]) + [overlap] * len(retained),
                [original] * len(original["records"]) + [supplemental] * len(retained),
                [*original["records"], *retained], strict=True):
            folder = stage / "train_sample" / new["path"]
            folder.mkdir(parents=True)
            for key in SAMPLE_FILES:
                filename = metadata[key]
                copy2(source / old["path"] / filename, folder / filename)
            bulk = stage / "train_bulk" / new["path"] / "bulk.txt"
            bulk.parent.mkdir(parents=True)
            copy2(Path(metadata["bulk_root"]) / old["path"] / metadata["bulk_file"], bulk)
        groups = Counter(row["eligible_existing_split"] or "cross_split" for row in retained)
        original.update(bulk_root=str(output.resolve() / "train_bulk"), bulk_file="bulk.txt",
                        records=records, batches=len(records), mixtures=sum(row["mixtures"] for row in records),
                        overlap_import=dict(added_batches=len(retained), counts=dict(groups),
                                            removed_wrong_unknown_pairing_batches=len(supplemental["records"]) -
                                            len(retained)))
        (stage / "train_sample" / "manifest.json").write_text(json.dumps(original, indent=2), encoding="utf-8")
        stage.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path, help="Paired base sample folder.")
    parser.add_argument("overlap", type=Path, help="Supplemental train_sample folder.")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    assemble(args.base, args.overlap, args.output)
