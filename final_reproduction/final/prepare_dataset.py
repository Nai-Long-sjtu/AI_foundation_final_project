"""Materialize the donor-balanced data with doubled masked and cross-donor noise."""

import csv
import hashlib
import json
from pathlib import Path
from shutil import copy2

from final_code.paths import PROJECT


ROOT = PROJECT
DATASET = ROOT / "dataset"
SOURCE = PROJECT / "train_sample_splitted_balanced"
TRIAL = PROJECT / "results/noise_increase"
HIGHER_NOISE_SCENARIOS = ("masked", "cross_donor", "cross_donor_unknown")


def needs_higher_noise(record):
    return record["scenario"] in HIGHER_NOISE_SCENARIOS and record["replicate"] == "with_noise"


def prepare():
    source_records = (SOURCE / "split_records.json").read_bytes()
    records = json.loads(source_records)
    expected = {(split, f"T{index:03d}") for split, batches in records.items()
                for index, row in enumerate(batches, 1) if needs_higher_noise(row)}
    assert len(expected) == 195
    audit = {"source_records_sha256": hashlib.sha256(source_records).hexdigest(),
             "masked_noise_range": [.01, .05], "masked_noise_multiplier": 2,
             "cross_donor_noise_range": [.01, .05], "cross_donor_noise_multiplier": 2}
    complete = DATASET / "dataset_ready.json"
    if complete.is_file():
        if json.loads(complete.read_text(encoding="utf-8")) != audit:
            raise ValueError("Final data were prepared using a different source split.")
        return
    if not (TRIAL / "by_batch.csv").is_file() or any(
        not (TRIAL / "cases" / split / key / "nmfExpr.txt").is_file() for split, key in expected
    ):
        from final.noise_increase import run
        run(TRIAL, 3)
    with (TRIAL / "by_batch.csv").open(encoding="utf-8", newline="") as stream:
        higher = {(row["split"], row["id"]): row for row in csv.DictReader(stream) if row["condition"] == "doubled"}
    assert set(higher) == expected and all(row["converged"] == "True" for row in higher.values())
    changed = set()
    for split, batches in records.items():
        for index, row in enumerate(batches, 1):
            key = f"T{index:03d}"
            old = SOURCE / split / key
            target = DATASET / split / key
            target.mkdir(parents=True, exist_ok=True)
            for path in old.iterdir():
                copy2(path, target / path.name)
            if (split, key) not in higher:
                continue
            score = higher[split, key]
            assert score["path"] == row["path"] and needs_higher_noise(row)
            replacement = TRIAL / "cases" / split / key
            for name in ("bulk.txt", "nmfExpr.txt", "pairingMatrix.txt", "truthPairingMatrix.txt", "nmfRatio.txt"):
                copy2(replacement / name, target / name)
            row.update(gaussian_sigma=float(score["gaussian_sigma"]),
                       sigma_over_clean_rms=float(score["sigma_over_clean_rms"]),
                       clipped_values=int(score["clipped_or_zero_values"]))
            assert .01 <= row["sigma_over_clean_rms"] <= .05
            accepted = int(score["accepted_pairs"])
            row["nmf"].update(converged=True, iteration_limit=int(score["iteration_limit"]), paired_components=accepted,
                              unpaired_components=len(row["bulk_types"])-accepted,
                              unpaired_references=len(row["reference_types"])-accepted,
                              input_pairs_agreeing_with_truth_labels=int(score["correct_pairs"]),
                              input_pairs_disagreeing_with_truth_labels=int(score["wrong_pairs"]))
            changed.add((split, key))
        print(split, len(batches), "prepared", flush=True)
    assert changed == set(higher)
    summary = json.loads((SOURCE / "split_summary.json").read_text(encoding="utf-8"))
    manifest = json.loads((PROJECT / "assets/generation.json").read_text(encoding="utf-8"))
    summary.update(generation_seed=manifest["seed"], nmf_seed=manifest["nmf_seed"])
    summary["noise_sigma_over_clean_rms"] = {"regular": [.01, .05], "masked": [.01, .05],
                                             "cross_donor": [.01, .05], "cross_donor_unknown": [.01, .05]}
    (DATASET / "split_records.json").write_text(json.dumps(records, indent=2)+"\n", encoding="utf-8")
    (DATASET / "split_summary.json").write_text(json.dumps(summary, indent=2)+"\n", encoding="utf-8")
    copy2(SOURCE / "assignments.tsv", DATASET / "assignments.tsv")
    copy2(TRIAL / "by_batch.csv", ROOT / "noise_increase_audit.csv")
    complete.write_text(json.dumps(audit, indent=2)+"\n", encoding="utf-8")
    print("All", sum(map(len, records.values())), "batches prepared;", len(changed), "replaced", flush=True)


if __name__ == "__main__":
    prepare()
