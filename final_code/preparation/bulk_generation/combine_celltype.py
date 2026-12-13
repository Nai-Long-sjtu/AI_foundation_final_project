"""Apply donor-level cell-type merge rules to the CELLxGENE export."""

from final_code.paths import FINAL_CODE, PROJECT

import argparse
from pathlib import Path
import re
import shutil
import stat
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from final_code.preparation.bulk_generation.generate_singleCell_marker_umap import FILENAMES, select_markers
from final_code.preparation.bulk_generation.single_cell import TARGET_SUM


SOURCE_ROOT = (PROJECT / "CELLxGENE")
RULES_FILE = FINAL_CODE / "preparation" / "merge_rules.txt"
OUTPUT_ROOT = (PROJECT / "combined_CELLxGENE")
ERYTHROCYTE_FILTER_DONORS = {"TSP1", "TSP2", "TSP7", "TSP10", "TSP14", "TSP21"}

SAMPLE_HEADER = re.compile(r"([A-Za-z0-9_]+) (TSP[0-9]+)")
MERGE_RULE = re.compile(r"([A-Za-z0-9_]+)\s*=\s*\{([^{}]+)\}")
TYPE_NAME = re.compile(r"[A-Za-z0-9_]+")


def read_rules(path):
    samples = {}
    sample = None
    for line_number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        header = SAMPLE_HEADER.fullmatch(line)
        if header:
            sample = header.groups()
            if sample in samples:
                raise ValueError(f"Duplicate sample on line {line_number}: {sample}")
            samples[sample] = {}
            continue
        rule = MERGE_RULE.fullmatch(line)
        if sample is None or rule is None:
            raise ValueError(f"Invalid merge rule on line {line_number}: {line}")
        target, members = rule.groups()
        members = tuple(name.strip() for name in members.split(","))
        if (target in samples[sample] or len(members) < 2 or len(set(members)) != len(members)
                or any(not TYPE_NAME.fullmatch(name) for name in members)):
            raise ValueError(f"Invalid group on line {line_number}: {line}")
        samples[sample][target] = members
    return samples


def prepare_sample(source, groups):
    missing = [name for name in sorted(FILENAMES) if not (source / name).is_file()]
    if missing:
        raise ValueError(f"Missing inputs in {source}: {missing}")
    labels = pd.read_csv(source / "singleCellLabels.txt", sep="\t", dtype=str, keep_default_na=False)
    if list(labels.columns) != ["value"] or labels.empty or (labels["value"] == "").any():
        raise ValueError(f"Invalid cell labels: {source}")
    labels = labels["value"]
    with (source / "singleCellExpr.txt").open("rb") as stream:
        if stream.readline().count(b"\t") + 1 != len(labels):
            raise ValueError(f"Expression column count does not match labels: {source}")
    keep = None
    if source.parent.name == "Blood" and source.name in ERYTHROCYTE_FILTER_DONORS:
        keep = np.flatnonzero(labels.ne("erythrocyte").to_numpy())
        labels = labels.iloc[keep]
    counts = labels.value_counts()
    mapping = {}
    for target, members in groups.items():
        for name in members:
            if name not in counts.index or name in mapping:
                raise ValueError(f"Unknown or repeated source label {name!r}: {source}")
            mapping[name] = target
    collision = set(groups) & (set(counts.index) - mapping.keys())
    if collision:
        raise ValueError(f"Merge targets conflict with untouched types {collision}: {source}")
    return labels, counts, mapping, keep


def write_annotations(source, output, labels, counts, mapping):
    original = pd.read_csv(source / "cellTypeExpr.txt", sep="\t", index_col=0)
    if not original.index.is_unique or not set(counts.index) <= set(original.columns):
        raise ValueError(f"Reference profile labels or genes do not match: {source}")
    original = original.loc[:, original.columns.isin(counts.index)]
    new_labels = labels.replace(mapping)
    profiles = {}
    for target in sorted(new_labels.unique()):
        members = [name for name in original.columns if mapping.get(name, name) == target]
        weights = counts.loc[members].to_numpy()
        profiles[target] = np.average(original[members].to_numpy(), axis=1, weights=weights)
    reference = pd.DataFrame(profiles, index=original.index)
    values = reference.to_numpy()
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError(f"Invalid merged expression: {source}")
    np.testing.assert_allclose(reference.sum(axis=0), TARGET_SUM, atol=2e-6, rtol=0)
    np.testing.assert_allclose(
        reference.to_numpy() @ new_labels.value_counts().loc[reference.columns].to_numpy(),
        original.to_numpy() @ counts.loc[original.columns].to_numpy(),
        atol=1e-7, rtol=1e-12,
    )

    write_reference_files(output, new_labels, reference)
    return len(counts), len(reference.columns), len(new_labels)


def write_reference_files(output, labels, reference):
    """Write labels, cell-type means and all marker tables."""
    selected = select_markers(reference.to_numpy())
    marker_rows = [row for rows in selected for row in rows]
    marker_genes = reference.index[marker_rows]
    markers = pd.DataFrame(
        [(name, reference.index[row]) for name, rows in zip(reference.columns, selected) for row in rows],
        columns=["cell_type", "gene"],
    )
    output.mkdir(parents=True)
    labels.to_csv(output / "singleCellLabels.txt", sep="\t", index=False)
    markers.to_csv(output / "markers.txt", sep="\t", index=False)
    pd.DataFrame({"value": marker_genes}).to_csv(output / "sigGenes.txt", sep="\t", index=False)
    reference.to_csv(output / "cellTypeExpr.txt", sep="\t", index_label=False, float_format="%.12g")
    reference.iloc[sorted(marker_rows)].to_csv(output / "signature.txt", sep="\t", float_format="%.12g")


def write_sample(source, output, labels, counts, mapping, keep):
    totals = write_annotations(source, output, labels, counts, mapping)
    source_matrix = source / "singleCellExpr.txt"
    output_matrix = output / source_matrix.name
    if keep is None:
        shutil.copyfile(source_matrix, output_matrix)
        if output_matrix.stat().st_size != source_matrix.stat().st_size:
            raise IOError(f"Copied expression file has the wrong size: {output_matrix}")
    else:
        with source_matrix.open("rb") as source_stream, output_matrix.open("wb") as output_stream:
            barcodes = source_stream.readline().rstrip(b"\r\n").split(b"\t")
            output_stream.write(b"\t".join(barcodes[i] for i in keep) + b"\n")
            columns = keep + 1
            for line in source_stream:
                fields = line.rstrip(b"\r\n").split(b"\t")
                output_stream.write(b"\t".join([fields[0], *(fields[i] for i in columns)]) + b"\n")
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE_ROOT)
    parser.add_argument("--rules", type=Path, default=RULES_FILE)
    parser.add_argument("--output", type=Path, default=OUTPUT_ROOT)
    args = parser.parse_args()
    if not args.rules.is_file():
        parser.error(f"Merge rules file not found: {args.rules}")
    output = args.output
    if output.exists() and (
        not output.is_dir()
        or (getattr(output.lstat(), "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)
        or any(output.iterdir())
    ):
        raise FileExistsError(f"Output is not an empty ordinary directory: {output}")
    rules = read_rules(args.rules)
    samples = {
        (tissue.name, donor.name): donor
        for tissue in args.source.iterdir() if tissue.is_dir()
        for donor in tissue.iterdir() if donor.is_dir()
    }
    if not samples or rules.keys() - samples.keys():
        raise ValueError(f"Source samples missing: {sorted(rules.keys() - samples.keys())}")
    samples = {key: samples[key] for key in rules}
    required = sum(
        (source / name).stat().st_size
        for source in samples.values() for name in FILENAMES
    )
    free = shutil.disk_usage(output.parent).free
    if free < required:
        raise OSError(f"Need about {required:,} bytes to copy dataset. Available: {free:,} bytes.")
    print(f"Copying {len(samples)} samples, about {required / 1e9:.1f} GB", flush=True)

    totals = np.zeros(3, dtype=np.int64)
    with TemporaryDirectory(prefix=f".{output.name}_", dir=output.parent) as temporary:
        stage = Path(temporary)
        for index, (key, source) in enumerate(sorted(samples.items()), 1):
            labels, counts, mapping, keep = prepare_sample(source, rules[key])
            before, after, cells = write_sample(source, stage.joinpath(*key), labels, counts, mapping, keep)
            totals += (before, after, cells)
            print(f"{index}/{len(samples)} {'/'.join(key)}: {before} -> {after} types, {cells:,} cells", flush=True)
        if output.is_dir():
            output.rmdir()
        stage.rename(output)
    print(f"Saved {output}: {totals[0]:,} -> {totals[1]:,} types across samples, {totals[2]:,} cells")


if __name__ == "__main__":
    main()
