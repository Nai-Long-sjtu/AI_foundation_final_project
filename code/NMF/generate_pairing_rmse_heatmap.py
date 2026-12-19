"""Draw expression RMSE heatmaps from single-cell data or saved NMF profiles."""

import argparse
from base64 import b64decode, b64encode
from io import BytesIO
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from time import perf_counter
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from NMF import nmf
from NMF.pair_celltype import order_for_display
from bulk_generation.generate_bulk import bulk_and_reference, read_marker_inputs, sampling_weights


PROJECT = Path(__file__).resolve().parents[2]
SOURCE = Path(r"D:\course_project\combined_CELLxGENE")
OUTPUT = Path(r"D:\course_project\combined_NMF_RMSE")
LOCAL_SOURCE = PROJECT / "combined_CELLxGENE"
LOCAL_OUTPUT = PROJECT / "outputs" / "combined_NMF_RMSE"
TRAIN_SAMPLES = PROJECT / "train_sample"
SEED = 42
MAX_ITERATIONS = 8000
RETRY_ITERATIONS = 24000


def draw(donor, record, *, decimals=1):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    k = record["k"]
    n_types = len(record["types"])
    values = np.array(record["rmse"])
    vmin, vmax = float(values.min()), float(values.max())
    if vmin == vmax:
        vmax += max(0.01, abs(vmin) * 0.01)
    fig, ax = plt.subplots(figsize=(max(6, 0.54*n_types + 1.4), max(4, 0.43*k + 2.4)), layout="constrained")
    view = ax.imshow(values, cmap="Blues", vmin=vmin, vmax=vmax, interpolation="none")
    ax.set_title(donor.replace("_", " "), fontsize=12, fontweight="bold")
    ax.set_xticks(range(n_types), [t.replace("_", " ") for t in record["types"]],
                  rotation=52, ha="right", rotation_mode="anchor", fontsize=8)
    ax.set_yticks(range(k), record.get("component_labels", range(1, k+1)), fontsize=8)
    ax.set_ylabel("NMF component")
    if "x_label" in record:
        ax.set_xlabel(record["x_label"])
    ax.tick_params(length=0)
    for (i, j), value in np.ndenumerate(values):
        ax.text(j, i, f"{value:.{decimals}f}", fontsize=7.5, ha="center", va="center",
                color="white" if view.norm(value) > 0.65 else "#172333")
    for i, j in record["match"]:
        ax.add_patch(Rectangle((j-.47, i-.47), .94, .94, fill=False, edgecolor="#d5672e", linewidth=1.4))
    bar = fig.colorbar(view, ax=ax, fraction=.045, pad=.035)
    bar.set_ticks(np.linspace(vmin, vmax, 5))
    bar.set_label("RMSE (mean counts per cell)", fontsize=9)
    with BytesIO() as buffer:
        fig.savefig(buffer, dpi=135, format="png", facecolor="white")
        encoded = b64encode(buffer.getvalue()).decode("ascii")
    plt.close(fig)
    return encoded


def compute_rmse(donor):
    names, groups, marker_genes = read_marker_inputs(donor)
    rank = len(names)
    weights = sampling_weights(groups, rank)
    bulk, truth = bulk_and_reference(donor / "singleCellExpr.txt", marker_genes, weights)
    marker_bulk = np.ascontiguousarray(bulk.T)
    if np.count_nonzero(np.any(marker_bulk > 0, axis=0)) < rank or np.any(marker_bulk.sum(axis=1) == 0):
        raise ValueError("Not enough expressed marker genes or empty pseudo-bulk.")
    for iteration_limit in (MAX_ITERATIONS, RETRY_ITERATIONS):
        nmf.NMF_MAX_ITER = iteration_limit
        with warnings.catch_warnings(record=True) as notices:
            warnings.simplefilter("always", ConvergenceWarning)
            _, predicted = nmf.fit_components(marker_bulk, rank)
        converged = not any(issubclass(note.category, ConvergenceWarning) for note in notices)
        if converged:
            break

    error = np.sqrt(np.square(predicted[:, :, None] - truth[:, None, :]).mean(axis=0))
    scale = np.sqrt(np.square(truth).mean(axis=0))
    if error.shape != (rank, rank) or not np.isfinite(error).all() or np.any(scale <= 0):
        raise ValueError("Invalid square RMSE matrix or empty reference profile.")
    record = dict(k=rank, types=names.tolist(), rmse=error)
    return record, scale, len(marker_genes), converged


def make_plot(donor):
    record, scale, marker_count, converged = compute_rmse(donor)
    rank = record["k"]
    record["match"] = np.column_stack(linear_sum_assignment(record["rmse"] / scale))
    title = f"{donor.parent.name} / {donor.name}\nFixed k={rank}  |  RMSE on {marker_count:,} markers"
    if not converged:
        title += "  |  Iteration limit"
    return b64decode(draw(title, record, decimals=2)), rank, marker_count, converged


def read_saved_rmse(case_dir):
    profiles = pd.read_csv(case_dir / "nmfExpr.txt", sep="\t", index_col=0)
    references = pd.read_csv(case_dir / "referenceExpr.txt", sep="\t", index_col=0)
    pairing = pd.read_csv(case_dir / "pairingMatrix.txt", sep="\t", index_col=0)
    if profiles.empty or references.empty or not profiles.index.is_unique or not references.index.is_unique:
        raise ValueError("Expected nonempty expression profiles with unique gene IDs.")
    if not profiles.index.isin(references.index).all():
        raise ValueError("Reference profiles are missing genes found in nmfExpr.txt.")
    if (not pairing.index.is_unique or set(pairing.index) != set(profiles.columns)
            or set(pairing.columns) != set(references.columns)):
        raise ValueError("pairingMatrix.txt labels do not match the saved expression profiles.")

    reference_values = references.loc[profiles.index].to_numpy(dtype=float)
    profile_values = profiles.to_numpy(dtype=float)
    rmse = cdist(profile_values.T, reference_values.T) / np.sqrt(len(profiles))
    if not np.isfinite(rmse).all():
        raise ValueError("Saved expression profiles yield non-finite RMSE values.")
    pairs = pairing.loc[profiles.columns, references.columns].to_numpy()
    if not np.isin(pairs, [0, 1]).all() or np.any(pairs.sum(axis=0) > 1) or np.any(pairs.sum(axis=1) > 1):
        raise ValueError("Expected binary, one-to-one matches in pairingMatrix.txt.")

    accepted = [(row, col, None) for row, col in np.argwhere(pairs)]
    record = order_for_display(dict(types=references.columns.tolist(), rmse=rmse), accepted)
    record["component_labels"] = [profiles.columns[row - 1] for row in record["component_labels"]]
    record["x_label"] = "Reference cell type"
    return record, len(profiles)


def write_png(output, png):
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, suffix=".tmp", delete=False) as stream:
        staged = Path(stream.name)
        stream.write(png)
    try:
        staged.replace(output)
    finally:
        staged.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument(
        "--source", type=Path, default=SOURCE if SOURCE.is_dir() else LOCAL_SOURCE,
        help="Root containing tissue/donor/singleCellExpr.txt (default: %(default)s).",
    )
    inputs.add_argument(
        "--case-dir", type=Path,
        help="Case folder containing nmfExpr.txt, referenceExpr.txt, and pairingMatrix.txt.",
    )
    parser.add_argument("--sample", action="append", help="Run only the named tissue/donor.")
    parser.add_argument(
        "--output", type=Path,
        help=f"Directory for generated heatmaps (default: {LOCAL_OUTPUT}, or {OUTPUT} for {SOURCE}).",
    )
    args = parser.parse_args()
    if args.case_dir is not None:
        if args.sample:
            parser.error("--sample applies to single-cell inputs. Select one saved case with --case-dir.")
        case = args.case_dir.resolve()
        try:
            record, gene_count = read_saved_rmse(case)
            relative = case.relative_to(TRAIN_SAMPLES) if case.is_relative_to(TRAIN_SAMPLES) else Path(case.name)
            output = (args.output or LOCAL_OUTPUT) / relative.with_suffix(".png")
            rows, columns = record["rmse"].shape
            label = " / ".join(relative.parts)
            title = f"{label}\n{rows} × {columns}  |  RMSE on {gene_count:,} genes"
            write_png(output, b64decode(draw(title, record, decimals=2)))
        except (ValueError, OSError) as error:
            parser.error(str(error))
        print(f"{rows} x {columns}, {gene_count:,} genes, {len(record['match'])} matches: {output}")
        return 0

    source = args.source.resolve()
    output_root = args.output if args.output is not None else (
        OUTPUT if source == SOURCE else LOCAL_OUTPUT
    )
    donors = [path.parent for path in source.glob("*/*/singleCellExpr.txt") if path.is_file()]
    if not donors:
        parser.error(f"No donor data in {source}. Set --source to a directory containing "
                     "tissue/donor/singleCellExpr.txt.")
    keys = {f"{donor.parent.name}/{donor.name}": donor for donor in donors}
    if args.sample:
        unknown = [key for key in args.sample if key not in keys]
        if unknown:
            parser.error(f"Unknown --sample: {', '.join(unknown)}. Use tissue/donor names under {source}.")
        donors = [keys[key] for key in args.sample]
    donors.sort(key=lambda p: ((p / "singleCellExpr.txt").stat().st_size, p))
    nmf.SEED = SEED
    failures = []
    with threadpool_limits(limits=2):
        for i, donor in enumerate(donors, 1):
            key = f"{donor.parent.name}/{donor.name}"
            output = output_root / donor.parent.name / f"{donor.name}.png"
            if output.is_file() and not args.sample:
                continue
            start = perf_counter()
            try:
                png, rank, markers, converged = make_plot(donor)
                write_png(output, png)
                print(f"{i}/{len(donors)} {key}: {rank} x {rank}, {markers} markers, "
                      f"converged={converged}, {perf_counter()-start:.1f}s",
                      flush=True)
            except (ValueError, RuntimeError, OSError, np.linalg.LinAlgError) as error:
                failures.append(key)
                print(f"FAILED {key}: {error}", flush=True)
    print(f"Failed samples: {failures}", flush=True)
    return bool(failures)


if __name__ == "__main__":
    raise SystemExit(main())
