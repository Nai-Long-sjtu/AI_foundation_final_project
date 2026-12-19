"""Fit known-rank marker NMF and draw one expression RMSE heatmap per donor."""

from final_code.paths import PROJECT

import argparse
from base64 import b64decode, b64encode
from io import BytesIO
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from time import perf_counter
import warnings

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

from final_code.deconvolution.NMF import nmf
from final_code.preparation.bulk_generation.generate_bulk import bulk_and_reference, read_marker_inputs, sampling_weights


SOURCE = (PROJECT / "combined_CELLxGENE")
OUTPUT = (PROJECT / "combined_NMF_RMSE")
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
    parser.add_argument("--sample", action="append", help="Run only the named tissue/donor.")
    parser.add_argument("--output", type=Path, default=OUTPUT, help="Directory for generated heatmaps.")
    args = parser.parse_args()
    donors = sorted(path.parent for path in SOURCE.glob("*/*/singleCellExpr.txt"))
    keys = {f"{donor.parent.name}/{donor.name}": donor for donor in donors}
    if args.sample:
        donors = [keys[key] for key in args.sample]
    if not donors:
        parser.error(f"No donor data in {SOURCE}")
    donors.sort(key=lambda p: (p / "singleCellExpr.txt").stat().st_size)
    nmf.SEED = SEED
    failures = []
    with threadpool_limits(limits=2):
        for i, donor in enumerate(donors, 1):
            key = f"{donor.parent.name}/{donor.name}"
            output = args.output / donor.parent.name / f"{donor.name}.png"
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
