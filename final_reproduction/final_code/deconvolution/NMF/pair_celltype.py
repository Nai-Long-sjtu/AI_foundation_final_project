"""Pair NMF components to cell-type references by row and column RMSE minima."""

from final_code.paths import PROJECT

import argparse
from base64 import b64decode
from pathlib import Path
import sys
from time import perf_counter

import numpy as np


SOURCE = (PROJECT / "combined_CELLxGENE")
OUTPUT = (PROJECT / "combined_NMF_RMSE_paired")


def pair_rmse(matrix):
    """Return (row, column, is_dual_minimum) pairs, leaving other entries unmatched."""
    values = np.asarray(matrix, dtype=float)
    if values.ndim != 2 or not values.size or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("RMSE must be a nonempty, finite, nonnegative matrix.")

    row_minima = values == values.min(axis=1, keepdims=True)
    col_minima = values == values.min(axis=0, keepdims=True)
    pairs = []
    used_rows, used_cols = set(), set()
    for is_dual, candidates in ((True, row_minima & col_minima), (False, row_minima ^ col_minima)):
        eligible = sorted(map(tuple, np.argwhere(candidates)), key=lambda pos: (values[pos], *pos))
        for row, col in eligible:
            if row not in used_rows and col not in used_cols:
                pairs.append((int(row), int(col), is_dual))
                used_rows.add(row)
                used_cols.add(col)
    return pairs


def order_for_display(record, pairs):
    """Place accepted pairs on the diagonal, followed by the unpaired rows and columns."""
    values = record["rmse"]
    by_reference = sorted(pairs, key=lambda item: item[1])
    rows = [row for row, _, _ in by_reference]
    cols = [col for _, col, _ in by_reference]
    matched_rows, matched_cols = set(rows), set(cols)
    rows.extend(row for row in range(values.shape[0]) if row not in matched_rows)
    cols.extend(col for col in range(values.shape[1]) if col not in matched_cols)
    return dict(
        k=len(rows),
        types=[record["types"][col] for col in cols],
        rmse=values[np.ix_(rows, cols)],
        component_labels=[row + 1 for row in rows],
        match=[(index, index) for index in range(len(pairs))],
    )


def main():
    from final_code.deconvolution.NMF import nmf
    from final_code.deconvolution.NMF.generate_pairing_rmse_heatmap import SEED, compute_rmse, draw, write_png
    from threadpoolctl import threadpool_limits

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", action="append", help="Run only the named tissue/donor.")
    args = parser.parse_args()
    donors = sorted(path.parent for path in SOURCE.glob("*/*/singleCellExpr.txt"))
    if args.sample:
        indexed = {f"{p.parent.name}/{p.name}": p for p in donors}
        if any(key not in indexed for key in args.sample):
            parser.error("An unknown sample was requested.")
        donors = [indexed[key] for key in args.sample]
    if not donors:
        parser.error(f"No donor data in {SOURCE}")
    donors.sort(key=lambda path: (path / "singleCellExpr.txt").stat().st_size)
    nmf.SEED = SEED
    failures = []
    with threadpool_limits(limits=2):
        for index, donor in enumerate(donors, 1):
            key = f"{donor.parent.name}/{donor.name}"
            image = OUTPUT / donor.parent.name / f"{donor.name}.png"
            if image.is_file() and not args.sample:
                continue
            start = perf_counter()
            try:
                record, _, marker_count, converged = compute_rmse(donor)
                pairs = pair_rmse(record["rmse"])
                dual = sum(is_dual for _, _, is_dual in pairs)
                single = len(pairs) - dual
                unmatched = record["k"] - len(pairs)
                plotted = order_for_display(record, pairs)
                title = f"{key}\n{len(pairs)}/{record['k']} paired  |  RMSE on {marker_count} markers"
                if not converged:
                    title += "  |  Iteration limit"
                write_png(image, b64decode(draw(title, plotted, decimals=2)))
                print(f"{index}/{len(donors)} {key}: k={record['k']}, dual={dual}, single={single}, "
                      f"unmatched={unmatched}, converged={converged}, {perf_counter() - start:.1f}s", flush=True)
            except (ValueError, RuntimeError, OSError, np.linalg.LinAlgError) as error:
                failures.append(key)
                print(f"FAILED {key}: {error}", flush=True)
    print(f"Failed samples: {failures}", flush=True)
    return bool(failures)


if __name__ == "__main__":
    raise SystemExit(main())
