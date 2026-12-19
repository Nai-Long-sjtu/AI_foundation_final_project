"""Run the published comparator methods required by the balanced-test figures."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
from shutil import copy2

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from final_code.paths import FINAL_CODE, EXTERNAL_EXPERIMENT, PROJECT
from .evaluate import METHODS, matrix, score
from .additional.score import score_case


FULL = ("regular", "cross_donor")
MISSING = ("masked", "cross_donor_unknown")
SCENES = FULL + MISSING
REQUIRED = {
    "Dual Simplex": MISSING, "CDSeqR": MISSING, "PREDE": SCENES,
    "MuSiC": FULL, "BayesPrism": FULL, "DWLS": FULL, "SECRET": SCENES, "EPIC": SCENES,
}


def prepare(directory, cases):
    root = FINAL_CODE / "external_methods"
    additional = directory / "additional"
    additional.mkdir(parents=True, exist_ok=True)
    for relative in ("run.R", "additional/fit.R", "additional/reference_methods.R",
                     "additional/sources/DWLS-HEAD/R/solveOLSInternal.R",
                     "additional/sources/DWLS-HEAD/R/findDampeningConstant.R"):
        target = directory / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        copy2(root / relative, target)
    for method, scenes in REQUIRED.items():
        selected = cases[cases.scene.isin(scenes)]
        selected.to_csv(directory / (method.replace(" ", "_") + ".tsv"), sep="\t", index=False)
    cases[cases.scene.isin(FULL)].to_csv(additional / "cases.tsv", sep="\t", index=False)
    variance_dir = additional / "music_variance"
    variance_dir.mkdir(exist_ok=True)
    for case in cases.loc[cases.scene.isin(FULL), "id"]:
        copy2(PROJECT / "assets/music_variance" / f"{case}.tsv", variance_dir / f"{case}.tsv")


def run_methods(directory, cases, rscript, workers, only=None, *,
                r_library=EXTERNAL_EXPERIMENT / "R-library",
                prism_dll=EXTERNAL_EXPERIMENT / "prism_gibbs.dll"):
    r_home = next(parent for parent in rscript.resolve().parents
                  if (parent / "library").is_dir() and (parent / "etc").is_dir())
    runtime = r_home.parents[1] if r_home.parent.name.lower() == "lib" else r_home
    env = {**os.environ, "R_HOME": str(r_home), "R_LIBS_USER": str(r_library.resolve()),
           "COURSE_PROJECT_ROOT": str(PROJECT),
           "COURSE_PRISM_DLL": str(prism_dll.resolve()),
           "LC_ALL": "C", "LANGUAGE": "en", "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
           "PATH": os.pathsep.join(map(str, (runtime / "Scripts", runtime / "Library/bin",
                                           rscript.parent, os.environ["PATH"])))}

    def compute(method):
        original = method.replace(" ", "") if method in METHODS else method
        entry = "run.R" if method in METHODS else "additional/fit.R"
        root = directory / ("results" if method in METHODS else "additional/raw")
        target = root / METHODS.get(method, method)
        ids = cases.loc[cases.scene.isin(REQUIRED[method]), "id"]
        path = directory / (method.replace(" ", "_") + ".tsv")
        log = directory / (method.replace(" ", "_") + ".log")
        for attempt in range(2):
            absent = [name for name in ids if not (target / f"{name}_W.tsv").exists()
                      or not (target / f"{name}_H.tsv").exists()]
            if not absent:
                break
            with log.open("ab") as stream:
                subprocess.run([str(rscript), "--vanilla", entry, original, "1", "1", "batch", str(path)],
                               cwd=directory, stdout=stream, stderr=subprocess.STDOUT, env=env, check=False)
        absent = [name for name in ids if not (target / f"{name}_W.tsv").exists()
                  or not (target / f"{name}_H.tsv").exists()]
        if absent:
            raise RuntimeError(f"{method}: missing results for {absent}; see {log}")
        print(method, len(ids), "fits complete", flush=True)

    failures = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = {pool.submit(compute, method): method for method in (only or REQUIRED)}
        for job, method in jobs.items():
            try:
                job.result()
            except Exception as error:
                failures.append(f"{method}: {error}")
    if failures:
        raise RuntimeError("\n".join(failures))


def score_methods(directory, cases):
    results = {scene: {} for scene in SCENES}
    unknown = {}
    with threadpool_limits(1):
        for case in cases.itertuples(index=False):
            x = matrix(case.bulk)
            folder = Path(case.folder)
            nmf = matrix(folder / "nmfExpr.txt").loc[x.index]
            pair = matrix(folder / "pairingMatrix.txt").loc[nmf.columns]
            for method, scenes in REQUIRED.items():
                if case.scene not in scenes:
                    continue
                if method in METHODS:
                    p, e, _ = score(case, method, x, nmf, pair, directory / "results")
                    if case.scene == "cross_donor_unknown":
                        with np.load(directory / "results" / METHODS[method] / f"{case.id}.npz") as data:
                            missing = list(data["cell_type"]).index(case.missing)
                            true = matrix(folder / "trueRatio.txt").loc[case.missing, x.columns].to_numpy()
                            q, value = 100 * np.abs(data["proportion"][missing] - true), e[missing]
                elif method == "SECRET" and case.scene in ("regular", "masked"):
                    labels = case.allowed.split("|") + ([case.missing] if case.unknown else [])
                    h = np.loadtxt(directory / "additional/raw/SECRET" / f"{case.id}_H.tsv")
                    true = matrix(folder / "trueRatio.txt").loc[labels, x.columns].to_numpy()
                    p = 100 * np.abs(h - true).mean(axis=0)
                    e = np.empty(0)
                else:
                    p, e, _ = score_case(case, method, directory / "additional")
                    if case.scene == "cross_donor_unknown" and method == "SECRET":
                        h = np.loadtxt(directory / "additional/raw/SECRET" / f"{case.id}_H.tsv")
                        true = matrix(folder / "trueRatio.txt").loc[case.missing, x.columns].to_numpy()
                        q, value = 100 * np.abs(h[-1] - true), e[-1]
                target = results[case.scene].setdefault(method, [[], []])
                target[0].extend(p.tolist())
                target[1].extend(e.tolist())
                if case.scene == "cross_donor_unknown" and method in {*METHODS, "SECRET"}:
                    errors = unknown.setdefault(method, [[], []])
                    errors[0].extend(q.tolist())
                    errors[1].append(float(value))
    (directory / "scores.json").write_text(json.dumps(dict(metrics=results, unknown=unknown), allow_nan=False),
                                          encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("cases", type=Path)
    parser.add_argument("--rscript", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--r-library", type=Path, default=EXTERNAL_EXPERIMENT / "R-library")
    parser.add_argument("--prism-dll", type=Path, default=EXTERNAL_EXPERIMENT / "prism_gibbs.dll")
    parser.add_argument("--fit-only", action="store_true")
    parser.add_argument("--method", choices=tuple(REQUIRED), action="append")
    args = parser.parse_args()
    directory = args.directory.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    cases = pd.read_csv(args.cases, sep="\t", keep_default_na=False)
    if not args.fit_only:
        prepare(directory, cases)
    run_methods(directory, cases, args.rscript, args.workers, only=args.method,
                r_library=args.r_library, prism_dll=args.prism_dll)
    if not args.fit_only:
        score_methods(directory, cases)
