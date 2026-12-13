"""Run the eight published comparator methods on the project test set."""

import argparse
import os
from pathlib import Path
from shutil import which
import subprocess
import sys

from final_code.paths import EXTERNAL_EXPERIMENT, FINAL_CODE, PROJECT


BASE = ("DualSimplex", "CDSeqR", "PREDE")
REFERENCE = ("MuSiC", "DWLS", "BayesPrism", "SECRET", "EPIC")


def run(rscript, r_library, prism_dll, deconv_python):
    directory = FINAL_CODE / "external_methods"
    executable = which(rscript)
    if executable is None:
        raise FileNotFoundError(f"Rscript executable not found: {rscript}")
    binary = Path(executable).resolve()
    runtime_dirs = [binary.parent]
    runtime_dirs.extend(root / "Library" / "bin" for root in binary.parents
                        if (root / "Library" / "bin").is_dir())
    env = {**os.environ, "R_LIBS_USER": str(r_library.resolve()), "COURSE_PRISM_DLL": str(prism_dll.resolve()),
           "LC_ALL": "C", "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
           "PATH": os.pathsep.join([*(str(path) for path in runtime_dirs), os.environ["PATH"]])}

    def python(module, interpreter=sys.executable):
        subprocess.run([interpreter, "-B", "-m", f"final_code.external_methods.{module}"],
                       cwd=PROJECT, check=True)

    python("prepare")
    python("additional.prepare")
    python("additional.reference_variance", deconv_python)
    for entry, methods in (("run.R", BASE), ("additional/fit.R", REFERENCE)):
        for method in methods:
            subprocess.run([str(binary), "--vanilla", entry, method, "1", "1"],
                           cwd=directory, env=env, check=True)
    python("evaluate")
    python("additional.score")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rscript", default="Rscript")
    parser.add_argument("--r-library", type=Path, default=EXTERNAL_EXPERIMENT / "R-library")
    parser.add_argument("--prism-dll", type=Path,
                        default=EXTERNAL_EXPERIMENT / "additional" / "prism_gibbs.dll")
    parser.add_argument("--deconv-python", default=os.environ.get("COURSE_DECONV_PYTHON", sys.executable))
    args = parser.parse_args()
    run(args.rscript, args.r_library, args.prism_dll, args.deconv_python)
