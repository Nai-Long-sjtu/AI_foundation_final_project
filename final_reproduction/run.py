"""Run the complete experiment from the included donor-balanced source data."""

import argparse
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent


def command(environment, executable):
    if executable:
        return [str(Path(executable).resolve())]
    return ["conda", "run", "--no-capture-output", "-n", f"course-{environment}", "python"]


def rscript_path(explicit):
    if explicit:
        return str(Path(explicit).resolve())
    output = subprocess.check_output(["conda", "run", "-n", "course-r", "Rscript", "--vanilla",
                                      "-e", "cat(Sys.which('Rscript'))"], text=True)
    return output.strip().splitlines()[-1]


def call(interpreter, module, *args, env=None):
    subprocess.run([*interpreter, "-B", "-u", "-m", module, *args], cwd=ROOT, env=env, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("all", "prepare", "train", "numerical", "figures"), nargs="?", default="all")
    parser.add_argument("--foundation-python")
    parser.add_argument("--deconv-python")
    parser.add_argument("--rscript")
    args = parser.parse_args()
    foundation = command("foundation", args.foundation_python)
    deconv = command("deconv", args.deconv_python)
    env = os.environ.copy()
    if args.stage in ("all", "numerical"):
        env["COURSE_RSCRIPT"] = rscript_path(args.rscript)
    if args.stage in ("all", "prepare"):
        call(deconv, "final.prepare_dataset", env=env)
    if args.stage == "all":
        # Both stages are independent; published checkpoints allow safe resumption.
        training = subprocess.Popen([*foundation, "-B", "-u", "-m", "final.train"], cwd=ROOT, env=env)
        numerical = subprocess.Popen([*deconv, "-B", "-u", "-m", "final.numerical"], cwd=ROOT, env=env)
        outcomes = (training.wait(), numerical.wait())
        if outcomes != (0, 0):
            raise RuntimeError(f"Training/evaluation exited with codes {outcomes}; rerun to resume.")
    elif args.stage == "train":
        call(foundation, "final.train", env=env)
    elif args.stage == "numerical":
        call(deconv, "final.numerical", env=env)
    if args.stage in ("all", "figures"):
        call(foundation, "final.figures", env=env)


if __name__ == "__main__":
    main()
