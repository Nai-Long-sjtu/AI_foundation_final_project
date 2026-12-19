"""Run the non-neural benchmarks on the newly prepared test matrices."""

import json
import os
from pathlib import Path
import subprocess
import sys

from final.prepare_dataset import ROOT, DATASET
from final_code.paths import PROJECT
from final_code.external_methods.prepare import build_cases


RESULTS = ROOT / "results/evaluation"


def run():
    RESULTS.mkdir(parents=True, exist_ok=True)
    status = RESULTS / "numerical_status.json"
    cases = RESULTS / "cases.tsv"
    build_cases(DATASET).to_csv(cases, sep="\t", index=False)

    def step(name, module, *args):
        status.write_text(json.dumps(dict(state=name)), encoding="utf-8")
        with (RESULTS / f"{name}.log").open("ab") as log:
            subprocess.run([sys.executable, "-B", "-u", "-m", module, *map(str, args)], cwd=PROJECT,
                           stdout=log, stderr=subprocess.STDOUT, check=True)

    if not (RESULTS / "external_methods/scores.json").is_file():
        rscript = Path(os.environ["COURSE_RSCRIPT"])
        step("external_methods", "final_code.external_methods.balanced_benchmark", RESULTS / "external_methods", cases,
             "--rscript", rscript, "--workers", 2)
    step("solver", "final_code.deconvolution.balanced_numerical_evaluation", "solver", cases, RESULTS / "solver", "--workers", 2)
    step("noise", "final_code.deconvolution.balanced_numerical_evaluation", "noise", cases, RESULTS / "noise", "--workers", 2)
    status.write_text(json.dumps(dict(state="complete")), encoding="utf-8")


if __name__ == "__main__":
    run()
