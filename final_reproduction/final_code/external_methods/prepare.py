"""Prepare cases for the four scenarios of the balanced donor test split."""
from final_code.paths import PROJECT

from pathlib import Path
import argparse
import json

import pandas as pd

ROOT = Path(__file__).resolve().parent
MANIFEST = PROJECT / 'train_sample' / 'manifest.json'
from final_code.preparation.balanced_split import OUTPUT as DATA


def table(path):
    return pd.read_csv(path, sep='\t',index_col=0)


def build_cases(dataset=DATA):
    test = json.loads((dataset / "split_records.json").read_text(encoding="utf-8"))["Test"]
    records = []
    for i, case in enumerate(test, 1):
        folder = (dataset / "Test" / f"T{i:03d}").resolve()
        bulk = folder / "bulk.txt"
        pairs = table(folder / "pairingMatrix.txt")
        x = table(bulk)
        allowed = [name for name in case["reference_types"] if name in case["bulk_types"]]
        missing = sorted(set(case["bulk_types"]) - set(allowed))
        assert x.shape == (800,100) and x.min().min() >= 0
        assert (pairs.sum(axis=0) <= 1).all() and (pairs.sum(axis=1) <= 1).all()
        assert len(allowed) == int(pairs.to_numpy().sum())
        records.append(dict(id=f'T{i:03d}', number=i, original_id=f'T{i:03d}',
                            scene=case['scenario'], replicate=case["replicate"], rank=len(pairs),
                            known=len(allowed), folder=folder.relative_to(PROJECT).as_posix(), bulk=bulk.relative_to(PROJECT).as_posix(),
                            unknown=len(missing), allowed="|".join(allowed), missing="|".join(missing),
                            tissue=case["tissue"], reference_donor=case["reference_donor"],
                            iteration_limit=case["nmf"]["iteration_limit"],
                            marker=(Path("assets/markers") / case["tissue"] /
                                    case["reference_donor"] / "markers.txt").as_posix()))
    return pd.DataFrame(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=ROOT / "cases.tsv")
    args = parser.parse_args()
    frame = build_cases(args.dataset)
    print(frame.groupby(["scene", "replicate"]).size())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output, sep="\t", index=False)
