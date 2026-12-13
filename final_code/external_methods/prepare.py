"""Freeze the four noisy evaluation groups, using the same split as the current MAE plots."""
from final_code.paths import PROJECT

from pathlib import Path
from collections import Counter
import json
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
MANIFEST = PROJECT / 'train_sample' / 'manifest.json'
from final_code.preparation.split_dataset import choose_splits


def table(path):
    return pd.read_csv(path, sep='\t',index_col=0)


def main():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    test = choose_splits(manifest["records"])["Test"]
    extra = [r for r in manifest["records"] if r.get("dataset_extension") == "cross_donor_overlap"
             and r["eligible_existing_split"] is None]
    records = []
    for i, case in enumerate([*test, *extra], 1):
        if case["replicate"] != "with_noise":
            continue
        folder = MANIFEST.parent / case["path"]
        bulk = Path(manifest["bulk_root"]) / case["path"] / manifest["bulk_file"]
        pairs = table(folder / "pairingMatrix.txt")
        x = table(bulk)
        assert x.shape == (800,100) and x.min().min() >= 0
        assert (pairs.sum(axis=0) <= 1).all() and (pairs.sum(axis=1) <= 1).all()
        records.append(dict(id=f'T{len(records)+1:03d}', original_id=f'T{i:03d}',
                            scene=case['scenario'], held_out_pair=i>len(test), rank=len(pairs),
                            known=int(pairs.to_numpy().sum()), folder=folder.as_posix(), bulk=bulk.as_posix()))
    counts = Counter(record["scene"] for record in records)
    assert counts == dict(regular=7, masked=7, cross_donor=23, cross_donor_unknown=19)
    frame = pd.DataFrame(records)
    print(frame.groupby(["scene","held_out_pair"]).size())
    frame.to_csv(ROOT/"cases.tsv",sep="\t",index=False)


if __name__ == "__main__":
    main()
