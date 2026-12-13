"""Recover the designed availability of references in each test scenario."""
from final_code.paths import PROJECT

from pathlib import Path
import json

import pandas as pd

HERE = Path(__file__).resolve().parent
CASES = HERE.parent / 'cases.tsv'

def main():
    samples = PROJECT / 'train_sample'
    records = json.loads((samples / 'manifest.json').read_text(encoding='utf-8'))['records']
    by_path = {r['path']: r for r in records}
    rows = []
    for i, case in enumerate(pd.read_csv(CASES, sep='\t').to_dict('records'), 1):
        record = by_path[Path(case['folder']).relative_to(samples).as_posix()]
        reference = record['reference_types']
        allowed = [name for name in reference if name in record['bulk_types']]
        missing = sorted(set(record['bulk_types']) - set(allowed))
        excess = sorted(set(reference) - set(allowed))
        assert len(missing) == int(case['scene'] in ('masked','cross_donor_unknown'))
        assert len(allowed) + len(missing) == case['rank']
        marker = PROJECT / 'combined_CELLxGENE' / record['tissue'] / record['reference_donor'] / 'markers.txt'
        assert marker.is_file()
        rows.append({**case, 'number': i, 'unknown': len(missing), 'allowed': '|'.join(allowed),
                     'missing': '|'.join(missing), 'extra_reference': '|'.join(excess),
                     'marker': marker.as_posix()})
    pd.DataFrame(rows).to_csv(HERE / 'cases.tsv', sep='\t', index=False)

if __name__ == '__main__':
    main()
