"""Estimate MuSiC's variance input from groups of disjoint reference cells."""
from collections import defaultdict
import argparse
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
from final_code.deconvolution.models.cell_data import H5AD, fixed_counts

MAX_GROUPS = 5
CELLS_PER_GROUP = 24
SEED = 42


def main(directory=HERE):
    cases = pd.read_csv(directory / 'cases.tsv', sep='\t')
    grouped = defaultdict(list)
    for case in cases.itertuples():
        grouped[Path(case.marker).parent].append(case)
    output = directory / 'music_variance'
    output.mkdir(exist_ok=True)
    audit = []
    with h5py.File(H5AD, 'r') as atlas:
        barcodes = {label: row for row, label in enumerate(atlas['obs/_index'].asstr()[:])}
        gene_rows = {gene: idx for idx, gene in enumerate(atlas['raw/var/_index'].asstr()[:])}
        counts = atlas['raw/X']
        offsets = counts['indptr'][:]
        for source, samples in grouped.items():
            labels = pd.read_csv(source / 'singleCellLabels.txt', sep='\t', dtype=str)['value'].to_numpy()
            with (source / 'singleCellExpr.txt').open(encoding='utf-8-sig') as file:
                columns = [col.strip('"') for col in file.readline().strip().split('\t')]
            if columns[0].lower() in {'', 'gene', 'gene_id'}:
                columns.pop(0)
            assert len(columns) == len(labels)
            wanted = set().union(*(s.allowed.split('|') for s in samples))
            axes = {s.id: pd.read_csv(s.bulk, sep='\t', usecols=['gene'])['gene'].tolist() for s in samples}
            gene_union = sorted({gene_rows[g] for genes in axes.values() for g in genes})
            gene_array = np.asarray(gene_union)
            index = {row: i for i, row in enumerate(gene_union)}
            rng = np.random.default_rng(SEED)
            groups = {}
            for label in np.unique(labels):
                perm = rng.permutation(np.flatnonzero(labels == label))
                if label not in wanted:
                    continue
                held_out = perm[:len(perm)//2]
                if len(held_out) < 2:
                    raise ValueError(f'Need two disjoint reference cells for {source}/{label}')
                selected = held_out[:MAX_GROUPS*CELLS_PER_GROUP]
                parts = np.array_split(selected, min(MAX_GROUPS, len(selected)))
                profiles = []
                for part in parts:
                    pooled = np.zeros(len(gene_union))
                    for cell in sorted(barcodes[columns[j]] for j in part):
                        lo, hi = offsets[cell:cell+2]
                        idx = counts['indices'][lo:hi]
                        val = fixed_counts(counts['data'][lo:hi])
                        target = np.searchsorted(gene_array, idx).clip(max=len(gene_array)-1)
                        keep = gene_array[target] == idx
                        pooled[target[keep]] += val[keep]
                    profiles.append(pooled)
                groups[label] = np.stack(profiles)
                audit.append(dict(donor=source.name,tissue=source.parent.name,cell_type=label,
                                  held_out=len(held_out),used=len(selected),groups=len(parts)))
            for case in samples:
                genes = axes[case.id]
                rows = [index[gene_rows[g]] for g in genes]
                stats = {}
                for label in case.allowed.split('|'):
                    sampled = groups[label][:, rows]
                    totals = sampled.sum(1)
                    if np.count_nonzero(totals) < 2:
                        raise ValueError(f'Insufficient detected marker groups {case.id}/{label}')
                    frequencies = sampled[totals>0] / totals[totals>0,None]
                    stats[label] = frequencies.var(axis=0, ddof=1)
                pd.DataFrame(stats, index=genes).to_csv(output/f'{case.id}.tsv',sep='\t',index_label='gene')
            print(source.parent.name, source.name, len(samples), flush=True)
    pd.DataFrame(audit).to_csv(output/'audit.csv',index=False)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=HERE)
    main(parser.parse_args().directory)
