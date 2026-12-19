"""Score added methods, preserving native labels for supplied references."""

import argparse
import json
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import OptimizeWarning, linear_sum_assignment, linprog
from scipy.sparse import csc_matrix, eye, hstack, vstack
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
OUTPUT = HERE.parent / 'results'
FULL_REFERENCE = {'MuSiC', 'BayesPrism', 'DWLS'}
LABELED = FULL_REFERENCE | {'SECRET', 'EPIC', 'ARTdeConv'}
from final_code.external_methods.evaluate import matrix


def lad(X, H):
    """Solve SECRET's nonnegative gene expression LAD regressions."""
    n = H.shape[1]
    A = csc_matrix(H.T)
    I = eye(n, format='csc')
    constraints = vstack((hstack((A, -I)), hstack((-A, -I))), format='csc')
    objective = np.r_[np.zeros(len(H)), np.ones(n)]
    expression = []
    for gene in X:
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', category=OptimizeWarning, message='Unrecognized options.*')
            result = linprog(objective, A_ub=constraints, b_ub=np.r_[gene, -gene],
                             bounds=(0, None), method='highs', options={'threads': 1})
        if not result.success:
            raise ValueError(result.message)
        expression.append(result.x[:len(H)])
    return np.stack(expression)


def score_case(case, name, directory=HERE):
    folder = Path(case.folder)
    prefix = directory / 'raw' / name
    X = matrix(case.bulk)
    truth = matrix(folder / 'trueExpr.txt').loc[X.index]
    ratios = matrix(folder / 'trueRatio.txt').loc[:, X.columns]
    W, H = [np.loadtxt(prefix / f'{case.id}_{key}.tsv') for key in 'WH']
    assert W.shape == (800, case.rank) and H.shape == (case.rank, 100)
    assert (H >= -1e-7).all() and np.allclose(H.sum(0), 1)
    if name in LABELED:
        labels = case.allowed.split('|')
        if case.unknown:
            labels.append(case.missing)
        if name == 'SECRET':
            cached = prefix / f'{case.id}_lad.npy'
            if cached.is_file():
                W = np.load(cached)
            else:
                W = lad(X.to_numpy(), H)
                np.save(cached, W)
    else:
        nmf = matrix(folder / 'nmfExpr.txt').loc[X.index]
        ref_order = matrix(folder / 'truthPairingMatrix.txt').loc[nmf.columns].idxmax(axis=1)
        labels = ref_order.iloc[linear_sum_assignment(cdist(W.T, nmf.to_numpy().T))[1]].tolist()
    available = np.isfinite(W).all(axis=0)
    if name in FULL_REFERENCE | {'EPIC'}:
        assert np.count_nonzero(~available) == case.unknown
    else:
        assert available.all()
    if name in FULL_REFERENCE and case.unknown:
        assert not available[-1] and np.count_nonzero(H[-1]) == 0
    if name in {'MuSiC','DWLS','EPIC'}:
        reference = matrix(folder / 'referenceExpr.txt').loc[X.index, np.array(labels)[available]]
        np.testing.assert_allclose(W[:, available], reference.to_numpy(), rtol=1e-10, atol=1e-10)
    assert (W[:, available] >= -1e-6).all()
    p = 100 * np.abs(H - ratios.loc[labels].to_numpy()).mean(axis=0)
    e = np.abs(W[:, available] - truth.loc[:, np.array(labels)[available]].to_numpy()).mean(axis=0)
    unknown = (100 * np.abs(H[labels.index(case.missing)] - ratios.loc[case.missing].to_numpy()).mean()
               if case.unknown else np.nan)
    return p, e, unknown


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('methods', nargs='*', default=['MuSiC', 'DWLS', 'BayesPrism', 'SECRET', 'EPIC'])
    args = parser.parse_args()
    cases = pd.read_csv(HERE / 'cases.tsv', sep='\t')
    mae = {scene: {} for scene in cases.scene.unique()}
    rows = []
    for name in args.methods:
        for case in cases.itertuples():
            if name == 'ARTdeConv' and not case.unknown:
                continue
            try:
                p, e, u = score_case(case, name)
            except (OSError, ValueError, AssertionError) as error:
                rows.append(dict(method=name, batch=case.id, scene=case.scene, error=str(error) or 'Invalid output'))
                continue
            obs = mae[case.scene].setdefault(name, [[], []])
            obs[0].extend(p.tolist())
            obs[1].extend(e.tolist())
            rows.append(dict(method=name, batch=case.id, scene=case.scene, error='',
                             proportion_mae_pp=p.mean(), expression_mae=e.mean(), profiles=len(e),
                             unknown_mae_pp=u))
        print('Scored', name, flush=True)
    F = pd.DataFrame(rows)
    F.to_csv(HERE / 'by_batch.csv', index=False, encoding='utf-8-sig')
    failed = F[F.error.ne('')]
    if not failed.empty:
        raise RuntimeError(f"Scoring failed for {len(failed)} runs. See {HERE / 'by_batch.csv'}.")
    good = F[F.error.eq('')]
    summary = pd.concat([good, good.assign(scene='overall')]).groupby(['method','scene']).agg(
        batches=('batch','size'), profiles=('profiles','sum'), ratio_mae_pp=('proportion_mae_pp','mean'),
        expression_mae=('expression_mae','mean'), unknown_mae_pp=('unknown_mae_pp','mean'))
    print(summary.round(4).to_string())
    summary.to_csv(HERE / 'summary.csv', encoding='utf-8-sig')
    (HERE / 'benchmark_mae.json').write_text(json.dumps(mae, allow_nan=False), encoding='utf-8')


if __name__=='__main__':
    with threadpool_limits(1):
        main()
