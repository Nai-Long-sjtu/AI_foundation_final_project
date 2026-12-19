"""Evaluate external methods on the frozen noisy test batches. No label fitting on truth."""
from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment, lsq_linear
from scipy.spatial.distance import cdist
from final_code.paths import EXTERNAL_EXPERIMENT

ROOT=Path(__file__).resolve().parent
RESULTS=ROOT/'results'
CASES=ROOT/'cases.tsv'
METHODS={'Dual Simplex':'DualSimplex','CDSeqR':'CDSeqR_5x','PREDE':'PREDE'}


def matrix(path):
    return pd.read_csv(path,sep='\t',index_col=0)


def prepare_estimate(name,a,x,pair,nmf,results=None):
    prefix=(RESULTS if results is None else results)/METHODS[name]
    w,h=[np.loadtxt(prefix/f'{a.id}_{key}.tsv') for key in ('W','H')]
    assert w.shape==(800,a.rank) and h.shape==(a.rank,100)
    assert np.isfinite(w).all() and np.isfinite(h).all() and min(w.min(),h.min())>-1e-7
    w,h=w.clip(min=0),h.clip(min=0)
    eta=None
    if name=='CDSeqR':
        # The CDSeq output is an RNA fraction over these markers. Infer each
        # type's total expression from bulk masses and the cell simplex.
        assert np.allclose(w.sum(axis=0),1) and np.allclose(h.sum(axis=0),1)
        rna=h.T*x.sum(axis=0).to_numpy()[:,None]
        avg=rna.mean(axis=0)
        fit=lsq_linear(rna/avg,np.ones(len(rna)),bounds=(1e-8,np.inf))
        assert fit.success and np.min(fit.x)>1e-7
        eta=avg/fit.x
        h=h/eta[:,None]
        w=w*eta
    h=h/h.sum(axis=0)
    assert np.allclose(h.sum(axis=0),1)
    fixed=[]
    if name=='PREDE':
        fixed=pair.columns[pair.sum(axis=0)>0].tolist()
        ref=matrix(Path(a.folder)/'referenceExpr.txt').loc[x.index,fixed]
        assert np.allclose(w[:,:len(fixed)],ref)
    return w,h,fixed,eta


def score(a,name,x,nmf,pair,results=None):
    results = RESULTS if results is None else results
    w,h,fixed,eta=prepare_estimate(name,a,x,pair,nmf,results)
    folder=Path(a.folder)
    # Label anonymous components via NMF, never via trueExpr or trueRatio distances.
    truth=matrix(folder/'truthPairingMatrix.txt').loc[nmf.columns]
    assert (truth.sum(axis=0)==1).all() and (truth.sum(axis=1)==1).all()
    labels=truth.idxmax(axis=1)
    assert set(fixed)<=set(labels)
    k0=len(fixed)
    remaining=labels[~labels.isin(fixed)]
    names=fixed.copy()
    if len(remaining):
        cost=cdist(w[:,k0:].T,nmf[remaining.index].to_numpy().T)/np.sqrt(len(x))
        rows,cols=linear_sum_assignment(cost)
        assert np.array_equal(rows,np.arange(len(remaining)))
        names.extend(remaining.iloc[cols])
    assert len(set(names))==a.rank
    expr=matrix(folder/'trueExpr.txt').loc[x.index,names].to_numpy()
    ratio=matrix(folder/'trueRatio.txt').loc[names,x.columns].to_numpy()
    p=100*np.abs(h-ratio).mean(axis=0)
    e=np.abs(w-expr).mean(axis=0)
    err=np.linalg.norm(w@h-x.to_numpy())/np.linalg.norm(x.to_numpy())
    np.savez_compressed(results/METHODS[name]/(a.id+'.npz'),gene=x.index.to_numpy(dtype=str),
                        cell_type=np.array(names,dtype=str),bulk=x.columns.to_numpy(dtype=str),
                        expr=w,proportion=h,ratio_mae_pp=p,expr_mae=e)
    return p,e,dict(batch=a.id,scene=a.scene,method=name,types=a.rank,known_used=k0,
                    native_order='|'.join(names),ratio_mae_pp=p.mean(),expr_mae=e.mean(),
                    rel_reconstruction=err,marker_mass='|'.join(map(str,eta)) if eta is not None else '')


def main():
    cases=pd.read_csv(CASES,sep='\t')
    mae=json.loads((EXTERNAL_EXPERIMENT/'results'/'existing.json').read_text(encoding='utf-8'))
    checks=[]
    for a in cases.itertuples():
        x=matrix(a.bulk)
        nmf=matrix(Path(a.folder)/'nmfExpr.txt').loc[x.index]
        pair=matrix(Path(a.folder)/'pairingMatrix.txt').loc[nmf.columns]
        for name in METHODS:
            p,e,check=score(a,name,x,nmf,pair)
            checks.append(check)
            data=mae[a.scene].setdefault(name,[[],[]])
            data[0].extend(p.tolist())
            data[1].extend(e.tolist())
    check=pd.DataFrame(checks)
    assert len(check)==len(cases)*len(METHODS)
    print(check.groupby('method')['rel_reconstruction'].agg(['min','median','max']))
    summaries=[]
    for scene,group in cases.groupby('scene'):
        assert len(mae[scene])==16
        for name,(p,e) in mae[scene].items():
            assert len(p)==100*len(group) and len(e)==group['known' if name=='NNLS' else 'rank'].sum()
            assert np.all(np.isfinite(p)) and np.all(np.isfinite(e))
            summaries.append(dict(scene=scene,method=name,batches=len(group),bulk_count=len(p),profile_count=len(e),
                            ratio_median_pp=np.median(p),ratio_mean_pp=np.mean(p),expr_median=np.median(e),expr_mean=np.mean(e)))
    ss=pd.DataFrame(summaries)
    print(ss[ss.method.isin(METHODS)].round(4).to_string(index=False))
    ss.to_csv(RESULTS/'summary.csv',encoding='utf-8-sig',index=False)
    check.to_csv(RESULTS/'diagnostics.csv',encoding='utf-8-sig',index=False)
    (RESULTS/'mae.json').write_text(json.dumps(mae,ensure_ascii=False,allow_nan=False),encoding='utf-8')


if __name__=='__main__':
    main()
