"""Reproduce the two clinical experiments from the supplied five-fold inputs."""
from pathlib import Path
import argparse
import shutil
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

def refit(fold):
    import json
    import numpy as np
    import pandas as pd
    from scipy.optimize import nnls, lsq_linear
    from sklearn.decomposition import NMF
    from threadpoolctl import threadpool_limits
    from final_code.deconvolution.NMF.pair_celltype import pair_rmse
    data = dict(np.load(fold/'nmf.npz'))
    reference = dict(np.load(fold/'ref'/'reference.npz'))
    split = pd.read_csv(fold/'split.csv').set_index('sample').loc[data['samples'],'partition'].to_numpy()
    train, test = split == 'train', split == 'test'
    rank = json.loads((fold/'case.json').read_text(encoding='utf-8'))['rank']
    with threadpool_limits(limits=2):
        matrix = data['bulk'][train]
        means = matrix.mean(axis=0)
        floor = np.quantile(means[means>0], .25)
        scales = np.maximum(means, floor)**.25
        model = NMF(n_components=rank, init='nndsvdar', solver='cd', max_iter=8000, tol=1e-4, random_state=42)
        loadings = model.fit_transform(matrix/scales)
        column_means = loadings.mean(axis=0)
        if np.any(column_means<=0):
            raise ValueError('NMF returned an unused component')
        scaled = loadings/column_means
        calibration = lsq_linear(scaled, np.ones(len(scaled)), bounds=(1e-8,np.inf))
        if not calibration.success:
            raise ValueError('NMF calibration failed')
        scaled *= calibration.x
        train_p = scaled/scaled.sum(axis=1,keepdims=True)
        profiles = np.vstack([nnls(train_p, gene)[0] for gene in matrix.T])
        test_p = np.stack([nnls(profiles, row)[0] for row in data['bulk'][test]])
    totals = test_p.sum(axis=1, keepdims=True)
    test_p = np.divide(test_p, totals, out=np.full_like(test_p, 1/rank), where=totals>0)
    proportions = np.empty((len(split), rank)); proportions[train]=train_p; proportions[test]=test_p
    cost=np.sqrt(((profiles.T[:,None,:]-reference['reference'].T[None,:,:])**2).mean(axis=2))
    pair=np.zeros((rank,len(reference['types']))); labels=[f'Unmatched component {i+1}' for i in range(rank)]
    for i,j,_ in pair_rmse(cost):
        pair[i,j]=1; labels[i]=str(reference['types'][j])
    data.update(proportions=proportions,profiles=profiles)
    reference.update(pair=pair,labels=np.asarray(labels))
    np.savez_compressed(fold/'nmf.npz',**data)
    np.savez_compressed(fold/'ref'/'reference.npz',**reference)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--predict', action='store_true', help='Recompute attention and NMF proportions from the supplied fold matrices.')
    parser.add_argument('--train', action='store_true', help='Retrain each small model using its training-fold proportions.')
    parser.add_argument('--refit-nmf', action='store_true', help='Refit NMF and reference pairing in each fold; implies --predict.')
    args = parser.parse_args()
    if args.refit_nmf:
        for fold in sorted((HERE/'heldout_clinical_classification').glob('*/fold*')):
            refit(fold)
    if args.predict or args.refit_nmf:
        from predict_clinical import predict
        for fold in sorted((HERE/'heldout_clinical_classification').glob('*/fold*')):
            predict(fold/'ref')
    import small_clinical_models as m
    if args.train:
        for case in sorted(m.SOURCE.iterdir()):
            if not case.is_dir():
                continue
            if case.name.startswith('TCGA-SKCM'):
                m.survival(case)
            elif case.name.startswith('TCGA-COAD_tpm__'):
                m.classification(case)
    import small_clinical_figures as figures
    figures.classification_figure()
    figures.survival_figure()
    print('Figures:', m.OUT/'classification_ROC.png', m.OUT/'SKCM_survival_KM.png', sep='\n')

if __name__ == '__main__':
    main()
