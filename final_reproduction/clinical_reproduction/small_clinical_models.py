"""Patient-level five-fold classification and censored survival-time prediction.

All estimated components are used, including unpaired components. Each fold's
NMF profiles, reference pairing and Attention Model inputs are fitted/constructed
using its training patients. No bulk expression enters either prediction model.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (roc_auc_score, roc_curve, accuracy_score,
                             balanced_accuracy_score, f1_score, confusion_matrix)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).parent
SOURCE = ROOT / 'heldout_clinical_classification'
OUT = ROOT / 'small_clinical_models'
OUT.mkdir(exist_ok=True)
MODELS = {'NMF': 'NMF', 'Attention Model': 'E1D0'}
COLORS = {'NMF': '#485f86', 'Attention Model': '#007d74'}
HORIZON = 10.0
EPOCHS = 200
torch.set_num_threads(2)


def network(k, outputs, fold):
    torch.manual_seed(42 + fold)
    return nn.Sequential(nn.Linear(k, 16), nn.Tanh(), nn.Linear(16, outputs))


def features(fold, model):
    p = pd.read_csv(fold / 'ref' / f'{MODELS[model]}_proportions.csv', index_col=0)
    split = pd.read_csv(fold / 'split.csv').set_index('sample').partition
    train = split.index[split.eq('train')]; test = split.index[split.eq('test')]
    if not np.isfinite(p.to_numpy()).all() or not np.allclose(p.sum(axis=1), 1, atol=1e-5):
        raise ValueError(f'Invalid estimated proportions: {fold}, {model}')
    if p.shape[1] != int(json.loads((fold / 'case.json').read_text(encoding='utf-8'))['rank']):
        raise ValueError('Every component must be included')
    scaler = StandardScaler().fit(p.loc[train])
    x = torch.tensor(scaler.transform(p.loc[train]), dtype=torch.float32)
    z = torch.tensor(scaler.transform(p.loc[test]), dtype=torch.float32)
    return train, test, x, z, scaler, list(p.columns)


def train_classifier(x, labels, z, classes, fold):
    y = torch.tensor(labels, dtype=torch.long)
    weights = len(y) / (classes * torch.bincount(y, minlength=classes).float())
    model = network(x.shape[1], classes, fold)
    optimizer = torch.optim.Adam(model.parameters(), lr=.01, weight_decay=.01)
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    for _ in range(EPOCHS):
        optimizer.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward(); optimizer.step()
    with torch.no_grad():
        return model, model(z).softmax(dim=1).numpy()


def auc_score(y, probs, classes):
    if len(classes) == 2:
        pos=classes.index('MSI') if 'MSI' in classes else 1
        return roc_auc_score(y == classes[pos], probs[:, pos])
    return roc_auc_score(y, probs, labels=classes, multi_class='ovr', average='macro')


def roc_plot(out, results, title, classes):
    fig, ax = plt.subplots(figsize=(6.7, 5.5))
    for model, data in results.items():
        p = data[classes].to_numpy(); y = data.observed.to_numpy()
        score = auc_score(y, p, classes)
        if len(classes) == 2:
            pos=classes.index('MSI') if 'MSI' in classes else 1
            x, rate, _ = roc_curve(y == classes[pos], p[:, pos])
        else:
            x = np.linspace(0, 1, 501)
            curves = []
            for i, c in enumerate(classes):
                a, b, _ = roc_curve(y == c, p[:, i]); curves.append(np.interp(x, a, b))
            rate = np.mean(curves, axis=0)
        ax.plot(x, rate, color=COLORS[model], lw=2.2, label=f'{model} (AUC={score:.3f})')
    ax.plot([0, 1], [0, 1], '--', color='#a2abba', lw=1.3)
    ax.set(xlim=(0, 1), ylim=(0, 1.02), xlabel='False positive rate', ylabel='True positive rate')
    ax.set_title(title, loc='left', fontsize=11); ax.legend(frameon=False, loc='lower right')
    ax.spines[['top','right']].set_visible(False); ax.grid(alpha=.22)
    fig.tight_layout(); fig.savefig(out / 'ROC.png', dpi=230, bbox_inches='tight'); plt.close(fig)


def classification(case):
    out = OUT / case.name; out.mkdir(exist_ok=True)
    y = pd.read_csv(case/'labels.csv', index_col=0).iloc[:,0].astype(str)
    classes = sorted(y.unique()); results = {}; rows = []; foldrows = []
    for model in MODELS:
        parts = []
        for fold_no, fold in enumerate(sorted(case.glob('fold*')), 1):
            train, test, x, z, scaler, names = features(fold, model)
            code = pd.Categorical(y.loc[train], categories=classes).codes
            fitted, pr = train_classifier(x, code, z, len(classes), fold_no)
            data = pd.DataFrame(pr, index=test, columns=classes)
            data['observed'] = y.loc[test]; data['predicted'] = np.asarray(classes)[pr.argmax(1)]; data['fold'] = fold_no
            parts.append(data)
            foldrows.append({'model':model,'fold':fold_no,'AUC':auc_score(y.loc[test].to_numpy(),pr,classes),
                             'accuracy':accuracy_score(y.loc[test],data.predicted),'balanced_accuracy':balanced_accuracy_score(y.loc[test],data.predicted)})
            torch.save({'state_dict':fitted.state_dict(),'feature_names':names,'mean':scaler.mean_.tolist(),
                        'scale':scaler.scale_.tolist(),'classes':classes},out/f'{MODELS[model]}_fold{fold_no}.pt')
        result = pd.concat(parts).loc[y.index]; assert result.index.is_unique and len(result)==len(y)
        result.to_csv(out/f'{MODELS[model]}_out_of_fold.csv',index_label='sample');results[model]=result
        rows.append({'case':case.name,'model':model,'patients':len(y),'classes':len(classes),
                     'components':x.shape[1],'AUC':auc_score(y.to_numpy(),result[classes].to_numpy(),classes),
                     'accuracy':accuracy_score(y,result.predicted),'balanced_accuracy':balanced_accuracy_score(y,result.predicted),
                     'macro_F1':f1_score(y,result.predicted,average='macro')})
        pd.DataFrame(confusion_matrix(y,result.predicted,labels=classes),index=classes,columns=classes).to_csv(out/f'{MODELS[model]}_confusion_matrix.csv')
    meta=json.loads((case/'fold1'/'case.json').read_text(encoding='utf-8'))
    title=f"Bulk: {meta['bulk']} (n={len(y)})\nReference: {meta['reference']}\nAll {meta['rank']} proportions / five-fold MLP"+(' / MSI positive' if 'MSI' in classes else ' / macro-average')
    roc_plot(out,results,title,classes)
    fig,axes=plt.subplots(1,2,figsize=(10,4.2),layout='constrained')
    limit=max(confusion_matrix(y,r.predicted,labels=classes).max() for r in results.values())
    for ax,(model,r) in zip(axes,results.items()):
        vals=confusion_matrix(y,r.predicted,labels=classes);ax.imshow(vals,cmap='Blues',vmin=0,vmax=limit)
        for i in range(len(classes)):
            for j in range(len(classes)):
                ax.text(j,i,str(vals[i,j]),ha='center',va='center',color='white' if vals[i,j]>.6*limit else '#152638')
        ticks=[c.replace('BRCA_','').replace('Other known molecular subtype','Other') for c in classes]
        ax.set_xticks(range(len(classes)),ticks,rotation=35,ha='right');ax.set_yticks(range(len(classes)),ticks)
        ax.set(title=model,xlabel='Predicted class',ylabel='Observed class')
    fig.suptitle(f"{meta['bulk']} / {meta['reference_id']} / k={meta['rank']}",fontsize=12)
    fig.savefig(out/'confusion_matrices.png',dpi=230,bbox_inches='tight');plt.close(fig)
    pd.DataFrame(foldrows).to_csv(out/'fold_metrics.csv',index=False)
    return rows


def train_cox(x, time, event, z, fold):
    model = network(x.shape[1], 1, fold)
    optimizer = torch.optim.Adam(model.parameters(), lr=.01, weight_decay=.01)
    # Breslow partial likelihood handles event/censoring and tied event times.
    event_idx=np.flatnonzero(event==1)
    at_risk=torch.tensor(time[None,:]>=time[event_idx,None])
    event_idx=torch.tensor(event_idx)
    for _ in range(EPOCHS):
        optimizer.zero_grad(); score=model(x).flatten()
        denom=torch.logsumexp(score[None,:].expand(len(event_idx),-1).masked_fill(~at_risk,float('-inf')),dim=1)
        loss=(denom-score[event_idx]).mean();loss.backward();optimizer.step()
    with torch.no_grad():
        train_score=model(x).flatten().numpy();test_score=model(z).flatten().numpy()
    center=train_score.mean();train_score-=center;test_score-=center
    events=np.unique(time[event==1]);hazard=np.cumsum([np.sum((time==t)&(event==1))/np.exp(np.clip(train_score[time>=t],-40,40)).sum() for t in events])
    return model,test_score,events,hazard,center


def survival_at(score, times, hazard, grid):
    idx=np.searchsorted(times,grid,side='right')-1
    h=np.zeros(len(grid));keep=idx>=0;h[keep]=hazard[idx[keep]]
    return np.exp(-np.exp(np.clip(score,-40,40))[:,None]*h[None,:])


def censor_survival(time,event,query):
    # Kaplan-Meier estimate for the censoring distribution, evaluated just before query.
    times=np.unique(time[event==0]);g=1.;levels=[]
    for t in times:
        g*=1-np.sum((time==t)&(event==0))/np.sum(time>=t);levels.append(g)
    idx=np.searchsorted(times,query,side='left')-1
    result=np.ones(len(query));mask=idx>=0;result[mask]=np.asarray(levels)[idx[mask]]
    return np.maximum(result,.05)


def concordance(t,e,risk):
    valid=(t[:,None]<t[None,:]) & (e[:,None]==1)
    dif=risk[:,None]-risk[None,:]
    return float(((dif>0)*valid+.5*(dif==0)*valid).sum()),int(valid.sum())


def km(t,e):
    events=np.unique(t[e==1]);s=1.;levels=[]
    for v in events:
        s*=1-np.sum((t==v)&(e==1))/np.sum(t>=v);levels.append(s)
    return np.r_[0,events],np.r_[1,levels]


def logrank(t,e,group):
    from scipy.stats import chi2
    delta=0.;variance=0.
    for v in np.unique(t[e==1]):
        risk=t>=v;n=risk.sum();n1=(risk&group).sum();d=((t==v)&(e==1)).sum();d1=((t==v)&(e==1)&group).sum()
        if n>1:
            delta+=d1-d*n1/n;variance+=d*n1*(n-n1)*(n-d)/(n*n*(n-1))
    return chi2.sf(delta**2/variance,1) if variance>0 else np.nan


def survival(case):
    out=OUT/case.name;out.mkdir(exist_ok=True)
    clinical=pd.read_csv(ROOT/'prepared'/'TCGA-SKCM_tpm'/'clinical.csv',index_col=0)
    clinical=clinical.loc[clinical['OS.time'].gt(0)&clinical.OS.isin([0,1])].copy()
    clinical['time']=clinical['OS.time']/365.25
    grid=np.linspace(0,HORIZON,501);results={};rows=[];foldrows=[]
    for model in MODELS:
        parts=[];curves=[];correct=0.;comparable=0
        for no,fold in enumerate(sorted(case.glob('fold*')),1):
            train,test,x,z,scaler,names=features(fold,model)
            if not train.isin(clinical.index).all() or not test.isin(clinical.index).all():
                raise ValueError('Missing or zero survival time in fold')
            t=clinical.loc[train,'time'].to_numpy();e=clinical.loc[train,'OS'].to_numpy(int)
            tt=clinical.loc[test,'time'].to_numpy();ee=clinical.loc[test,'OS'].to_numpy(int)
            fitted,risk,et,haz,center=train_cox(x,t,e,z,no)
            curve=survival_at(risk,et,haz,grid);rmst=np.trapz(curve,grid,axis=1)
            known=(ee.astype(bool)&(tt<HORIZON))|(tt>=HORIZON)
            actual=np.minimum(tt,HORIZON);weights=np.where(known,1/censor_survival(t,e,actual),0)
            d=pd.DataFrame({'observed_followup_years':tt,'event':ee,'fold':no,'risk_score':risk,
                            'predicted_10yr_survival_years':rmst,'known_10yr_outcome':known,
                            'actual_truncated_years':np.where(known,actual,np.nan),'IPCW_weight':weights},index=test)
            for horizon in (5.,10.):
                p=curve[:,np.searchsorted(grid,horizon)];g=censor_survival(t,e,np.minimum(tt,horizon))
                dead=(tt<=horizon)&(ee==1);alive=tt>horizon
                d[f'predicted_survival_{int(horizon)}yr']=p
                d[f'brier_{int(horizon)}yr']=np.where(dead,p*p/g,np.where(alive,(1-p)**2/g,0))
            a,b=concordance(tt,ee,risk);correct+=a;comparable+=b
            foldrows.append({'model':model,'fold':no,'C_index':a/b,'IPCW_MAE_10yr':np.sum(weights*np.abs(rmst-actual))/weights.sum()})
            parts.append(d);curves.append(pd.DataFrame(curve,index=test,columns=grid))
            torch.save({'state_dict':fitted.state_dict(),'feature_names':names,'mean':scaler.mean_.tolist(),'scale':scaler.scale_.tolist(),
                        'risk_center':float(center),'event_times_years':et.tolist(),'cumulative_baseline_hazard':haz.tolist()},out/f'{MODELS[model]}_fold{no}.pt')
        d=pd.concat(parts);assert d.index.is_unique and len(d)==len(clinical)
        d.to_csv(out/f'{MODELS[model]}_out_of_fold.csv',index_label='sample');pd.concat(curves).to_csv(out/f'{MODELS[model]}_survival_curves.csv',index_label='sample');results[model]=d
        err=d.predicted_10yr_survival_years-np.minimum(d.observed_followup_years,HORIZON);w=d.IPCW_weight
        rows.append({'case':case.name,'model':model,'patients':len(d),'events':int(d.event.sum()),'components':x.shape[1],
                     'C_index':correct/comparable,'IPCW_MAE_10yr':np.sum(w*np.abs(err))/w.sum(),
                     'IPCW_RMSE_10yr':np.sqrt(np.sum(w*err**2)/w.sum()),'Brier_5yr':d.brier_5yr.mean(),'Brier_10yr':d.brier_10yr.mean()})
    meta=json.loads((case/'fold1'/'case.json').read_text(encoding='utf-8'))
    fig,axs=plt.subplots(1,2,figsize=(10.7,4.6),sharey=True)
    for ax,(model,d) in zip(axs,results.items()):
        t=d.observed_followup_years.to_numpy();e=d.event.to_numpy();group=d.predicted_10yr_survival_years.to_numpy()>d.predicted_10yr_survival_years.median()
        for mask,label,col in [(group,'Longer predicted survival','#485f86'),(~group,'Shorter predicted survival','#007d74')]:
            a,b=km(t[mask],e[mask]);ax.step(a,b,where='post',lw=2.2,color=col,label=f'{label} (n={mask.sum()})')
        ax.set_title(f'{model} / log-rank p={logrank(t,e,group):.2g}');ax.set_xlabel('Overall survival (years)');ax.set_ylim(0,1.02);ax.grid(alpha=.22);ax.legend(frameon=False,fontsize=8);ax.spines[['top','right']].set_visible(False)
    axs[0].set_ylabel('Survival probability');fig.suptitle(f"Bulk: TCGA-SKCM (n={len(d)}) / Reference: {meta['reference_id']} / k={meta['rank']}\nFive-fold predicted survival, groups split at median predicted years",fontsize=11);fig.tight_layout();fig.savefig(out/'predicted_survival_KM.png',dpi=230,bbox_inches='tight');plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(10,4.8),sharex=True,sharey=True)
    for ax,(model,d),row in zip(axs,results.items(),rows):
        known=d.known_10yr_outcome;ax.scatter(d.loc[known,'actual_truncated_years'],d.loc[known,'predicted_10yr_survival_years'],s=19,alpha=.55,color=COLORS[model]);ax.plot([0,10],[0,10],'--',color='gray');ax.set(xlim=(0,10),ylim=(0,10),xlabel='Observed survival within 10 years (years)',title=f'{model} / IPCW MAE={row["IPCW_MAE_10yr"]:.2f} years');ax.grid(alpha=.2);ax.spines[['top','right']].set_visible(False)
    axs[0].set_ylabel('Predicted survival within 10 years (years)');fig.suptitle(f"TCGA-SKCM / {meta['reference_id']} / k={meta['rank']}\nKnown ten-year outcomes shown; evaluation adjusts for censoring",fontsize=11);fig.tight_layout();fig.savefig(out/'survival_years.png',dpi=230,bbox_inches='tight');plt.close(fig)
    pd.DataFrame(foldrows).to_csv(out/'fold_metrics.csv',index=False)
    return rows


if __name__=='__main__':
    classification_rows=[];survival_rows=[]
    for case in sorted(SOURCE.iterdir()):
        if not case.is_dir():continue
        if case.name.startswith(('TCGA-COAD_tpm__','TCGA-BRCA_tpm__')):
            classification_rows+=classification(case);print(case.name,classification_rows[-2:],flush=True)
        elif case.name.startswith('TCGA-SKCM_tpm__OS__'):
            survival_rows+=survival(case);print(case.name,survival_rows[-2:],flush=True)
    pd.DataFrame(classification_rows).to_csv(OUT/'classification_metrics.csv',index=False)
    pd.DataFrame(survival_rows).to_csv(OUT/'survival_metrics.csv',index=False)
