"""Summarize the two-input classification and survival prediction experiments."""
from small_clinical_models import ROOT, SOURCE, OUT, MODELS, COLORS, auc_score, roc_plot, km, logrank, plt, np, pd, roc_curve, json


def class_results(name):
    out=OUT/name
    return {m:pd.read_csv(out/f'{v}_out_of_fold.csv',index_col=0) for m,v in MODELS.items()}


def classification_figure():
    name = 'TCGA-COAD_tpm__MSI_subtype__GSE132465_tumour__k05'
    fig, ax = plt.subplots(figsize=(6.3, 5.4), layout='constrained')
    results = class_results(name)
    first = next(iter(results.values()))
    classes = [c for c in first.columns if c not in ['observed', 'predicted', 'fold']]
    meta = json.loads((SOURCE/name/'fold1'/'case.json').read_text(encoding='utf-8'))
    reference = meta['reference_id'].split('_')[0]
    title = f"Bulk: {meta['bulk']} (n={len(first)})\nReference: {reference}\nMSI classification"
    for model, data in results.items():
        y = data.observed.to_numpy()
        p = data[classes].to_numpy()
        score = auc_score(y, p, classes)
        pos = classes.index('MSI')
        fpr, tpr, _ = roc_curve(y == classes[pos], p[:, pos])
        ax.plot(fpr, tpr, lw=2.3, color=COLORS[model], label=f'{model} (AUC={score:.3f})')
    ax.plot([0, 1], [0, 1], '--', color='#a2abba')
    ax.set(xlim=(0, 1), ylim=(0, 1.02), xlabel='False positive rate', ylabel='True positive rate')
    ax.spines[['top', 'right']].set_visible(False)
    legend = ax.legend(frameon=False, loc='lower right', fontsize=9)
    fig.canvas.draw()
    box = legend.get_window_extent(fig.canvas.get_renderer())
    left, top = ax.transAxes.inverted().transform((box.x0, box.y1))
    ax.text(left, top + .035, title, transform=ax.transAxes, fontsize=9, ha='left', va='bottom')
    fig.savefig(OUT/'classification_ROC.png', dpi=230, bbox_inches='tight')
    plt.close(fig)


def survival_figure():
    name='TCGA-SKCM_tpm__OS__GSE72056__k07'
    meta=json.loads((SOURCE/name/'fold1'/'case.json').read_text(encoding='utf-8'))
    fig,ax=plt.subplots(figsize=(6.5,4.8),layout='constrained')
    d=pd.read_csv(OUT/name/'E1D0_out_of_fold.csv',index_col=0)
    t=d.observed_followup_years.to_numpy();e=d.event.to_numpy();group=d.predicted_10yr_survival_years.to_numpy()>d.predicted_10yr_survival_years.median()
    for mask,label,col in [(group,'Longer predicted survival','#485f86'),(~group,'Shorter predicted survival','#007d74')]:
        a,b=km(t[mask],e[mask]);ax.step(a,b,where='post',lw=2.2,color=col,label=f'{label} (n={mask.sum()})')
    ax.set(xlabel='Overall survival (years)',ylim=(0,1.02));ax.set_ylabel('Survival probability');ax.spines[['top','right']].set_visible(False);legend=ax.legend(frameon=False,fontsize=8,loc='upper right',bbox_to_anchor=(1,.86))
    fig.canvas.draw()
    box=legend.get_window_extent(fig.canvas.get_renderer())
    x,y=ax.transAxes.inverted().transform((box.x0,box.y0))
    ax.text(x,.985,f"Bulk: TCGA-SKCM\nReference: {meta['reference_id']}\nlog-rank p={logrank(t,e,group):.2g}",transform=ax.transAxes,fontsize=10,ha='left',va='top')
    fig.savefig(OUT/'SKCM_survival_KM.png',dpi=230,bbox_inches='tight');plt.close(fig)


if __name__=='__main__':
    classification_figure();survival_figure()
