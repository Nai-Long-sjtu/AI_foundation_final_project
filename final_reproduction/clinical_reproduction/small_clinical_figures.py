"""Summarize the two-input classification and survival prediction experiments."""
from small_clinical_models import ROOT, SOURCE, OUT, MODELS, COLORS, auc_score, roc_plot, km, logrank, plt, np, pd, roc_curve, json


def class_results(name):
    out=OUT/name
    return {m:pd.read_csv(out/f'{v}_out_of_fold.csv',index_col=0) for m,v in MODELS.items()}


def classification_figure():
    cases=[
        ('A','TCGA-COAD_tpm__MSI_subtype__GSE132465_tumour__k05'),
        ('B','TCGA-BRCA_tpm__molecular_subtype__GSE176078_major__k09'),
    ]
    fig,axes=plt.subplots(1,2,figsize=(12,5.4),layout='constrained')
    annotations=[]
    for (letter,name),ax in zip(cases,axes):
        results=class_results(name);first=next(iter(results.values()))
        classes=[c for c in first.columns if c not in ['observed','predicted','fold']]
        meta=json.loads((SOURCE/name/'fold1'/'case.json').read_text(encoding='utf-8'))
        reference=meta['reference_id'].split('_')[0]
        title=f"Bulk: {meta['bulk']} (n={len(first)})\nReference: {reference}"
        title+=('\nMSI classification' if 'MSI' in classes else '\nMolecular subtype classification (macro-average)')
        roc_plot(OUT/name,results,title,classes)
        for model,d in results.items():
            y=d.observed.to_numpy();p=d[classes].to_numpy();score=auc_score(y,p,classes)
            if len(classes)==2:
                pos=classes.index('MSI');x,rate,_=roc_curve(y==classes[pos],p[:,pos])
            else:
                x=np.linspace(0,1,501);curves=[]
                for j,c in enumerate(classes):
                    a,b,_=roc_curve(y==c,p[:,j]);curves.append(np.interp(x,a,b))
                rate=np.mean(curves,axis=0)
            ax.plot(x,rate,lw=2.3,color=COLORS[model],label=f'{model} (AUC={score:.3f})')
        ax.plot([0,1],[0,1],'--',color='#a2abba');ax.set(xlim=(0,1),ylim=(0,1.02),xlabel='False positive rate',ylabel='True positive rate')
        annotation=ax.text(0,.15,title,transform=ax.transAxes,fontsize=9,ha='left',va='bottom')
        ax.text(-.13,1.04,letter,transform=ax.transAxes,fontweight='bold',fontsize=15,va='top')
        ax.spines[['top','right']].set_visible(False);legend=ax.legend(frameon=False,loc='lower right',fontsize=9)
        annotations.append((ax,legend,annotation))
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    for ax,legend,annotation in annotations:
        left=ax.transAxes.inverted().transform((legend.get_window_extent(renderer).x0,0))[0]
        annotation.set_x(left)
        while annotation.get_window_extent(renderer).x1 > ax.bbox.x1 and annotation.get_fontsize() > 6:
            annotation.set_fontsize(annotation.get_fontsize()-.25)
    fig.savefig(OUT/'classification_ROC.png',dpi=230,bbox_inches='tight');plt.close(fig)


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
