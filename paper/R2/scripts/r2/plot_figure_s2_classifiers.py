"""Aggregate classifier_comparison_strict.py outputs into Table S (CSV) and Figure S2.

Figure style copied from Paper/model_comparison/regenerate_figure_styled.py (R1 Figure S2);
only the data (and the y-range, set from the data) change.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score

ROOT=Path(__file__).resolve().parents[3]
SRC=ROOT/'results/revision/r2_assets/classifier_comparison'
FIG=ROOT/'results/revision/r2_assets/figures';TAB=ROOT/'results/revision/r2_assets/tables'
COLS={'XGBoost':'XGBoost','RF':'Random Forest','LR':'Logistic Regression','MLP':'MLP'}
TISSUES=['Artere','Coeur','Colon','Foie','Gras','Ileon']

def pauc1(y,s):
    """Standardized partial AUC (McClish) at FPR <= 1%, as returned by sklearn."""
    return roc_auc_score(y,s,max_fpr=.01)

rows=[]
for f in sorted(SRC.glob('*/*/*.parquet')):
    d=pd.read_parquet(f)
    for c,name in COLS.items():
        if c not in d:continue
        rows.append(dict(mode=d['mode'].iat[0],fdr=int(d.fdr.iat[0]),tissue=d.tissue.iat[0],unit=d.unit.iat[0],model=name,
            candidates=len(d),confirmed=int(d.label.sum()),auc=roc_auc_score(d.label,d[c]),pauc_fpr1=pauc1(d.label,d[c])))
per_donor=pd.DataFrame(rows)
TAB.mkdir(parents=True,exist_ok=True);FIG.mkdir(parents=True,exist_ok=True)
per_donor.to_csv(SRC/'per_donor_auc.csv',index=False)
tis=per_donor.groupby(['mode','fdr','model','tissue'],as_index=False).agg(donors=('unit','nunique'),auc=('auc','mean'),pauc_fpr1=('pauc_fpr1','mean'))
cond=tis.groupby(['mode','fdr','model'],as_index=False).agg(tissues=('tissue','nunique'),donors=('donors','sum'),
    auc_mean=('auc','mean'),auc_sd_across_tissues=('auc','std'),pauc_fpr1_mean=('pauc_fpr1','mean'))
wide=tis.pivot_table(index=['mode','fdr','tissue'],columns='model',values='auc').reset_index()
table=pd.concat([tis.assign(level='tissue'),cond.rename(columns={'auc_mean':'auc','pauc_fpr1_mean':'pauc_fpr1'}).assign(tissue='Mean of tissues',level='condition')],ignore_index=True)
table['validation']=table['mode'].map({'within':'Within-tissue','cross':'Cross-tissue'})
table['candidate_pool']='FDR'+table.fdr.astype(str)
table=table[['candidate_pool','validation','tissue','model','donors','auc','pauc_fpr1','auc_sd_across_tissues']].sort_values(['candidate_pool','validation','tissue','model'])
table.to_csv(TAB/'TableS_classifier_comparison.csv',index=False,float_format='%.4f')
print(cond.round(4).to_string(index=False));print(wide.round(4).to_string(index=False))

colors={'XGBoost':'#1E40AF','MLP':'#7C3AED','Random Forest':'#06B6D4','Logistic Regression':'#C084FC'}
models=['XGBoost','MLP','Random Forest','Logistic Regression']
conditions=[(20,'cross','FDR20\nCross-Tissue'),(20,'within','FDR20\nWithin-Tissue'),(50,'cross','FDR50\nCross-Tissue'),(50,'within','FDR50\nWithin-Tissue')]
conditions=[c for c in conditions if ((cond.fdr==c[0])&(cond['mode']==c[1])).any()]
fig,ax=plt.subplots(figsize=(12,6))
x=np.arange(len(conditions));width=.18;offsets=[-1.5,-.5,.5,1.5];allv=[]
for i,model in enumerate(models):
    aucs=[]
    for fdr,mode,_ in conditions:
        r=cond[(cond.model==model)&(cond.fdr==fdr)&(cond['mode']==mode)]
        aucs.append(r.auc_mean.values[0] if len(r) else np.nan)
    allv+=aucs
    bars=ax.bar(x+offsets[i]*width,aucs,width,label=model,color=colors[model],edgecolor='white',linewidth=.8)
    for bar,auc in zip(bars,aucs):
        if not np.isnan(auc):
            ax.text(bar.get_x()+bar.get_width()/2,bar.get_height()+.001,f'{auc:.3f}',ha='center',va='bottom',fontsize=8,fontweight='medium',color='#1F2937')
ax.set_ylabel('AUC-ROC',fontsize=12,fontweight='bold')
ax.set_xlabel('Validation Condition',fontsize=12,fontweight='bold')
ax.set_xticks(x);ax.set_xticklabels([c[2] for c in conditions],fontsize=10)
lo,hi=np.nanmin(allv),np.nanmax(allv)
ax.set_ylim(np.floor((lo-.01)/.005)*.005,np.ceil((hi+.009)/.005)*.005)
ax.legend(loc='upper left',bbox_to_anchor=(1.02,1),fontsize=10,frameon=False)
ax.spines['top'].set_visible(False);ax.spines['right'].set_visible(False)
ax.spines['left'].set_linewidth(1.2);ax.spines['bottom'].set_linewidth(1.2)
ax.set_facecolor('white');fig.patch.set_facecolor('white')
plt.tight_layout()
plt.savefig(FIG/'FigureS2.png',dpi=300,bbox_inches='tight',facecolor='white')
plt.savefig(FIG/'FigureS2.tif',dpi=300,bbox_inches='tight',facecolor='white',pil_kwargs={'compression':'tiff_lzw'})
print('saved',FIG/'FigureS2.png')
