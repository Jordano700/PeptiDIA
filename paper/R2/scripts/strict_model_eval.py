"""Model variants under the strict split (5-fold gene cross-fitting), ranking only.

For each held-out donor the candidates are dealt into five gene folds; fold k is
scored by a model fitted on other donors' rows that share no gene / protein
group / accession with fold k (gene symbols upper-cased so human and mouse
orthologs count as the same gene) and that neither contain nor are contained in
a fold-k peptide (mods stripped, I=L). Training keeps each run's own 1% rows,
as published; test rows exclude them.

Metrics are about ranking, not thresholds: per-run "perfect cutoff" yield (most
reference-confirmed peptides at measured RDR <= 1/2/5%), the same with one
cutoff pooled over all test runs, AUC and partial AUC (FPR <= 10%).

Phases (liver development keeps three donors out of every choice):
  dev      test donors = development donors, training = other development donors
  report   test donors = the three reserved donors, training = all other donors
  confirm  every donor of an untouched tissue, training = all other donors
"""
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(HERE))
from reproducible_model_api import ReproducibleModelAPI
from paper_tables import FEATURES
from validated_calibration import bare_sequence
from gene_disjoint_test import build_gene_groups, substring_mask
from final_standard_routes import TISSUES, PLAN

CACHE=ROOT/'results/revision/strict_model/cache'
OUT=ROOT/'results/revision/strict_model'
RESERVED={'Foie':['676_01','677_01','678_01']}
TARGETS=[1.,2.,5.]
PROT=['PG.Q.Value','Global.PG.Q.Value','GG.Q.Value','PG.PEP','Protein.Q.Value']
PROTQ=PROT+['PG.MaxLFQ','Genes.MaxLFQ','Genes.MaxLFQ.Unique','PG.MaxLFQ.Quality','Genes.MaxLFQ.Quality','Genes.MaxLFQ.Unique.Quality']
QVALS=['Q.Value','PEP','Global.Q.Value','Global.Peptidoform.Q.Value']+PROT
PUBLISHED=dict(subsample=.8,reg_lambda=1.5,reg_alpha=0,n_estimators=600,min_child_weight=3,max_depth=8,
    learning_rate=.1,gamma=0,colsample_bytree=.6,random_state=9649,base_score=.5,tree_method='hist')
REG=dict(PUBLISHED,max_depth=4,min_child_weight=20,n_estimators=500,learning_rate=.05,reg_lambda=10,gamma=1)

def extra_features(d):
    x=pd.DataFrame(index=d.index)
    x['rt_err']=(d['RT']-d['Predicted.RT']).abs()
    x['irt_err']=(d['iRT']-d['Predicted.iRT']).abs()
    x['rt_err_per_width']=x['rt_err']/(d['FWHM'].abs()+1e-3)
    x['peak_width']=d['RT.Stop']-d['RT.Start']
    x['abs_ms1_mz_delta']=d['Ms1.Apex.Mz.Delta'].abs()
    x['abs_fr_mz_delta']=d['Best.Fr.Mz.Delta'].abs()
    for c in ['Empirical.Quality','Peptidoform.Q.Value','Normalisation.Noise']:
        if c in d:x[c]=pd.to_numeric(d[c],errors='coerce')
    return x

# name -> (params, drop, extra features, monotone, isotonic wrapper, other-tissue training)
VARIANTS={
    'V0_published':   (PUBLISHED,[],False,False,True,False),
    'V1_raw':         (PUBLISHED,[],False,False,False,False),
    'V2_regularized': (REG,[],False,False,False,False),
    'V3_no_protq':    (PUBLISHED,PROT,False,False,False,False),
    'V3b_no_protquant':(PUBLISHED,PROTQ,False,False,False,False),
    'V4_monotone':    (PUBLISHED,[],False,True,False,False),
    'V5_measure':     (PUBLISHED,[],True,False,False,False),
    'V6_alltissues':  (PUBLISHED,[],False,False,False,True),
    'V7_measure_alltissues':(PUBLISHED,[],True,False,False,True),
}

class Model:
    def __init__(self,api,spec,threads):
        self.api=api;self.params,self.drop,self.extra,self.mono,self.iso,self.allt=spec;self.threads=threads
    def matrix(self,d,cols=None):
        x=self.api._make_advanced_features(d)
        x=x.drop(columns=[c for c in self.drop if c in x.columns])
        if self.extra:x=pd.concat([x,extra_features(d)],axis=1)
        x=x.replace([np.inf,-np.inf],np.nan).fillna(0).astype(np.float32)
        return x if cols is None else x.reindex(columns=cols,fill_value=0)
    def fit(self,d):
        x=self.matrix(d);self.cols=list(x.columns)
        p=dict(self.params,device='cuda',n_jobs=self.threads)
        if self.mono:p['monotone_constraints']=tuple(-1 if c in QVALS else 0 for c in self.cols)
        m=XGBClassifier(**p)
        if self.iso:m=CalibratedClassifierCV(m,method='isotonic',cv=StratifiedKFold(3,shuffle=True,random_state=42))
        m.fit(x,d.label.values);self.m=m;return self
    def score(self,d):return self.m.predict_proba(self.matrix(d,self.cols))[:,1]

def perfect(label,score,t):
    o=np.argsort(-score,kind='stable');y=label[o];n=np.arange(1,len(y)+1);ok=np.where(100*np.cumsum(1-y)/n<=t)[0]
    return int(y[:ok.max()+1].sum()) if len(ok) else 0

def units_of(tissue):
    out={}
    for u in json.loads(PLAN.read_text())['units']:
        if u['tissue']==tissue:
            for s in u['searches']:
                if s['role']=='test':out[s['run']]=u['held_donor']
    return out

def load(route,tissues):
    d=pd.concat([pd.read_parquet(CACHE/f'{route}_{t}_fdr20.parquet') for t in tissues],ignore_index=True)
    d['unit']=d['tissue']+':'+d['run']
    for t in tissues:
        m=units_of(t);sel=d.tissue==t;d.loc[sel,'unit']=t+':'+d.loc[sel,'run'].map(m)
    g=d[['Modified.Sequence','Genes','Protein.Group','Protein.Ids']].copy()
    g['Genes']=g['Genes'].astype(str).str.upper().replace('NAN','')
    d['grp']=d['Modified.Sequence'].map(build_gene_groups(g))
    d['bare']=d['Modified.Sequence'].map(bare_sequence)
    return d

def run(route,tissue,phase,variants,folds,seed,threads):
    allt=[t for t in TISSUES if t!=tissue]
    data=load(route,[tissue]+allt)
    api=ReproducibleModelAPI(threads=threads);api.feature_selection=FEATURES.copy()
    own=data[data.tissue==tissue];units=sorted(own.unit.unique())
    reserved=[tissue+':'+units_of(tissue)[r] for r in RESERVED.get(tissue,[])]
    if phase=='dev':test_units=[u for u in units if u not in reserved];pool=test_units
    elif phase=='report':test_units=reserved;pool=units
    else:test_units=units;pool=units
    out=OUT/phase/route/tissue;out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for v in variants:
        f=out/f'{v}.parquet'
        if f.exists():ents=pd.read_parquet(f)
        else:
            spec=VARIANTS[v];parts=[];t0=time.time()
            for u in test_units:
                test=own[(own.unit==u)&~own.in_base]
                train=own[own.unit.isin([p for p in pool if p!=u])]
                if spec[5]:train=pd.concat([train,data[data.tissue!=tissue]],ignore_index=True)
                groups=sorted(test.grp.unique());order=np.random.default_rng(seed).permutation(len(groups))
                fold={groups[i]:j%folds for j,i in enumerate(order)}
                tf=test.grp.map(fold)
                for k in range(folds):
                    te=test[tf==k]
                    if te.empty:continue
                    fit=train[~train.grp.isin(set(te.grp))]
                    fb=pd.unique(fit.bare);bad=set(fb[substring_mask(fb,pd.unique(te.bare))])
                    fit=fit[~fit.bare.isin(bad)]
                    assert set(fit.grp).isdisjoint(set(te.grp)) and set(fit.bare).isdisjoint(set(te.bare))
                    s=Model(api,spec,threads).fit(fit).score(te)
                    e=te[['sample','Modified.Sequence','label']].assign(score=s,unit=u,fold=k)
                    parts.append(e.groupby(['unit','sample','Modified.Sequence'],as_index=False).agg(label=('label','first'),score=('score','max'),fold=('fold','first')))
            ents=pd.concat(parts,ignore_index=True);ents.to_parquet(f,index=False)
            print(f'{phase} {route} {tissue} {v} fitted in {time.time()-t0:.0f}s',flush=True)
        y=ents.label.values;s=ents.score.values
        r=dict(phase=phase,route=route,tissue=tissue,variant=v,runs=ents['sample'].nunique(),candidates=len(ents),confirmed=int(y.sum()),
               auc=roc_auc_score(y,s),pauc10=roc_auc_score(y,s,max_fpr=.1))
        for t in TARGETS:
            r[f'perfect_{t:g}']=int(sum(perfect(g.label.values,g.score.values,t) for _,g in ents.groupby('sample')))
            r[f'pooled_{t:g}']=perfect(y,s,t)
        rows.append(r)
    res=pd.DataFrame(rows);res.to_csv(out/'summary.csv',index=False)
    print(res.round(4).to_string(index=False),flush=True)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--route',choices=['FASTA','MBR'],required=True)
    ap.add_argument('--tissue',choices=TISSUES,default='Foie')
    ap.add_argument('--phase',choices=['dev','report','confirm'],default='dev')
    ap.add_argument('--variants',nargs='+',default=list(VARIANTS))
    ap.add_argument('--folds',type=int,default=5)
    ap.add_argument('--seed',type=int,default=42)
    ap.add_argument('--threads',type=int,default=4)
    a=ap.parse_args();os.chdir(ROOT)
    run(a.route,a.tissue,a.phase,a.variants,a.folds,a.seed,a.threads)

if __name__=='__main__':main()
