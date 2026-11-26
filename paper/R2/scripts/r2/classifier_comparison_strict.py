"""R2 Supplementary Figure S2: XGBoost vs RF / LR / MLP under the strict split.

Split, rows and features are those of strict_final_runner.py (FASTA route):
for each held-out donor the candidates (own 1% list removed) are dealt into five
gene families (seed 42); part k is scored by a model fitted on the training rows
(within: other donors of the tissue only; cross:
the other five tissues only) minus every row sharing a family with part k and
minus every row whose bare sequence contains or is contained in a part-k peptide.

XGBoost scores are read from the locked strict run (results/revision/strict_final_v3,
V1_raw, test.parquet), i.e. exactly the published model. RF / LR / MLP are
fitted here on the identical fold training sets (asserted via the training-row
count recorded in each UNIT.json and the fold assignment in test.parquet).

Hyperparameters for RF / LR / MLP: best trials of the R1 Optuna study
(30 TPE trials per model, Paper/model_comparison/optuna_fair_20260116_143101).
LR and MLP are wrapped in StandardScaler.

AUC per held-out donor on its candidate peptides (max score per sample-peptide),
averaged per tissue; the condition mean is the mean of the six tissue means.
"""
import argparse, json, os, sys, time
from pathlib import Path
for v in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ.setdefault(v,'1')
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE=Path(__file__).resolve().parent;REV=HERE.parent;ROOT=REV.parents[1]
sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(REV))
from strict_final_runner import Data, folds_of, SEED, FOLDS
from reproducible_model_api import ReproducibleModelAPI
from paper_tables import FEATURES
from validated_calibration import substring_overlap, peptide_entities, bare_sequence
from gene_disjoint_test import build_gene_groups
from final_standard_routes import TISSUES

STRICT=ROOT/'results/revision/strict_final_v3'
OUT=ROOT/'results/revision/r2_assets/classifier_comparison'
OPTUNA=dict(
    RF=dict(n_estimators=343,max_depth=24,min_samples_split=4,min_samples_leaf=2,max_features='sqrt',random_state=42),
    LR=dict(C=64.89877132084352,penalty='l2',max_iter=2000,random_state=42),
    MLP=dict(hidden_layer_sizes=(184,),alpha=0.000867315238142618,learning_rate_init=0.004659684931340491,
             max_iter=500,early_stopping=True,random_state=42))

def make(name,threads):
    if name=='RF':return RandomForestClassifier(**OPTUNA['RF'],n_jobs=threads)
    if name=='LR':return make_pipeline(StandardScaler(),LogisticRegression(**OPTUNA['LR']))
    return make_pipeline(StandardScaler(),MLPClassifier(**OPTUNA['MLP']))

def matrix(api,d,cols=None):
    x=api._make_advanced_features(d).replace([np.inf,-np.inf],np.nan).fillna(0).astype(np.float32)
    return x if cols is None else x.reindex(columns=cols,fill_value=0)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--mode',choices=['within','cross'],required=True)
    ap.add_argument('--tissue',choices=TISSUES,required=True)
    ap.add_argument('--fdr',type=int,choices=[20,50],required=True)
    ap.add_argument('--models',nargs='+',default=['RF','LR','MLP'])
    ap.add_argument('--threads',type=int,default=1)
    ap.add_argument('--max-units',type=int)
    a=ap.parse_args();os.chdir(ROOT)
    out=OUT/a.mode/a.tissue;out.mkdir(parents=True,exist_ok=True)
    api=ReproducibleModelAPI(threads=a.threads);api.feature_selection=FEATURES.copy()
    D=Data(api);units=[u for u in D.plan if u['tissue']==a.tissue][:a.max_units]
    others=[t for t in TISSUES if t!=a.tissue];t0=time.time();fdr=a.fdr
    todo=[u for u in units if not (out/f"{u['held_donor']}_fdr{fdr}.parquet").exists()]
    if not todo:return
    other=pd.concat([D.rows('FASTA',t,r,fdr)[0] for t in others for r in D.methods[t]],ignore_index=True) if a.mode=='cross' else None
    own={r:D.rows('FASTA',a.tissue,r,fdr) for r in D.methods[a.tissue]}
    for u in todo:
        unit=u['held_donor'];cell=STRICT/a.mode/'FASTA'/a.tissue/f'{unit}_fdr{fdr}'
        held=sorted({s['run'] for s in u['searches'] if s['role']=='test'})
        test=pd.concat([own[r][0] for r in held],ignore_index=True);test=test[~test.in_base].copy()
        if a.mode=='within':
            train=pd.concat([own[r][0] for r in D.methods[a.tissue] if r not in held],ignore_index=True)
        else:train=other
        rec=json.loads((cell/'UNIT.json').read_text())
        assert rec['training_rows']==len(train) and rec['test_rows']==len(test),(rec['training_rows'],len(train),rec['test_rows'],len(test))
        allrows=pd.concat([train,test],ignore_index=True)
        g=allrows[['Modified.Sequence','Genes','Protein.Group','Protein.Ids']].drop_duplicates().copy()
        g['Genes']=g['Genes'].astype(str).str.upper().replace('NAN','')
        pep2grp=build_gene_groups(g)
        for d in (train,test):
            d['grp']=d['Modified.Sequence'].map(pep2grp).values;d['bare']=d['Modified.Sequence'].map(bare_sequence).values
        tf=folds_of(test,SEED)
        xgb=pd.read_parquet(cell/'test.parquet')
        parts=[]
        for k in range(FOLDS):
            te=test[tf==k]
            if te.empty:continue
            fit=train[~train.grp.isin(set(te.grp))]
            fb=pd.unique(fit.bare);bad=set(fb[substring_overlap(fb,pd.unique(te.bare))])
            fit=fit[~fit.bare.isin(bad)]
            assert set(fit.grp).isdisjoint(set(te.grp)) and set(fit.bare).isdisjoint(set(te.bare))
            xf=matrix(api,fit);xt=matrix(api,te,list(xf.columns));ent=None
            for m in a.models:
                t1=time.time();s=make(m,a.threads).fit(xf.values,fit.label.values).predict_proba(xt.values)[:,1]
                e=peptide_entities(te,s).rename(columns={'score':m})
                ent=e if ent is None else ent.merge(e[['sample','Modified.Sequence',m]],on=['sample','Modified.Sequence'])
                print(f'  {a.mode} {a.tissue} {unit} FDR{fdr} fold{k} {m} {len(fit)} rows {time.time()-t1:.0f}s',flush=True)
            parts.append(ent.assign(fold=k))
        ents=pd.concat(parts,ignore_index=True)
        chk=ents.merge(xgb.rename(columns={'score':'XGBoost','fold':'xfold','label':'xlabel'}),on=['sample','Modified.Sequence'],how='outer',indicator=True)
        assert (chk._merge=='both').all() and (chk.fold==chk.xfold).all() and (chk.label==chk.xlabel).all(),'fold/entity mismatch with strict run'
        chk.drop(columns=['_merge','xfold','xlabel']).assign(unit=unit,tissue=a.tissue,mode=a.mode,fdr=fdr).to_parquet(out/f'{unit}_fdr{fdr}.parquet',index=False)
        print(f'DONE {a.mode} {a.tissue} {unit} FDR{fdr}; {time.time()-t0:.0f}s',flush=True)

if __name__=='__main__':main()
