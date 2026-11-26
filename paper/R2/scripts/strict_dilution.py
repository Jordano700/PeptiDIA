"""Astral HeLa dilution series (PXD064564) under the locked strict method.

Same inputs and design as ladder_loo_v5.py: per-file DIA-NN searches, FDR50 pool,
the three 10 ng injections define the reference (their per-file 1% union) and are
excluded from training and calibration, and each lower load is held out in turn
(its three injections together) with the other eight loads (24 runs) as training.
Locked method as strict_final_runner.py: published XGBoost parameters, raw score,
5-fold gene cross-fitting (seed 42) of the held-out load's candidates, point_G5
cutoff from the training loads only (own 1% rows kept in training, never scored
for calibration), targets 1/2/5/10%. V6's other-tissue rows do not exist for this
dataset: training uses the other loads only. As in ladder_loo_v5.py every fit is
capped at 150,000 rows (random, seed 42), drawn after the strict exclusions.
"""
import argparse, json, os, re, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(HERE))
from reproducible_model_api import ReproducibleModelAPI
from paper_tables import FEATURES
from validated_calibration import substring_overlap
from validated_calibration import thresholds, peptide_entities, bare_sequence
from gene_disjoint_test import build_gene_groups, substring_mask
from final_standard_routes import sha, write_json
from strict_model_eval import Model, VARIANTS
from strict_final_runner import folds_of, TARGETS, FOLDS, SEED

SEARCH=Path('/mnt/jordano/PXD064564_perfile');REF_PG=10000;CAP=150_000;POOL=50

def load_pg(run):
    m=re.search(r'_(\d+)pgHeLa',str(run));return int(m.group(1)) if m else None

def strict_score(api,threads,train,scored):
    fit=train[~train.grp.isin(set(scored.grp))]
    fb=pd.unique(fit.bare);bad=set(fb[substring_overlap(fb,pd.unique(scored.bare))])
    fit=fit[~fit.bare.isin(bad)]
    assert set(fit.grp).isdisjoint(set(scored.grp)) and set(fit.bare).isdisjoint(set(scored.bare))
    if len(fit)>CAP:fit=fit.sample(CAP,random_state=SEED)
    s=Model(api,VARIANTS['V6_alltissues'],threads).fit(fit).score(scored)
    return peptide_entities(scored,s)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--threads',type=int,default=4)
    ap.add_argument('--out',type=Path,default=ROOT/'results/revision/strict_final_v2/dilution')
    a=ap.parse_args();os.chdir(ROOT);out=a.out;out.mkdir(parents=True,exist_ok=True)
    f1,fp=SEARCH/'fdr1'/'report.parquet',SEARCH/f'fdr{POOL}'/'report.parquet'
    code={str(p):sha(p) for p in [Path(__file__),HERE/'strict_final_runner.py',HERE/'strict_model_eval.py']}
    if (out/'RUN.json').exists() and json.loads((out/'RUN.json').read_text())['code']!=code:raise RuntimeError('Code changed; use a new output')
    write_json(out/'RUN.json',{'method':__doc__,'code':code,'inputs':{str(f1):sha(f1),str(fp):sha(fp)},'cap':CAP,'pool_fdr':POOL,'training':'other loads only (no other-tissue rows exist)'})
    api=ReproducibleModelAPI(threads=a.threads);api.feature_selection=FEATURES.copy()
    base=pd.read_parquet(f1);pool=pd.read_parquet(fp)
    base=base[base['Q.Value']<=.01];pool=pool[pool['Q.Value']<=POOL/100]
    truth=set(base.loc[base.Run.map(load_pg)==REF_PG,'Modified.Sequence'])
    frames=[]
    for r,d in pool.groupby('Run'):
        if load_pg(r)==REF_PG:continue
        b=set(base.loc[base.Run==r,'Modified.Sequence'])
        d=d.copy();d['sample']=r;d['load_pg']=load_pg(r);d['n_base']=len(b)
        d['label']=d['Modified.Sequence'].isin(truth).astype(np.int8);d['in_base']=d['Modified.Sequence'].isin(b)
        frames.append(d)
    data=pd.concat(frames,ignore_index=True);del pool,frames
    g=data[['Modified.Sequence','Genes','Protein.Group','Protein.Ids']].drop_duplicates().copy()
    g['Genes']=g['Genes'].astype(str).str.upper().replace('NAN','')
    data['grp']=data['Modified.Sequence'].map(build_gene_groups(g)).values
    data['bare']=data['Modified.Sequence'].map(bare_sequence).values
    t0=time.time()
    for L in sorted(data.load_pg.unique()):
        cell=out/f'{L}pg'
        if (cell/'COMPLETE.json').exists():continue
        cell.mkdir(exist_ok=True)
        test=data[(data.load_pg==L)&~data.in_base];train=data[data.load_pg!=L];calrows=train[~train.in_base]
        tf=folds_of(test,SEED)
        scores=pd.concat([strict_score(api,a.threads,train,test[tf==k]).assign(fold=k) for k in range(FOLDS) if (tf==k).any()],ignore_index=True)
        cf=folds_of(calrows,SEED+1)
        cal=pd.concat([strict_score(api,a.threads,train,calrows[cf==j]).assign(fold=j) for j in range(FOLDS) if (cf==j).any()],ignore_index=True)
        cuts=thresholds(cal.label,cal.score,TARGETS)
        scores.to_parquet(cell/'test.parquet',index=False);cal.to_parquet(cell/'calibration.parquet',index=False)
        rows=[]
        for r,x in scores.groupby('sample'):
            nb=int(data.loc[data['sample']==r,'n_base'].iloc[0])
            for t,cut in cuts.items():
                acc=x[x.score>=cut]
                rows.append(dict(load_pg=L,run=r,target=t,threshold=cut,own_baseline=nb,candidates=len(x),ceiling=int(x.label.sum()),
                    accepted=len(acc),true=int(acc.label.sum())))
        pd.DataFrame(rows).to_csv(cell/'results.csv',index=False)
        write_json(cell/'COMPLETE.json',{'cuts':cuts,'train_rows':len(train),'calibration_rows':len(calrows),'test_rows':len(test)})
        print(f'COMPLETE dilution {L} pg; {time.time()-t0:.0f}s',flush=True)

if __name__=='__main__':main()
