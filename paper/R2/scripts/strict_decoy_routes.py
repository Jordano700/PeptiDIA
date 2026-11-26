"""Decoy diagnostic for the MBR and empirical-library routes of the locked strict grid.

Same as the library-free decoy analysis in strict_followup.py, with only the
scored candidate set changed: the held-out runs' MBR and donor-excluded library
searches repeated with --report-decoys (decoy_route_searches.sh), outputs in
results/revision/decoy_mbr_<Tissue>/B<N> and results/revision/decoy_library/<unit>.
The route's own 1% list (from the original search, as in the grid) is removed
from the targets; decoys are kept, scored and never trained on. The five strict
test-fold V6 models are refitted on the grid's training rows, and the locked
point_G5 cutoffs are read from the corrected v2 grid cell (UNIT.json); fold
models use the v2 containment rule (substring_overlap, anywhere in the sequence).
Units whose v2 grid cell is not complete yet are skipped (rerun later; resumable).
Reported: decoys per accepted target record, by target.
"""
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(HERE))
from reproducible_model_api import ReproducibleModelAPI
from paper_tables import FEATURES
from final_standard_routes import TISSUES, exact_run, sha, write_json
from strict_final_runner import Data, VARIANT
from strict_followup import train_rows, annotate, fold_models, cuts_of

GRID=ROOT/'results/revision/strict_final_v3'
R=ROOT/'results/revision'

def decoy_report(route,tissue,unit,run,fdr):
    if route=='MBR':
        d=pd.read_parquet(R/f'decoy_mbr_{tissue}/B{fdr}/report.parquet');return exact_run(d,tissue,run)
    d=pd.read_parquet(R/f"decoy_library/{unit['held_donor']}/{run}_fdr{fdr}/report.parquet");return exact_run(d,tissue,run)

def decoy_test(D,route,tissue,unit,held,fdr):
    out=[]
    for r in held:
        m=D.methods[tissue][r]
        base=D.rows(route,tissue,r,fdr,unit=unit if route=='LIBRARY' else None)[1]
        d=decoy_report(route,tissue,unit,r,fdr);d=d[d['Q.Value']<=fdr/100].copy()
        if not (d.Decoy==1).any():raise ValueError(f'no decoys reported for {route} {m}')
        d=d[(d.Decoy==1)|~d['Modified.Sequence'].isin(base)].copy()
        d['sample']=m;d['run']=r;d['tissue']=tissue
        d['label']=np.where(d.Decoy==1,0,d['Modified.Sequence'].isin(D.reference(m))).astype(np.int8)
        out.append(d)
    return pd.concat(out,ignore_index=True)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--mode',choices=['within','cross'],required=True)
    ap.add_argument('--route',choices=['MBR','LIBRARY'],required=True)
    ap.add_argument('--tissue',choices=TISSUES,required=True)
    ap.add_argument('--fdr',type=int,nargs='+',default=[20,50],choices=[20,50])
    ap.add_argument('--threads',type=int,default=4)
    ap.add_argument('--max-units',type=int)
    a=ap.parse_args();os.chdir(ROOT)
    out=GRID/'decoy'/a.mode/a.route/a.tissue;out.mkdir(parents=True,exist_ok=True)
    tracked=[Path(__file__),HERE/'strict_followup.py',HERE/'strict_final_runner.py',HERE/'strict_model_eval.py']
    code={str(p):sha(p) for p in tracked}
    if (out/'RUN.json').exists() and json.loads((out/'RUN.json').read_text())['code']!=code:raise RuntimeError('Code changed; use a new output')
    write_json(out/'RUN.json',{'method':__doc__,'arguments':vars(a),'variant':VARIANT,'code':code,'cutoffs':'read from the strict_final grid cell UNIT.json'})
    api=ReproducibleModelAPI(threads=a.threads);api.feature_selection=FEATURES.copy()
    D=Data(api);units=[u for u in D.plan if u['tissue']==a.tissue][:a.max_units]
    others=[t for t in TISSUES if t!=a.tissue];t0=time.time()
    for fdr in a.fdr:
        other=None
        for u in units:
            name=u['held_donor'];cell=out/f'{name}_fdr{fdr}'
            if (cell/'COMPLETE.json').exists():continue
            if not (GRID/a.mode/a.route/a.tissue/f'{name}_fdr{fdr}'/'COMPLETE.json').exists():
                print(f'WAIT grid cell {a.mode} {a.route} {a.tissue} {name} FDR{fdr} not complete',flush=True);continue
            cell.mkdir(exist_ok=True)
            if other is None:other=pd.concat([D.rows(a.route,t,r,fdr)[0] for t in others for r in D.methods[t]],ignore_index=True)
            train,held=train_rows(D,a.mode,a.route,a.tissue,u,fdr,other)
            cuts=cuts_of(a.mode,a.route,a.tissue,name,fdr)
            test=decoy_test(D,a.route,a.tissue,u,held,fdr)
            train=train.copy();annotate([train,test])
            parts=[]
            for k,model,te in fold_models(api,a.threads,train,test):
                s=model.score(te)
                parts.append(te[['sample','Modified.Sequence','label','Decoy']].assign(score=s).groupby(['sample','Modified.Sequence','Decoy'],as_index=False).agg(label=('label','first'),score=('score','max')).assign(fold=k))
            sc=pd.concat(parts,ignore_index=True);sc.to_parquet(cell/'scores.parquet',index=False)
            rows=[]
            for smp,x in sc.groupby('sample'):
                for t,cut in cuts.items():
                    acc=x[x.score>=cut];tg=acc[acc.Decoy==0];dc=acc[acc.Decoy==1]
                    rows.append(dict(mode=a.mode,route=a.route,tissue=a.tissue,unit=name,sample=smp,fdr=fdr,target=t,threshold=cut,
                        accepted_targets=len(tg),accepted_decoys=len(dc),true=int(tg.label.sum()),
                        decoys_per_target_pct=100*len(dc)/len(tg) if len(tg) else np.nan,
                        rdr=100*(len(tg)-tg.label.sum())/len(tg) if len(tg) else np.nan))
            pd.DataFrame(rows).to_csv(cell/'results.csv',index=False)
            write_json(cell/'COMPLETE.json',{'held_runs':held,'cuts':cuts,'test_rows':len(test),'decoy_rows':int((test.Decoy==1).sum())})
            print(f'COMPLETE decoy {a.mode} {a.route} {a.tissue} {name} FDR{fdr}; {time.time()-t0:.0f}s',flush=True)

if __name__=='__main__':main()
