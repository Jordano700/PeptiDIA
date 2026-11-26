"""Decoy diagnostic scored by the same fold models as the strict v2 grid.

The first decoy runs (strict_followup.py decoy, strict_decoy_routes.py) added the
decoy rows before building gene groups, so target folds, training exclusions and
therefore the fitted models differed from the grid whose cutoffs they applied.
Here groups and folds are built from training rows and target candidates only,
exactly as strict_final_runner.py does, so the five fold models are the grid's.
Each decoy is then placed in the fold of the target group it shares a gene,
protein group or accession with (if several, the lowest fold; if none, a fold
fixed by its sequence) and scored by that fold's model. Decoys are never trained
on. Target acceptance is compared with the grid cell to confirm the models match.
"""
import argparse, json, os, sys, time, zlib
from pathlib import Path
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(HERE))
from reproducible_model_api import ReproducibleModelAPI
from paper_tables import FEATURES
from final_standard_routes import TISSUES, sha, write_json
from gene_disjoint_test import build_gene_groups
from strict_final_runner import Data, VARIANT, FOLDS
from strict_followup import train_rows, annotate, fold_models, cuts_of
import strict_followup, strict_decoy_routes

GRID=ROOT/'results/revision/strict_final_v3'

def decoy_folds(train,targets,decoys,target_fold):
    """Fold for each decoy: the fold of a target group it links to, else fixed by sequence."""
    cols=['Modified.Sequence','Genes','Protein.Group','Protein.Ids']
    tg=targets[cols].assign(Decoy=0);dc=decoys[cols].assign(Decoy=1)
    dc['Modified.Sequence']='DECOY::'+dc['Modified.Sequence']
    g=pd.concat([tg,dc],ignore_index=True).drop_duplicates()
    g['Genes']=g['Genes'].astype(str).str.upper().replace('NAN','')
    joint=build_gene_groups(g)
    comp_fold={}
    for pep,f in target_fold.items():
        c=joint.get(pep)
        if c is not None:comp_fold[c]=min(f,comp_fold.get(c,FOLDS))
    seqs=decoys['Modified.Sequence']
    return np.array([comp_fold.get(joint['DECOY::'+s],zlib.crc32(s.encode())%FOLDS) for s in seqs])

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--mode',choices=['within','cross'],required=True)
    ap.add_argument('--route',choices=['FASTA','MBR','LIBRARY'],required=True)
    ap.add_argument('--tissue',choices=TISSUES,required=True)
    ap.add_argument('--fdr',type=int,nargs='+',default=[20,50],choices=[20,50])
    ap.add_argument('--threads',type=int,default=4)
    ap.add_argument('--max-units',type=int)
    a=ap.parse_args();os.chdir(ROOT)
    out=GRID/'decoy_consistent'/a.mode/a.route/a.tissue;out.mkdir(parents=True,exist_ok=True)
    tracked=[Path(__file__),HERE/'strict_followup.py',HERE/'strict_decoy_routes.py',HERE/'strict_final_runner.py',HERE/'strict_model_eval.py']
    code={str(p):sha(p) for p in tracked}
    if (out/'RUN.json').exists() and json.loads((out/'RUN.json').read_text())['code']!=code:raise RuntimeError('Code changed; use a new output')
    write_json(out/'RUN.json',{'method':__doc__,'arguments':vars(a),'variant':VARIANT,'code':code})
    api=ReproducibleModelAPI(threads=a.threads);api.feature_selection=FEATURES.copy()
    D=Data(api);units=[u for u in D.plan if u['tissue']==a.tissue][:a.max_units]
    others=[t for t in TISSUES if t!=a.tissue];t0=time.time()
    for fdr in a.fdr:
        other=None
        for u in units:
            name=u['held_donor'];cell=out/f'{name}_fdr{fdr}';gcell=GRID/a.mode/a.route/a.tissue/f'{name}_fdr{fdr}'
            if (cell/'COMPLETE.json').exists():continue
            cell.mkdir(exist_ok=True)
            if other is None and a.mode=='cross':other=pd.concat([D.rows(a.route,t,r,fdr)[0] for t in others for r in D.methods[t]],ignore_index=True)
            train,held=train_rows(D,a.mode,a.route,a.tissue,u,fdr,other)
            cuts=cuts_of(a.mode,a.route,a.tissue,name,fdr)
            if a.route=='FASTA':test=strict_followup.decoy_test(D,a.tissue,held,fdr)
            else:test=strict_decoy_routes.decoy_test(D,a.route,a.tissue,u,held,fdr)
            targets=test[test.Decoy==0].copy();decoys=test[test.Decoy==1].copy()
            train=train.copy();annotate([train,targets])
            parts=[];target_fold={}
            for k,model,te in fold_models(api,a.threads,train,targets):
                target_fold.update({p:k for p in te['Modified.Sequence']})
                parts.append(te.assign(score=model.score(te),fold=k))
                if k==0:models={};gains=[]
                models[k]=model
                g=model.m.get_booster().get_score(importance_type='gain')
                gains.append(pd.DataFrame({'feature':list(g),'gain':list(g.values())}).assign(fold=k))
            decoys['fold']=decoy_folds(train,targets,decoys,target_fold)
            for k,x in decoys.groupby('fold'):parts.append(x.assign(score=models[k].score(x)))
            sc=pd.concat(parts,ignore_index=True)
            sc=sc[['sample','Modified.Sequence','label','Decoy','fold','score']].groupby(['sample','Modified.Sequence','Decoy'],as_index=False).agg(label=('label','first'),fold=('fold','first'),score=('score','max'))
            sc.to_parquet(cell/'scores.parquet',index=False)
            pd.concat(gains,ignore_index=True).to_csv(cell/'importance.csv',index=False)
            gt=pd.read_parquet(gcell/'test.parquet')
            rows=[]
            for smp,x in sc.groupby('sample'):
                g=gt[gt['sample']==smp]
                for t,cut in cuts.items():
                    acc=x[x.score>=cut];tg=acc[acc.Decoy==0];dc=acc[acc.Decoy==1]
                    gacc=set(g[g.score>=cut]['Modified.Sequence']);macc=set(tg['Modified.Sequence'])
                    rows.append(dict(mode=a.mode,route=a.route,tissue=a.tissue,unit=name,sample=smp,fdr=fdr,target=t,threshold=cut,
                        accepted_targets=len(tg),accepted_decoys=len(dc),true=int(tg.label.sum()),
                        decoys_per_100=100*len(dc)/len(tg) if len(tg) else np.nan,
                        grid_accepted=len(gacc),accepted_differ_from_grid=len(gacc^macc)))
            pd.DataFrame(rows).to_csv(cell/'results.csv',index=False)
            write_json(cell/'COMPLETE.json',{'held_runs':held,'cuts':cuts,'targets':len(targets),'decoys':len(decoys)})
            print(f'COMPLETE decoy_consistent {a.mode} {a.route} {a.tissue} {name} FDR{fdr}; {time.time()-t0:.0f}s',flush=True)

if __name__=='__main__':main()
