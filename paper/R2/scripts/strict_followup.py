"""Entrapment and decoy diagnostics for the locked strict grid (strict_final_runner.py).

Nothing is tuned here. For every held-out donor the five strict test-fold
models are refitted on exactly the training rows the grid used (same loader,
same route, pool, mode and gene rules), and the locked point_G5 cutoffs are
read from that donor's grid cell (UNIT.json). Only the scored candidate set
changes:
  entrapment  the held-out runs re-searched against target + shuffled-entrapment
              proteins (results/revision/entrap_<tissue>; FDR50 pool only).
              Matched clean training: no entrapment row is ever trained on.
              Reported per target: N accepted additions, E entrapment hits,
              FDP estimate 100*2E/N (1:1 equal-opportunity assumption).
              LIBRARY: only the one-donor pilot per tissue that exists (E4/E7).
  decoy       the held-out runs' per-file FASTA searches with DIA-NN decoys
              reported (results/revision/decoy_<tissue>/runs); decoys are scored,
              never trained on. Reported: decoys per accepted target record.
              Each fold model's gain importances are saved (strict Table S7).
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
from validated_calibration import substring_overlap
from validated_calibration import peptide_entities, bare_sequence
from gene_disjoint_test import build_gene_groups, substring_mask
from final_standard_routes import TISSUES, nondecoy, exact_run, sha, write_json
from strict_model_eval import Model, VARIANTS
from strict_final_runner import Data, folds_of, VARIANT, TARGETS, FOLDS, SEED
from entrapment_validated import entities_with_entrapment
from entrapment_annotation_policy import separate_ambiguous

GRID=ROOT/'results/revision/strict_final_v3'

def train_rows(D,mode,route,tissue,unit,fdr,other):
    held=sorted({s['run'] for s in unit['searches'] if s['role']=='test'})
    if mode=='cross':return other,held
    own=[D.rows(route,tissue,r,fdr,unit=unit if route=='LIBRARY' else None)[0] for r in D.methods[tissue] if r not in held]
    return pd.concat(own,ignore_index=True),held

def annotate(frames):
    g=pd.concat([f[['Modified.Sequence','Genes','Protein.Group','Protein.Ids']] for f in frames],ignore_index=True).drop_duplicates()
    g['Genes']=g['Genes'].astype(str).str.upper().replace('NAN','')
    pep2grp=build_gene_groups(g)
    for f in frames:f['grp']=f['Modified.Sequence'].map(pep2grp).values;f['bare']=f['Modified.Sequence'].map(bare_sequence).values

def fold_models(api,threads,train,test):
    """Yield (fold, fitted Model, test rows of that fold), strict against the fold."""
    tf=folds_of(test,SEED)
    for k in range(FOLDS):
        te=test[tf==k]
        if te.empty:continue
        fit=train[~train.grp.isin(set(te.grp))]
        fb=pd.unique(fit.bare);bad=set(fb[substring_overlap(fb,pd.unique(te.bare))])
        fit=fit[~fit.bare.isin(bad)]
        assert set(fit.grp).isdisjoint(set(te.grp)) and set(fit.bare).isdisjoint(set(te.bare))
        yield k,Model(api,VARIANTS[VARIANT],threads).fit(fit),te

def cuts_of(mode,route,tissue,unit,fdr):
    u=json.loads((GRID/mode/route/tissue/f'{unit}_fdr{fdr}'/'UNIT.json').read_text())
    return {float(k):v for k,v in u['cuts'].items()}

def entrapment_test(D,route,tissue,held,unit_name):
    ed=ROOT/f'results/revision/entrap_{tissue}'
    bdir,pdir={'FASTA':('E1_baseline','E2_pool50'),'MBR':('E5_mbr_fdr1','E6_mbr_fdr50'),'LIBRARY':('E4_libsearch','E7_libpool50')}[route]
    breport=pd.read_parquet(ed/bdir/'report.parquet');preport=pd.read_parquet(ed/pdir/'report.parquet')
    parts=[];bases=[];excl=[]
    for r in held:
        m=D.methods[tissue][r];run=m[len(tissue)+1:]
        b=breport[breport.Run.astype(str).str.endswith(run)].copy();p=preport[preport.Run.astype(str).str.endswith(run)].copy()
        if b.empty or p.empty:raise ValueError(f'missing entrapment run {run}')
        if 'Decoy' in p:p=p[p.Decoy==0];b=b[b.Decoy==0]
        b=b[b['Q.Value']<=.01];p=p[p['Q.Value']<=.5]
        truth=D.reference(m);orig=set(b['Modified.Sequence'])
        for f in (b,p):f['sample']=m;f['run']=r;f['tissue']=tissue;f['label']=f['Modified.Sequence'].isin(truth).astype(np.int8)
        clean,x=separate_ambiguous(pd.concat([p.assign(_scope='candidate'),b.assign(_scope='baseline')],ignore_index=True))
        x['unit']=unit_name;excl.append(x)
        p=clean[clean._scope=='candidate'].drop(columns='_scope');p=p[~p['Modified.Sequence'].isin(orig)].copy()
        parts.append(p);bases.append(clean[clean._scope=='baseline'].drop(columns='_scope'))
    return pd.concat(parts,ignore_index=True),pd.concat(bases,ignore_index=True),pd.concat(excl,ignore_index=True)

def decoy_test(D,tissue,held,fdr):
    out=[]
    for r in held:
        m=D.methods[tissue][r]
        f=next((ROOT/f'results/revision/decoy_{tissue}/runs').glob(f'*{tissue}_{r}/report.parquet'),None)
        if f is None:raise ValueError(f'missing decoy search {m}')
        d=pd.read_parquet(f);d=d[d['Q.Value']<=fdr/100].copy()
        base=D.diann_baseline(m)
        d=d[(d.Decoy==1)|~d['Modified.Sequence'].isin(base)].copy()
        d['sample']=m;d['run']=r;d['tissue']=tissue
        d['label']=np.where(d.Decoy==1,0,d['Modified.Sequence'].isin(D.reference(m))).astype(np.int8)
        out.append(d)
    return pd.concat(out,ignore_index=True)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--analysis',choices=['entrapment','decoy'],required=True)
    ap.add_argument('--mode',choices=['within','cross'],default='within')
    ap.add_argument('--route',choices=['FASTA','MBR','LIBRARY'],default='FASTA')
    ap.add_argument('--tissue',choices=TISSUES,required=True)
    ap.add_argument('--fdr',type=int,nargs='+',default=[50],choices=[20,50])
    ap.add_argument('--threads',type=int,default=4)
    ap.add_argument('--max-units',type=int)
    a=ap.parse_args();os.chdir(ROOT)
    if a.analysis=='entrapment' and (a.mode!='within' or a.fdr!=[50]):raise SystemExit('entrapment searches exist for the within-tissue FDR50 pool only')
    if a.analysis=='decoy' and a.route!='FASTA':raise SystemExit('decoy searches exist for the library-free route only')
    out=GRID/a.analysis/a.mode/a.route/a.tissue;out.mkdir(parents=True,exist_ok=True)
    tracked=[Path(__file__),HERE/'strict_final_runner.py',HERE/'strict_model_eval.py',HERE/'entrapment_validated.py',HERE/'entrapment_annotation_policy.py']
    code={str(p):sha(p) for p in tracked}
    if (out/'RUN.json').exists() and json.loads((out/'RUN.json').read_text())['code']!=code:raise RuntimeError('Code changed; use a new output')
    write_json(out/'RUN.json',{'method':__doc__,'arguments':vars(a),'variant':VARIANT,'code':code,'cutoffs':'read from the strict_final grid cell UNIT.json'})
    api=ReproducibleModelAPI(threads=a.threads);api.feature_selection=FEATURES.copy()
    D=Data(api);units=[u for u in D.plan if u['tissue']==a.tissue]
    if a.analysis=='entrapment' and a.route=='LIBRARY':
        pilot=(ROOT/f'results/revision/entrap_{a.tissue}/held_out_id.txt').read_text().split()
        units=[u for u in units if {s['run'] for s in u['searches'] if s['role']=='test'}&set(pilot)]
    units=units[:a.max_units]
    others=[t for t in TISSUES if t!=a.tissue];t0=time.time()
    for fdr in a.fdr:
        other=None
        for u in units:
            name=u['held_donor'];cell=out/f'{name}_fdr{fdr}'
            if (cell/'COMPLETE.json').exists():continue
            cell.mkdir(exist_ok=True)
            if other is None and a.mode=='cross':other=pd.concat([D.rows(a.route,t,r,fdr)[0] for t in others for r in D.methods[t]],ignore_index=True)
            train,held=train_rows(D,a.mode,a.route,a.tissue,u,fdr,other)
            cuts=cuts_of(a.mode,a.route,a.tissue,name,fdr)
            if a.analysis=='entrapment':
                test,base,excl=entrapment_test(D,a.route,a.tissue,held,name);excl.to_csv(cell/'ambiguous_excluded.csv',index=False)
            else:
                test=decoy_test(D,a.tissue,held,fdr)
            train=train.copy();annotate([train,test])
            parts=[];gains=[]
            for k,model,te in fold_models(api,a.threads,train,test):
                s=model.score(te)
                if a.analysis=='entrapment':e=entities_with_entrapment(te,s)
                else:
                    e=te[['sample','Modified.Sequence','label','Decoy']].assign(score=s).groupby(['sample','Modified.Sequence','Decoy'],as_index=False).agg(label=('label','first'),score=('score','max'))
                    g=model.m.get_booster().get_score(importance_type='gain')
                    gains.append(pd.DataFrame({'feature':list(g),'gain':list(g.values())}).assign(fold=k))
                parts.append(e.assign(fold=k))
            sc=pd.concat(parts,ignore_index=True);sc.to_parquet(cell/'scores.parquet',index=False)
            if gains:pd.concat(gains,ignore_index=True).to_csv(cell/'importance.csv',index=False)
            rows=[]
            for smp,x in sc.groupby('sample'):
                for t,cut in cuts.items():
                    acc=x[x.score>=cut]
                    if a.analysis=='entrapment':
                        n,e=len(acc),int(acc.entrapment.sum());tp=int(acc.label.sum())
                        rows.append(dict(route=a.route,tissue=a.tissue,unit=name,sample=smp,fdr=fdr,target=t,threshold=cut,
                            accepted=n,entrapment=e,true=tp,fdp_2e_over_n=200*e/n if n else np.nan,rdr=100*(n-tp)/n if n else np.nan))
                    else:
                        tg=acc[acc.Decoy==0];dc=acc[acc.Decoy==1]
                        rows.append(dict(mode=a.mode,tissue=a.tissue,unit=name,sample=smp,fdr=fdr,target=t,threshold=cut,
                            accepted_targets=len(tg),accepted_decoys=len(dc),true=int(tg.label.sum()),
                            decoys_per_target_pct=100*len(dc)/len(tg) if len(tg) else np.nan,
                            rdr=100*(len(tg)-tg.label.sum())/len(tg) if len(tg) else np.nan))
            pd.DataFrame(rows).to_csv(cell/'results.csv',index=False)
            write_json(cell/'COMPLETE.json',{'held_runs':held,'cuts':cuts,'test_rows':len(test)})
            print(f'COMPLETE {a.analysis} {a.mode} {a.route} {a.tissue} {name} FDR{fdr}; {time.time()-t0:.0f}s',flush=True)

if __name__=='__main__':main()
