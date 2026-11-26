"""MSFragger-DIA adapter under the locked strict method.

Inputs and features as msfragger_loo.py: the 56 MSFragger-DIA .pin files
(/mnt/jordano/msfragger_pin), best PSM per peptide per run, every informative
numeric .pin column (ExpMass and retentiontime dropped) plus the 41 sequence
descriptors, adapter XGBoost parameters, raw score, decoys never trained on.
Labels: the run's own long-gradient 1% reference; baseline: the same run's
DIA-NN 1% list (MSFragger has no FDR-controlled list of its own).

Locked strict method, as strict_final_runner.py: donors held out (heart
triplicates and repeated artery donors together), the held-out donor's targets
dealt into 5 gene folds (seed 42; components link peptides through any shared
protein accession or upper-cased gene symbol, mouse and human FASTA), each fold
scored by a model fitted without that fold's components and without contained
sequences (mods stripped, I=L). Training = the tissue's other donors only. point_G5 cutoff from the same-tissue
training donors (5 gene folds, seed 43). The test set is every MSFragger target
candidate, so calibration scores every training-donor candidate likewise.
Targets 1/2/5/10%.
"""
import argparse, json, os, re, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from xgboost import XGBClassifier

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(HERE))
from validated_calibration import substring_overlap
from validated_calibration import thresholds, bare_sequence
from gene_disjoint_test import substring_mask
from final_standard_routes import TISSUES, sha, write_json
from strict_final_runner import TARGETS, FOLDS, SEED
from msfragger_loo import ARCHIVE, P, strip, seq_features, annotation_union, protein_groups, gene_map, donor_of
from peptidia.core.peptide_validator_api import PeptideValidatorAPI

DROP={'SpecId','Label','ScanNr','Peptide','Proteins','pep','is_decoy','label','ExpMass','retentiontime','src_run','tissue','unit','in_base','bare','grp','sample'}

def load_all(api):
    frames=[];ann={}
    for t in TISSUES:
        for f in sorted((ARCHIVE/t).glob('*.pin')):
            r=f.stem;pin=pd.read_csv(f,sep='\t',low_memory=False)
            pin['pep']=pin['Peptide'].map(strip);pin['is_decoy']=pin['Label']==-1
            for k,v in annotation_union(pin).items():ann.setdefault(k,set()).update(v)
            pin=pin.sort_values('hyperscore',ascending=False).drop_duplicates(['pep','is_decoy'])
            m=f'{t}_{r}';truth={strip(x) for x in api._load_ground_truth_peptides(m)};base={strip(x) for x in api._load_baseline_peptides(m)}
            pin['label']=(pin.pep.isin(truth)&~pin.is_decoy).astype(int);pin['in_base']=pin.pep.isin(base)
            pin['sample']=m;pin['src_run']=r;pin['tissue']=t;pin['unit']=f'{t}_{donor_of(r)}';pin['n_base']=len(base)
            frames.append(pin)
    d=pd.concat(frames,ignore_index=True)
    genes={}
    for t in ('Foie','Coeur'):genes.update({k:v.upper() for k,v in gene_map(t).items()})
    peps=pd.unique(d.pep)
    grp=protein_groups(pd.DataFrame({'pep':peps,'Proteins':['\t'.join(sorted(ann.get(x,set()))) for x in peps]}),genes=genes)
    d['grp']=d.pep.map(lambda x:str(grp[x]));d['bare']=d.pep.map(bare_sequence)
    sf=seq_features(list(pd.unique(d.pep)));sf['pep']=pd.unique(d.pep)
    d=d.merge(sf,on='pep',how='left',validate='many_to_one')
    cand=[c for c in d.columns if c not in DROP and c not in sf.columns and pd.api.types.is_numeric_dtype(d[c]) and c!='n_base']
    feat=[c for c in cand if d[c].nunique(dropna=False)>1]
    return d,feat

SEQ=[f'aa_count_{a}' for a in 'ACDEFGHIKLMNPQRSTVWY']+[f'aa_freq_{a}' for a in 'ACDEFGHIKLMNPQRSTVWY']+['sequence_length']

def X(d,feat):
    return d[feat+SEQ].astype(np.float32)

def strict_fit(train,scored,feat):
    fit=train[~train.grp.isin(set(scored.grp))]
    fb=pd.unique(fit.bare);bad=set(fb[substring_overlap(fb,pd.unique(scored.bare))])
    fit=fit[~fit.bare.isin(bad)]
    assert set(fit.grp).isdisjoint(set(scored.grp)) and set(fit.bare).isdisjoint(set(scored.bare))
    m=XGBClassifier(**dict(P,device='cuda',n_jobs=4));m.fit(X(fit,feat),fit.label.values);return m

def folds(frame,seed):
    g=sorted(frame.grp.unique());o=np.random.default_rng(seed).permutation(len(g))
    return frame.grp.map({g[i]:j%FOLDS for j,i in enumerate(o)}).values

MOKAPOT=ROOT/'results/revision/strict_final_v3/msfragger/mokapot'

def add_protein_features(d,feat):
    """Run-level evidence analogous to DIA-NN's peptide q-value and protein-group scores, computed per run
    from MSFragger-DIA's own Percolator (mokapot) results, without labels or long-gradient data:
    msf_q / msf_score: the candidate's own Percolator q-value and score (best over its PSM strings);
    sib_conf: number of other peptides of the same protein family in the same run with q <= 1%;
    sib_best: best Percolator score among the other peptides of that family in the run."""
    q=[]
    for f in sorted(MOKAPOT.glob('*.tsv')):
        p=pd.read_csv(f,sep='\t');p['pep']=p.Peptide.map(strip)
        q.append(p.groupby('pep',as_index=False).agg(msf_q=('q','min'),msf_score=('mokapot score','max')).assign(sample=f.stem))
    q=pd.concat(q,ignore_index=True)
    d=d.merge(q,on=['sample','pep'],how='left',validate='many_to_one')
    lo=float(q.msf_score.min())
    d['msf_q']=d.msf_q.fillna(1.0);d['msf_score']=d.msf_score.fillna(lo)
    t=d[~d.is_decoy].drop_duplicates(['sample','pep'])[['sample','pep','grp','msf_q','msf_score']]
    g=t.assign(conf=(t.msf_q<=.01).astype(int)).groupby(['sample','grp']).agg(n_conf=('conf','sum'),
        best=('msf_score','max'),second=('msf_score',lambda v:v.nlargest(2).iloc[-1] if len(v)>1 else lo),n=('pep','size')).reset_index()
    d=d.merge(g,on=['sample','grp'],how='left')
    own_conf=(d.msf_q<=.01).astype(int)*(~d.is_decoy)
    d['sib_conf']=(d.n_conf.fillna(0)-own_conf).clip(lower=0)
    is_best=(d.msf_score>=d.best)&(~d.is_decoy)
    d['sib_best']=np.where(d.n.fillna(0)>1,np.where(is_best,d.second,d.best),lo)
    d['sib_best']=d.sib_best.fillna(lo)
    d=d.drop(columns=['n_conf','best','second','n'])
    return d,feat+['msf_q','msf_score','sib_conf','sib_best']

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--tissues',nargs='+',default=TISSUES)
    ap.add_argument('--out',type=Path,default=ROOT/'results/revision/strict_final_v3/msfragger')
    ap.add_argument('--protein-features',action='store_true',help='add Percolator (mokapot) and sibling-peptide features')
    a=ap.parse_args();os.chdir(ROOT);a.out.mkdir(parents=True,exist_ok=True)
    code={str(p):sha(p) for p in [Path(__file__),HERE/'msfragger_loo.py',HERE/'strict_final_runner.py']}
    if (a.out/'RUN.json').exists() and json.loads((a.out/'RUN.json').read_text())['code']!=code:raise RuntimeError('Code changed; use a new output')
    write_json(a.out/'RUN.json',{'method':__doc__,'code':code,'params':P})
    d,feat=load_all(PeptideValidatorAPI())
    if a.protein_features:d,feat=add_protein_features(d,feat)
    write_json(a.out/'FEATURES.json',{'pin_features':feat,'sequence_features':41})
    t0=time.time()
    for t in a.tissues:
        own=d[d.tissue==t]
        for u in sorted(own.unit.unique()):
            cell=a.out/t/u
            if (cell/'COMPLETE.json').exists():continue
            cell.mkdir(parents=True,exist_ok=True)
            train=own[(own.unit!=u)&~own.is_decoy];test=own[own.unit==u]
            calrows=own[(own.unit!=u)&~own.is_decoy]
            parts=[];tf=folds(test,SEED)
            for k in range(FOLDS):
                sc=test[tf==k]
                if sc.empty:continue
                m=strict_fit(train,sc,feat)
                parts.append(sc[['sample','pep','is_decoy','label','in_base']].assign(score=m.predict_proba(X(sc,feat))[:,1],fold=k))
            scores=pd.concat(parts,ignore_index=True)
            cf=folds(calrows,SEED+1);cal=[]
            for j in range(FOLDS):
                c=calrows[cf==j]
                if c.empty:continue
                m=strict_fit(train,c,feat);cal.append(c[['sample','pep','label']].assign(score=m.predict_proba(X(c,feat))[:,1],fold=j))
            cal=pd.concat(cal,ignore_index=True)
            cuts=thresholds(cal.label,cal.score,TARGETS)
            scores.to_parquet(cell/'test.parquet',index=False);cal.to_parquet(cell/'calibration.parquet',index=False)
            rows=[]
            for smp,x in scores.groupby('sample'):
                nb=int(own.loc[own['sample']==smp,'n_base'].iloc[0])
                for tt,cut in cuts.items():
                    acc=x[(x.score>=cut)&~x.is_decoy];dc=x[(x.score>=cut)&x.is_decoy];new=acc[~acc.in_base]
                    rows.append(dict(tissue=t,unit=u,sample=smp,target=tt,threshold=cut,diann_baseline=nb,
                        candidates=int((~x.is_decoy).sum()),ceiling=int(x.label.sum()),accepted=len(acc),true=int(acc.label.sum()),
                        beyond_diann=len(new),beyond_diann_true=int(new.label.sum()),decoys_accepted=len(dc)))
            pd.DataFrame(rows).to_csv(cell/'results.csv',index=False)
            write_json(cell/'COMPLETE.json',{'cuts':cuts,'train_rows':len(train),'calibration_rows':len(calrows)})
            print(f'COMPLETE msfragger {t} {u}; {time.time()-t0:.0f}s',flush=True)

if __name__=='__main__':main()
