"""Locked strict rerun for the revised manuscript. No tuning happens here.

Method (fixed before this run; chosen on liver, confirmed once on Ileon):
  model     V1_raw from strict_model_eval.py: published XGBoost parameters,
            raw score (no isotonic wrapper). Within mode: training rows from the
            target tissue's other donors only. Cross mode: all runs of the other
            five tissues only. (v3: v2 also added the other five tissues to
            within-mode training; removed so within and cross are separate.)
  split     5-fold gene cross-fitting, seed 42: the held-out donor's candidates are
            dealt into five gene folds; fold k is scored by a model fitted on rows
            sharing no peptide, gene (upper-cased), protein group or accession
            with fold k, and neither containing nor contained in a fold-k peptide
            after stripping modifications and setting I=L
  cutoff    point_G5: training-donor candidates (each run's own 1% list never
            scored) dealt into five gene folds (seed 43), each scored by a model
            that never saw its genes; one cutoff per target on the pooled scores,
            the largest set whose measured RDR is <= target
  targets   1%, 2%, 5%, 10%
Inputs are resolved as in final_standard_routes.py. LIBRARY rows for the target
tissue come from that unit's donor-excluded searches (test and train roles);
other-tissue LIBRARY rows (cross mode training rows)
come from each run's own unit, where it is the test run.
Each held-out run is scored and reported separately; donors with several runs
(Heart, two Artery specimens) are held out and gene-folded together.
"""
import argparse, hashlib, json, os, platform, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(HERE))
from peptidia.core.dataset_utils import get_all_available_methods, get_files_for_configured_method, discover_available_files_by_dataset
from reproducible_model_api import ReproducibleModelAPI
from paper_tables import FEATURES
from validated_calibration import substring_overlap
from validated_calibration import thresholds, peptide_entities, bare_sequence
from gene_disjoint_test import build_gene_groups, substring_mask
from final_standard_routes import TISSUES, PLAN, nondecoy, exact_run, sha, write_json
from strict_model_eval import Model, VARIANTS

VARIANT='V1_raw';TARGETS=[1.,2.,5.,10.];FOLDS=5;SEED=42

class Data:
    def __init__(self,api):
        self.api=api;self.disc=discover_available_files_by_dataset();self.plan=json.loads(PLAN.read_text())['units']
        self.methods={t:{m.split('_'+t+'_')[-1]:m for m in get_all_available_methods() if m.split('_')[0]==t} for t in TISSUES}
        self.ref={};self.base={};self.mbr={}
    def reference(self,m):
        if m not in self.ref:self.ref[m]=set(nondecoy(pd.concat([pd.read_parquet(p) for p in self.api._get_matching_ground_truth_files(m,self.disc)]))['Modified.Sequence'])
        return self.ref[m]
    def diann_baseline(self,m):
        if m not in self.base:self.base[m]=set(nondecoy(pd.concat([pd.read_parquet(p) for p in get_files_for_configured_method(m,1)]))['Modified.Sequence'])
        return self.base[m]
    def search(self,s):
        cmd=s['command'];return nondecoy(pd.read_parquet(Path(cmd[cmd.index('--out')+1]).with_suffix('.parquet')))
    def rows(self,route,tissue,run,fdr,unit=None):
        """Candidates at Q<=fdr for one run, labelled, with the route's own 1% list flagged."""
        m=self.methods[tissue][run]
        if route=='FASTA':
            rb=nondecoy(pd.concat([pd.read_parquet(p) for p in get_files_for_configured_method(m,1)]))
            d=nondecoy(pd.concat([pd.read_parquet(p) for p in get_files_for_configured_method(m,fdr)]))
        elif route=='MBR':
            for q in (1,fdr):
                if (tissue,q) not in self.mbr:
                    folder='B_mbr_fdr1' if q==1 else f'B{q}_mbr_fdr{q}'
                    self.mbr[tissue,q]=nondecoy(pd.read_parquet(ROOT/f'results/revision/mbr_{tissue}/{folder}/report.parquet'))
            rb=exact_run(self.mbr[tissue,1],tissue,run);d=exact_run(self.mbr[tissue,fdr],tissue,run)
        else:
            if unit is None:unit=next(u for u in self.plan if u['tissue']==tissue and any(s['run']==run and s['role']=='test' for s in u['searches']))
            ss={(s['run'],s['fdr']):s for s in unit['searches']}
            rb=exact_run(self.search(ss[run,1]),tissue,run);d=exact_run(self.search(ss[run,fdr]),tissue,run)
        base=set(rb[rb['Q.Value']<=.01]['Modified.Sequence'])
        d=d[d['Q.Value']<=fdr/100].copy()
        d['sample']=m;d['run']=run;d['tissue']=tissue
        d['label']=d['Modified.Sequence'].isin(self.reference(m)).astype(np.int8)
        d['in_base']=d['Modified.Sequence'].isin(base)
        return d,base

def strict_score(api,threads,train,scored):
    fit=train[~train.grp.isin(set(scored.grp))]
    fb=pd.unique(fit.bare);bad=set(fb[substring_overlap(fb,pd.unique(scored.bare))])
    fit=fit[~fit.bare.isin(bad)]
    assert set(fit.grp).isdisjoint(set(scored.grp)) and set(fit.bare).isdisjoint(set(scored.bare))
    s=Model(api,VARIANTS[VARIANT],threads).fit(fit).score(scored)
    return peptide_entities(scored,s)

def folds_of(frame,seed):
    g=sorted(frame.grp.unique());o=np.random.default_rng(seed).permutation(len(g))
    return frame.grp.map({g[i]:j%FOLDS for j,i in enumerate(o)}).values

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--mode',choices=['within','cross'],required=True)
    ap.add_argument('--route',choices=['FASTA','MBR','LIBRARY'],required=True)
    ap.add_argument('--tissue',choices=TISSUES,required=True)
    ap.add_argument('--fdr',type=int,nargs='+',default=[20,50],choices=[20,50])
    ap.add_argument('--threads',type=int,default=4)
    ap.add_argument('--out',type=Path,default=ROOT/'results/revision/strict_final_v3')
    ap.add_argument('--max-units',type=int)
    a=ap.parse_args();os.chdir(ROOT)
    out=a.out.resolve()/a.mode/a.route/a.tissue;out.mkdir(parents=True,exist_ok=True)
    tracked=[Path(__file__)]+[HERE/f for f in ['strict_model_eval.py','reproducible_model_api.py','paper_tables.py','validated_calibration.py','gene_disjoint_test.py','final_standard_routes.py']]+[PLAN]
    tracked+=sorted((ROOT/'src/peptidia').rglob('*.py'))
    code={str(p):sha(p) for p in tracked}
    if (out/'RUN.json').exists() and json.loads((out/'RUN.json').read_text())['code']!=code:
        raise RuntimeError('Code changed since this output was started; use a new --out')
    write_json(out/'RUN.json',{'method':__doc__,'arguments':vars(a),'variant':VARIANT,'params':VARIANTS[VARIANT][0],
        'targets':TARGETS,'folds':FOLDS,'seed':SEED,'calibration_seed':SEED+1,'code':code,'python':platform.python_version(),
        'other_tissue_library_rows':'each run from its own unit, where it is the test run'})
    api=ReproducibleModelAPI(threads=a.threads);api.feature_selection=FEATURES.copy()
    D=Data(api);units=[u for u in D.plan if u['tissue']==a.tissue][:a.max_units]
    others=[t for t in TISSUES if t!=a.tissue];t0=time.time()
    for fdr in a.fdr:
        if all((out/f"{u['held_donor']}_fdr{fdr}"/'COMPLETE.json').exists() for u in units):continue
        other=pd.concat([D.rows(a.route,t,r,fdr)[0] for t in others for r in D.methods[t]],ignore_index=True) if a.mode=='cross' else None
        if a.route!='LIBRARY':own_all={r:D.rows(a.route,a.tissue,r,fdr) for r in D.methods[a.tissue]}
        for u in units:
            unit=u['held_donor'];cell=out/f'{unit}_fdr{fdr}'
            if (cell/'COMPLETE.json').exists():continue
            cell.mkdir(exist_ok=True)
            held=sorted({s['run'] for s in u['searches'] if s['role']=='test'})
            assert not set(u['held_references'])&set(u['training_references']),'held-out long run inside the library'
            own=own_all if a.route!='LIBRARY' else {r:D.rows(a.route,a.tissue,r,fdr,unit=u) for r in D.methods[a.tissue]}
            test=pd.concat([own[r][0] for r in held],ignore_index=True);test=test[~test.in_base].copy()
            if a.mode=='within':
                train_own=pd.concat([own[r][0] for r in D.methods[a.tissue] if r not in held],ignore_index=True)
                train=train_own;calrows=train_own[~train_own.in_base]
            else:
                train=other;calrows=other[~other.in_base]
            allrows=pd.concat([train,test],ignore_index=True)
            g=allrows[['Modified.Sequence','Genes','Protein.Group','Protein.Ids']].drop_duplicates().copy()
            g['Genes']=g['Genes'].astype(str).str.upper().replace('NAN','')
            pep2grp=build_gene_groups(g)
            for d in (train,test,calrows):
                d['grp']=d['Modified.Sequence'].map(pep2grp).values;d['bare']=d['Modified.Sequence'].map(bare_sequence).values
            calrows=calrows.copy()
            tf=folds_of(test,SEED)
            scores=pd.concat([strict_score(api,a.threads,train,test[tf==k]).assign(fold=k) for k in range(FOLDS) if (tf==k).any()],ignore_index=True)
            cf=folds_of(calrows,SEED+1)
            cal=pd.concat([strict_score(api,a.threads,train,calrows[cf==j]).assign(fold=j) for j in range(FOLDS) if (cf==j).any()],ignore_index=True)
            cuts=thresholds(cal.label,cal.score,TARGETS)
            scores.to_parquet(cell/'test.parquet',index=False);cal.to_parquet(cell/'calibration.parquet',index=False)
            output=[];accepted=[]
            for r in held:
                m=D.methods[a.tissue][r];truth=D.reference(m);db=D.diann_baseline(m);rb=own[r][1]
                te=scores[scores['sample']==m]
                for t,cut in cuts.items():
                    acc=set(te[te.score>=cut]['Modified.Sequence']);full=rb|acc;gain=full-db
                    output.append(dict(mode=a.mode,route=a.route,tissue=a.tissue,unit=unit,method=m,fdr=fdr,target=t,threshold=cut,
                        candidates=len(te),ceiling=int(te.label.sum()),baseline=len(db),route_baseline=len(rb),
                        rescored=len(acc),rescored_true=len(acc&truth),route_added=len(gain),route_added_true=len(gain&truth),
                        full=len(full),full_true=len(full&truth)))
                    for pep in sorted(full):accepted.append(dict(sample=m,target=t,Modified_Sequence=pep,in_route_baseline=pep in rb,
                        in_diann_baseline=pep in db,in_truth=pep in truth,from_model=pep in acc))
            pd.DataFrame(output).to_csv(cell/'results.csv',index=False)
            pd.DataFrame(accepted).to_parquet(cell/'accepted.parquet',index=False)
            write_json(cell/'UNIT.json',{'unit':unit,'held_runs':held,'held_methods':[D.methods[a.tissue][r] for r in held],
                'training_rows':len(train),'calibration_rows':len(calrows),'test_rows':len(test),'cuts':cuts})
            assert all(sha(p)==h for p,h in code.items()),'Code changed mid-run'
            write_json(cell/'COMPLETE.json',{'artifacts':{p.name:sha(p) for p in cell.iterdir() if p.is_file() and p.name!='COMPLETE.json'}})
            print(f'COMPLETE {a.mode} {a.route} {a.tissue} {unit} FDR{fdr}; {time.time()-t0:.0f}s',flush=True)

if __name__=='__main__':main()
