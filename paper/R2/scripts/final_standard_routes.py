"""Standard within-tissue route scoring with persisted OOF/test and baseline sets.

One model per held donor/route/pool; full candidate pool, matched own-baseline
removal, three peptide-grouped calibration folds, bounded pooled OOF thresholds.
Library sources are resolved from the donor-excluded search plan. MBR uses the
existing joint fast-run upstream search; only downstream fitting holds out donors.
"""
import argparse, hashlib, json, os, platform, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'src'))
sys.path.insert(0,str(HERE))
from peptidia.core.dataset_utils import get_all_available_methods, get_files_for_configured_method, discover_available_files_by_dataset
from reproducible_model_api import ReproducibleModelAPI
from validated_calibration import thresholds, peptide_entities
from paper_tables import FEATURES

TARGETS=[1.,2.,5.]
TISSUES=['Artere','Coeur','Colon','Foie','Gras','Ileon']
PLAN=ROOT/'results/revision/nested_library_plan/PLAN.json'

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as stream:
        for block in iter(lambda:stream.read(4<<20),b''):h.update(block)
    return h.hexdigest()

def write_json(path,data):
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(data,indent=2,default=str));temp.replace(path)

class Inputs:
    def __init__(self):self.rows={}
    def read(self,path,**kwargs):
        p=Path(path).resolve()
        if str(p) not in self.rows:self.rows[str(p)]={'path':str(p),'sha256':sha(p),'bytes':p.stat().st_size}
        return pd.read_parquet(p,**kwargs)
    def check(self):
        for row in self.rows.values():
            if sha(row['path'])!=row['sha256']:raise RuntimeError('Input changed: '+row['path'])

def nondecoy(d):
    if 'Decoy' in d:d=d[d.Decoy==0]
    return d.copy()

def exact_run(d,tissue,run):
    names=[x for x in d.Run.unique() if str(x).endswith('_'+tissue+'_'+run)]
    if len(names)!=1:raise ValueError(f'Exact run resolution failed {tissue}/{run}: {names}')
    return d[d.Run==names[0]].copy()

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--route',choices=['FASTA','MBR','LIBRARY'],required=True)
    ap.add_argument('--tissue',choices=TISSUES,required=True)
    ap.add_argument('--fdr',type=int,nargs='+',default=[20,50],choices=[20,50])
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--threads',type=int,default=4)
    ap.add_argument('--pooled-sequence-calibration',action='store_true',
                    help='aggregate calibration rows by Stripped.Sequence pooled '
                         'across runs (max score), as the protocol script does')
    ap.add_argument('--fold-averaged-thresholds',action='store_true',
                    help='average per-fold thresholds instead of cutting once on '
                         'pooled OOF scores, as the published main tables do')
    ap.add_argument('--peptide-sharing-calibration',action='store_true',
                    help='plain StratifiedKFold inner folds, as the published '
                         'main tables used (calibration may share peptides with fitting)')
    ap.add_argument('--train-with-baseline',action='store_true',
                    help="keep each route's own 1%% identifications in TRAINING "
                         "(test rows always exclude them); reproduces the protocol "
                         "behind the published main tables")
    ap.add_argument('--max-units',type=int)
    args=ap.parse_args();os.chdir(ROOT)
    out=args.out.resolve()/args.route/args.tissue;out.mkdir(parents=True,exist_ok=True)
    tracked=[Path(__file__),HERE/'stable_api.py',HERE/'reproducible_model_api.py',HERE/'validated_calibration.py',HERE/'paper_tables.py',PLAN]
    tracked+=list((ROOT/'src/peptidia').rglob('*.py'))+list((ROOT/'configs').rglob('*.json'))
    code={str(p):sha(p) for p in tracked}
    snapshots=out/'sources';snapshots.mkdir(exist_ok=True)
    for p in tracked:
        target=snapshots/(code[str(p)]+p.suffix)
        if not target.exists():target.write_bytes(p.read_bytes())
    previous=out/'RUN.json'
    if previous.exists() and json.loads(previous.read_text())['code']!=code:
        raise RuntimeError('Code changed since run creation; use a new output directory')
    api=ReproducibleModelAPI(fit_log=out/'FITTED_MODELS.jsonl',threads=args.threads)
    api.feature_selection=FEATURES.copy()
    write_json(previous,{'arguments':vars(args),'code':code,'python':platform.python_version(),
        'params':api.optimal_params,'features':api.feature_selection,'training':('standard full pool; each route own baseline removed from TEST only, retained in training' if args.train_with_baseline else 'standard full pool; each route own baseline removed from training and test'),'calibration':('plain StratifiedKFold inner folds (calibration may share peptides with fitting), matching the published main tables' if args.peptide_sharing_calibration else 'peptide-disjoint StratifiedGroupKFold inner folds'),
        'calibration':'3-fold StratifiedGroupKFold by modified peptide, seed42, max score per run-peptide, bounded pooled OOF; no gene partition',
        'upstream_scope':'donor-excluded library' if args.route=='LIBRARY' else 'joint fast-run MBR' if args.route=='MBR' else 'per-file FASTA'})
    plans=[u for u in json.loads(PLAN.read_text())['units'] if u['tissue']==args.tissue]
    methods=sorted(m for m in get_all_available_methods() if m.split('_')[0]==args.tissue)
    byrun={m.split('_'+args.tissue+'_')[-1]:m for m in methods}
    assert len(byrun)==(6 if args.tissue=='Coeur' else 10)
    discovered=discover_available_files_by_dataset();inputs=Inputs();reference={};baseline={};fast={}
    reference_sources={}
    for run,method in byrun.items():
        paths=api._get_matching_ground_truth_files(method,discovered)
        if not paths:raise ValueError('Missing reference: '+method)
        reference_sources[method]=paths
        reference[method]=nondecoy(pd.concat([inputs.read(p) for p in paths],ignore_index=True))
        paths=get_files_for_configured_method(method,1)
        if not paths:raise ValueError('Missing baseline: '+method)
        baseline[method]=nondecoy(pd.concat([inputs.read(p) for p in paths],ignore_index=True))
        if args.route=='FASTA':
            for fdr in args.fdr:
                paths=get_files_for_configured_method(method,fdr)
                if not paths:raise ValueError('Missing FASTA candidates: '+method)
                fast[method,fdr]=nondecoy(pd.concat([inputs.read(p) for p in paths],ignore_index=True))
    mbr={}
    if args.route=='MBR':
        for fdr,folder in [(1,'B_mbr_fdr1'),(20,'B20_mbr_fdr20'),(50,'B50_mbr_fdr50')]:
            if fdr==1 or fdr in args.fdr:mbr[fdr]=nondecoy(inputs.read(ROOT/f'results/revision/mbr_{args.tissue}/{folder}/report.parquet'))
    done=0;t0=time.time()
    for u in plans[:args.max_units]:
        unit=u['held_donor']; searches={(s['run'],s['fdr']):s for s in u['searches']}
        held=sorted({s['run'] for s in u['searches'] if s['role']=='test'})
        training=sorted(set(byrun)-set(held))
        assert set(training)=={s['run'] for s in u['searches'] if s['role']=='train'}
        assert not set(u['held_references'])&set(u['training_references'])
        for fdr in args.fdr:
            cell=out/f'{unit}_fdr{fdr}';cell.mkdir(exist_ok=True)
            if (cell/'COMPLETE.json').exists():
                old=json.loads((cell/'COMPLETE.json').read_text())
                assert all(sha(cell/name)==h for name,h in old['artifacts'].items())
                done+=1;continue
            write_json(out/'STATE.json',{'state':'RUNNING','unit':unit,'fdr':fdr,'completed_cells':done})
            frames={}; routebases={}; core=[]; refrecords=[]
            for run,method in byrun.items():
                if args.route=='FASTA':rb=baseline[method];d=fast[method,fdr].copy()
                elif args.route=='MBR':rb=exact_run(mbr[1],args.tissue,run);d=exact_run(mbr[fdr],args.tissue,run)
                else:
                    def path(q):
                        cmd=searches[run,q]['command'];return Path(cmd[cmd.index('--out')+1]).with_suffix('.parquet')
                    rb=nondecoy(inputs.read(path(1)));d=nondecoy(inputs.read(path(fdr)))
                    rb=exact_run(rb,args.tissue,run);d=exact_run(d,args.tissue,run)
                rb=rb[rb['Q.Value']<=.01].copy()
                d=d[d['Q.Value']<=fdr/100].copy()
                base=set(rb['Modified.Sequence']); truth=set(reference[method]['Modified.Sequence'])
                # --train-with-baseline keeps each route's own 1% identifications in the
                # TRAINING rows, which is what the released code did and what the
                # published main tables were produced with. The held-out (test) runs
                # always have them removed, so recovery is still measured only over
                # peptides beyond the 1% baseline and stays comparable either way.
                if not (args.train_with_baseline and run not in held):
                    d=d[~d['Modified.Sequence'].isin(base)].copy()
                else:
                    d=d.copy()
                d['sample']=method;d['label']=d['Modified.Sequence'].isin(truth).astype(np.int8);d['source_fdr']=fdr
                if d.empty:raise ValueError(f'Empty candidates {args.route} {unit} {run} {fdr}')
                frames[run]=d;routebases[run]=rb
                if run in held:
                    common=set(baseline[method]['Modified.Sequence'])
                    for pep in sorted(common|base):core.append({'sample':method,'Modified.Sequence':pep,'in_diann':pep in common,'in_route':pep in base,'label':int(pep in truth)})
                    rr=reference[method][['Modified.Sequence','Protein.Group']].drop_duplicates().copy();rr['sample']=method;refrecords.append(rr)
            train=pd.concat([frames[r] for r in training],ignore_index=True)
            test=pd.concat([frames[r] for r in held],ignore_index=True)
            assert set(train['sample']).isdisjoint(test['sample'])
            write_json(cell/'UNIT.json',{'unit':unit,'tissue':args.tissue,'route':args.route,'fdr':fdr,
                'held_methods':[byrun[r] for r in held],'training_methods':[byrun[r] for r in training],
                'reference_sources':reference_sources})
            pd.DataFrame(core).to_parquet(cell/'baseline.parquet',index=False)
            pd.concat(refrecords,ignore_index=True).to_parquet(cell/'reference.parquet',index=False)
            oo=[]
            # --peptide-sharing-calibration reproduces the calibration used by the
            # published main tables: plain StratifiedKFold, so a calibration fold
            # may contain peptides the model was fitted on. It is the weaker
            # choice statistically -- the selected threshold is optimistic, which
            # is why measured RDR overshoots its target -- but it is the protocol
            # the main tables were produced with, and mixing the two is what made
            # Table 1 and Table 5 disagree.
            if args.peptide_sharing_calibration:
                splits=StratifiedKFold(3,shuffle=True,random_state=42).split(train,train.label)
            else:
                splits=StratifiedGroupKFold(3,shuffle=True,random_state=42).split(train,train.label,train['Modified.Sequence'])
            for k,(a,b) in enumerate(splits):
                fit=train.iloc[a];cal=train.iloc[b]
                if not args.peptide_sharing_calibration:
                    assert set(fit['Modified.Sequence']).isdisjoint(cal['Modified.Sequence'])
                model,features=api._train_model(fit,fit.label,'K-Sweep XGBoost')
                assert 'Precursor.Lib.Index' not in features
                score=model.predict_proba(api._make_advanced_features(cal,features))[:,1]
                if args.pooled_sequence_calibration:
                    # The protocol script behind Table 1 aggregates calibration
                    # rows by Stripped.Sequence POOLED ACROSS RUNS, taking the max
                    # score, rather than by (run, Modified.Sequence). Pooling gives
                    # a smaller calibration set whose scores are maxima over runs,
                    # which moves the chosen threshold.
                    pc='Stripped.Sequence' if 'Stripped.Sequence' in cal.columns else 'Modified.Sequence'
                    tmp=cal[[pc,'label']].copy();tmp['score']=score
                    ent=tmp.groupby(pc,as_index=False).agg(label=('label','first'),score=('score','max'))
                else:
                    ent=peptide_entities(cal,score)
                ent['fold']=k;oo.append(ent)
            oof=pd.concat(oo,ignore_index=True);oof.to_parquet(cell/'oof.parquet',index=False)
            if args.fold_averaged_thresholds:
                # The published main-table method: derive a threshold on EACH
                # calibration fold and average them, rather than pooling the
                # folds' out-of-fold scores and cutting once. Averaging three
                # fold-level cuts is not the same number as one cut on pooled
                # scores, and that difference -- not the feature set -- is the
                # last thing separating this table from Table 1.
                per_fold={t:[] for t in TARGETS}
                for k,g in oof.groupby('fold'):
                    for t,c in thresholds(g.label,g.score,TARGETS).items():
                        per_fold[t].append(c)
                cuts={t:float(np.mean(v)) for t,v in per_fold.items()}
            else:
                cuts=thresholds(oof.label,oof.score,TARGETS)
            model,features=api._train_model(train,train.label,'K-Sweep XGBoost')
            assert 'Precursor.Lib.Index' not in features
            score=model.predict_proba(api._make_advanced_features(test,features))[:,1]
            pred=peptide_entities(test,score);pred.to_parquet(cell/'test.parquet',index=False)
            output=[];accepted=[]
            for target,cut in cuts.items():
                for run in held:
                    method=byrun[run];truth=set(reference[method]['Modified.Sequence']);db=set(baseline[method]['Modified.Sequence']);rb=set(routebases[run]['Modified.Sequence'])
                    acc=set(pred[(pred['sample']==method)&(pred.score>=cut)]['Modified.Sequence']);full=rb|acc;gain=full-db
                    output.append(dict(route=args.route,tissue=args.tissue,unit=unit,method=method,fdr=fdr,target=target,threshold=cut,
                        baseline=len(db),route_baseline=len(rb),rescored=len(acc),rescored_true=len(acc&truth),
                        route_added=len(gain),route_added_true=len(gain&truth),full=len(full),full_true=len(full&truth)))
                    for pep in sorted(full):accepted.append(dict(sample=method,target=target,Modified_Sequence=pep,in_route_baseline=pep in rb,in_diann_baseline=pep in db,in_truth=pep in truth,from_model=pep in acc))
            pd.DataFrame(output).to_csv(cell/'results.csv',index=False)
            pd.DataFrame(accepted).to_parquet(cell/'accepted.parquet',index=False)
            inputs.check()
            assert all(sha(p)==h for p,h in code.items()),'Code changed mid-run'
            pd.DataFrame(inputs.rows.values()).to_csv(cell/'INPUTS.csv',index=False)
            artifacts={p.name:sha(p) for p in cell.iterdir() if p.is_file() and p.name!='COMPLETE.json'}
            write_json(cell/'COMPLETE.json',{'artifacts':artifacts,'rows':len(output),'held_runs':len(held)})
            done+=1
            print(f'COMPLETE {args.route} {args.tissue} {unit} FDR{fdr}; {done} cells; {time.time()-t0:.0f}s',flush=True)
    write_json(out/'STATE.json',{'state':'COMPLETE','completed_cells':done,'smoke':args.max_units is not None})

if __name__=='__main__':main()
