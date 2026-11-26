"""Matched clean-training entrapment assessment with donor-held-out scoring.

Reports observed entrapment fraction and a separately labelled 2E/N estimate.
The latter assumes an equal-size/equal-opportunity entrapment search space;
it is not intrinsic FDR control. No LIBRARY route is supported.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import hashlib
import json
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE),str(HERE.parents[1]/'src')]
from pooled_oof_validated import holdout_unit, expected_units, input_ledger
from peptidia.core.peptide_validator_api import PeptideValidatorAPI
from peptidia.core.dataset_utils import get_all_available_methods
from master_results import build
from paper_tables import FEATURES
from gene_disjoint_test import build_gene_groups
from validated_calibration import thresholds, peptide_entities, substring_overlap
from reproducible_model_api import ReproducibleModelAPI
from entrapment_annotation_policy import separate_ambiguous

TARGETS=[1.,2.,5.]
TISSUES=['Foie','Colon','Ileon','Artere','Gras','Coeur']


def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def entities_with_entrapment(frame, scores):
    result=peptide_entities(frame,scores)
    marks=frame[['sample','Modified.Sequence','Protein.Ids']].copy()
    def flag(value):
        if not isinstance(value,str) or not value.strip():
            return -1
        parts=[p for p in value.replace(',',';').split(';') if p.strip()]
        statuses={p.strip().startswith('ENTRAP_') for p in parts}
        if len(statuses)!=1:
            return -1
        return int(next(iter(statuses)))
    marks['entrapment']=marks['Protein.Ids'].map(flag)
    flags=marks.groupby(['sample','Modified.Sequence']).entrapment.agg(['min','max'])
    # Ambiguous or inconsistent target/entrapment mappings are excluded from
    # every estimand.  Keeping them would make the class assignment arbitrary;
    # aborting the cohort would make one mixed annotation invalidate all other
    # held-out units.  The caller's RUN.json records this policy.
    flags.loc[flags['min']!=flags['max'],'min']=-1
    flags.loc[flags['min']<0,'min']=-1
    merged=result.merge(flags['min'].rename('entrapment').reset_index(),
                        on=['sample','Modified.Sequence'],validate='one_to_one')
    return merged[merged.entrapment>=0].copy()


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--route',choices=['FASTA','MBR'],required=True)
    ap.add_argument('--arm',choices=['standard','disjoint-gcal'],required=True)
    ap.add_argument('--tissues',nargs='+',choices=TISSUES,default=TISSUES)
    ap.add_argument('--max-units',type=int)
    ap.add_argument('--threads',type=int,default=2)
    ap.add_argument('--only-unit',help='Exact donor unit, for diagnostic runs only')
    args=ap.parse_args()
    out=Path('results/revision/validated_entrapment')/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+f'_{args.route}_{args.arm}')
    out.mkdir(parents=True,exist_ok=False)
    api=ReproducibleModelAPI(fit_log=out/'FITTED_MODELS.jsonl',threads=args.threads); api.feature_selection=FEATURES.copy()
    api.optimal_params['n_jobs']=args.threads
    methods=get_all_available_methods()
    selected=[m for m in methods if m.split('_')[0] in args.tissues]
    inputs=input_ledger(api,selected,50)
    paths=set(inputs.path)
    for tissue in args.tissues:
        ep=Path(f'results/revision/entrap_{tissue}')
        dirs=['E1_baseline','E2_pool50'] if args.route=='FASTA' else ['E5_mbr_fdr1','E6_mbr_fdr50']
        for folder in dirs:
            paths.update(str(p.resolve()) for p in [ep/folder/'report.parquet',ep/folder/'report.log.txt'])
        if args.route=='MBR':
            paths.update(str(Path(f'results/revision/mbr_{tissue}/{folder}/report.parquet').resolve())
                         for folder in ['B_mbr_fdr1','B50_mbr_fdr50'])
    codepaths=[Path(__file__),HERE/'reproducible_model_api.py',HERE/'stable_api.py',HERE/'entrapment_annotation_policy.py',HERE/'pooled_oof_validated.py',HERE/'validated_calibration.py',
        HERE/'master_results.py',HERE/'paper_tables.py',HERE/'paper_protocol_gene_disjoint.py',
        HERE/'gene_disjoint_test.py',HERE.parents[1]/'src/peptidia/core/peptide_validator_api.py',
        HERE.parents[1]/'src/peptidia/core/dataset_utils.py']
    hashes={p:digest(p) for p in sorted(paths)}
    code={str(p.resolve()):digest(p) for p in codepaths}
    for p in codepaths:
        (out/(p.name+'.snapshot')).write_bytes(p.read_bytes())
    (out/'RUN.json').write_text(json.dumps({'arguments':vars(args),'code_sha256':code,
        'input_sha256':hashes,'model_params':api.optimal_params,'features':api.feature_selection,
        'estimator':'entrapment_fraction=100E/N; scaled estimate=200E/N under 1:1 equal-opportunity assumption',
        'calibration':'pooled OOF, peptide-grouped standard or gene/subsequence-disjoint gcal',
        'matched_training':True,'ambiguity_policy':'exclude run-peptides with shared, missing, or inconsistent target/entrapment annotation from both baseline and candidate estimands; exclusion counts are audited from the source reports',
        'feature_order':'stable log-feature order; revision-only API','device':'forced CPU; all fitted configs persisted'},indent=2,default=str))
    rows=[]; unitmap=[]; exclusions=[]; completed=0
    for tissue in args.tissues:
        ms=sorted(m for m in selected if m.split('_')[0]==tissue)
        units={}
        for method in ms:
            units.setdefault(holdout_unit(method),[]).append(method)
        assert len(units)==expected_units(tissue)
        edir=Path(f'results/revision/entrap_{tissue}')
        bdir,pdir=('E1_baseline','E2_pool50') if args.route=='FASTA' else ('E5_mbr_fdr1','E6_mbr_fdr50')
        basereport=pd.read_parquet(edir/bdir/'report.parquet')
        poolreport=pd.read_parquet(edir/pdir/'report.parquet')
        for unit,held in sorted(units.items()):
            if args.only_unit and unit!=args.only_unit:
                continue
            if args.max_units is not None and completed>=args.max_units:
                break
            train_methods=[m for m in ms if m not in held]
            got=build(api,args.route,50,tissue,ms,held[0],train_methods,matched=True)
            if got is None:
                raise ValueError(f'Missing clean training input {unit}')
            train=got[0]
            assert set(train['sample'])==set(train_methods)
            parts=[]; bases=[]
            for method in held:
                run=method[len(tissue)+1:]
                b=basereport[basereport.Run==run].copy()
                p=poolreport[poolreport.Run==run].copy()
                if b.empty or p.empty:
                    raise ValueError(f'Missing exact entrapment run {run}')
                truth=api._load_ground_truth_peptides(method)
                original_baseline=set(b['Modified.Sequence'])
                for f in [b,p]:
                    f['sample']=method; f['label']=f['Modified.Sequence'].isin(truth).astype(np.int8)
                    f['source_fdr']=50
                joint=pd.concat([p.assign(_scope='candidate'),b.assign(_scope='baseline')],ignore_index=True)
                clean,excluded=separate_ambiguous(joint)
                excluded['unit']=unit;exclusions.append(excluded)
                p=clean[clean._scope=='candidate'].drop(columns='_scope')
                p=p[~p['Modified.Sequence'].isin(original_baseline)].copy()
                b=clean[clean._scope=='baseline'].drop(columns='_scope')
                parts.append(p); bases.append(b)
            test=pd.concat(parts,ignore_index=True)
            base_frame=pd.concat(bases,ignore_index=True)
            pd.concat(exclusions,ignore_index=True).to_csv(out/'AMBIGUOUS_EXCLUSIONS.csv',index=False)
            base=entities_with_entrapment(base_frame,np.zeros(len(base_frame)))
            groups=build_gene_groups(pd.concat([train,test],ignore_index=True))
            if args.arm=='disjoint-gcal':
                roots=sorted(set(groups.values()))
                side=dict(zip(roots,np.random.default_rng(42).integers(0,2,len(roots))))
                partition={p:side[g] for p,g in groups.items()}
                train=train[train['Modified.Sequence'].map(partition)==0].copy()
                test=test[test['Modified.Sequence'].map(partition)==1].copy()
                test=test[~substring_overlap(test['Modified.Sequence'],train['Modified.Sequence'])]
            train=train.reset_index(drop=True)
            if train.empty or test.empty:
                raise ValueError(f'Empty selected partition {unit}')
            grouping=train['Modified.Sequence'].map(groups).astype(str) if args.arm=='disjoint-gcal' else train['Modified.Sequence']
            oof=[]
            for fold,(a,b) in enumerate(StratifiedGroupKFold(3,shuffle=True,random_state=42).split(train,train.label,grouping)):
                fit,cal=train.iloc[a],train.iloc[b]
                if args.arm=='disjoint-gcal':
                    cal=cal[~substring_overlap(cal['Modified.Sequence'],fit['Modified.Sequence'])]
                if cal.empty:
                    raise ValueError(f'Empty calibration fold {unit}/{fold}')
                model,features=api._train_model(fit,fit.label,'K-Sweep XGBoost')
                entity=peptide_entities(cal,model.predict_proba(api._make_advanced_features(cal,features))[:,1])
                entity['fold']=fold; oof.append(entity)
            oo=pd.concat(oof,ignore_index=True)
            cuts=thresholds(oo.label,oo.score,TARGETS)
            model,features=api._train_model(train,train.label,'K-Sweep XGBoost')
            scored=entities_with_entrapment(test,model.predict_proba(api._make_advanced_features(test,features))[:,1])
            oo.to_parquet(out/f'{completed:02d}_oof.parquet',index=False)
            scored.to_parquet(out/f'{completed:02d}_test.parquet',index=False)
            base.to_parquet(out/f'{completed:02d}_baseline.parquet',index=False)
            for target,cut in cuts.items():
                acc=scored[scored.score>=cut]
                for scope,frame in [('added_only',acc),('with_baseline',pd.concat([base,acc],ignore_index=True))]:
                    assert not frame.duplicated(['sample','Modified.Sequence']).any()
                    n,e,tp=len(frame),int(frame.entrapment.sum()),int(frame.label.sum())
                    rows.append(dict(unit=unit,tissue=tissue,route=args.route,arm=args.arm,n_runs=len(held),
                        target=target,threshold=cut,scope=scope,accepted=n,entrapment=e,true=tp,
                        entrapment_fraction_pct=100*e/n if n else np.nan,
                        scaled_entrapment_estimate_pct=200*e/n if n else np.nan,
                        reference_disagreement_pct=100*(n-tp)/n if n else np.nan))
            unitmap.append(dict(index=completed,unit=unit,held_methods=held,training_methods=train_methods))
            completed+=1
            (out/'UNITS.json').write_text(json.dumps(unitmap,indent=2))
            pd.DataFrame(rows).to_csv(out/'results.csv',index=False)
            print(f'{completed}: {unit} saved {out}',flush=True)
    expected=sum(expected_units(t) for t in args.tissues)
    if args.only_unit:
        expected=1
    if args.max_units is not None:
        expected=min(expected,args.max_units)
    assert completed==expected and len(rows)==6*expected
    assert all(digest(p)==h for p,h in {**hashes,**code}.items())
    (out/'COMPLETE.json').write_text(json.dumps({'units':completed,'rows':len(rows),
        'smoke_test':args.max_units is not None or args.only_unit is not None,'inputs_code_unchanged':True},indent=2))
    print(f'COMPLETE {out}',flush=True)


if __name__=='__main__':
    main()
