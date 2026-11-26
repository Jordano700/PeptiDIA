"""Matched specimen-held-out calibration with auditable peptide-level OOF scores.

Outputs are versioned. Only COMPLETE.json denotes a complete requested run.
Strict arm: gene/protein components plus bidirectional sequence exclusion on
outer test and inner calibration sets. Control: peptide partition, with the same
inner calibration procedure. Comparison is descriptive, not a causal estimate.
"""
import argparse
import hashlib
import json
import platform
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'src'))
from peptidia.core.peptide_validator_api import PeptideValidatorAPI
from peptidia.core.dataset_utils import (get_all_available_methods,
    get_files_for_configured_method, discover_available_files_by_dataset)
from paper_protocol_gene_disjoint import load_rows, bio_sample
from paper_tables import FEATURES
from gene_disjoint_test import build_gene_groups
from validated_calibration import thresholds, peptide_entities, substring_overlap
from reproducible_model_api import ReproducibleModelAPI

TARGETS = [1., 2., 5.]
TISSUES = ['Foie','Colon','Ileon','Artere','Gras','Coeur']


def holdout_unit(method):
    tissue = method.split('_')[0]
    if tissue == 'Artere':
        run = method.split('_Artere_')[-1]
        return 'Artere_' + re.sub(r'_\d\d$', '', run).split('_')[-1]
    return bio_sample(method)


def expected_units(tissue):
    return {'Coeur': 2, 'Artere': 8}.get(tissue, 10)


def input_ledger(api, methods, fdr):
    discovered = discover_available_files_by_dataset()
    digests, rows = {}, []
    for method in methods:
        sources = {'candidate':get_files_for_configured_method(method,fdr),
                   'baseline':get_files_for_configured_method(method,1),
                   'reference':api._get_matching_ground_truth_files(method,discovered)}
        for role, paths in sources.items():
            if not paths:
                raise ValueError(f'Missing {role} inputs for {method}')
            for filename in paths:
                path = Path(filename).resolve()
                if str(path) not in digests:
                    with path.open('rb') as stream:
                        digest = hashlib.file_digest(stream,'sha256').hexdigest()
                    digests[str(path)] = (digest,path.stat().st_size)
                digest, size = digests[str(path)]
                rows.append(dict(method=method,role=role,path=str(path),sha256=digest,bytes=size))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fdr', type=int, choices=[20,50], required=True)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--arm', choices=['disjoint','control'], default='disjoint')
    ap.add_argument('--tissues', nargs='+', choices=TISSUES, default=TISSUES)
    ap.add_argument('--max-units', type=int, default=None, help='Smoke test only')
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--strategy',choices=['within','cross'],default='within',
                    help='Cross trains on the five other tissues; test donor grouping remains unchanged')
    args = ap.parse_args()
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    out = Path('results/revision/validated') / f'{stamp}_{args.strategy}_{args.arm}_fdr{args.fdr}_seed{args.seed}'
    out.mkdir(parents=True, exist_ok=False)
    code = {}
    for p in [Path(__file__), HERE/'validated_calibration.py', HERE/'reproducible_model_api.py', HERE/'stable_api.py',
              HERE/'paper_protocol_gene_disjoint.py', HERE/'gene_disjoint_test.py',
              HERE/'paper_tables.py', HERE.parents[1]/'src/peptidia/core/peptide_validator_api.py',
              HERE.parents[1]/'src/peptidia/core/dataset_utils.py']:
        code[str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
        (out / (p.name+'.snapshot')).write_bytes(p.read_bytes())
    api = ReproducibleModelAPI(fit_log=out/'FITTED_MODELS.jsonl',threads=args.threads)
    if args.threads < 1:
        raise ValueError('threads must be positive')
    api.optimal_params['n_jobs'] = args.threads
    api.feature_selection = FEATURES.copy()
    assert 'Precursor.Lib.Index' not in api.feature_selection
    import sklearn, xgboost
    (out/'RUN.json').write_text(json.dumps({'arguments':vars(args),'code_sha256':code,
        'python':platform.python_version(), 'pandas':pd.__version__,
        'numpy':np.__version__, 'sklearn':sklearn.__version__, 'xgboost':xgboost.__version__,
        'features':api.feature_selection, 'model_parameters':api.optimal_params,
        'holdout_policy':'tissue-qualified donor; artery treatment pairs and heart triplicates grouped',
        'feature_order':'stable log-feature order; revision-only API; all fitted booster configs persisted'},
        indent=2, default=str))
    methods = [m for m in get_all_available_methods() if m.split('_')[0] in TISSUES]
    selected = list(methods) if args.strategy=='cross' else [m for m in methods if m.split('_')[0] in args.tissues]
    input_ledger(api,selected,args.fdr).to_csv(out/'INPUTS.csv',index=False)
    result, folds, completed = [], [], 0
    unit_manifest = []
    for tissue in args.tissues:
        ms = sorted(m for m in methods if m.split('_')[0] == tissue)
        specimens = {}
        for m in ms:
            specimens.setdefault(holdout_unit(m), []).append(m)
        assert len(ms) == (6 if tissue=='Coeur' else 10)
        assert len(specimens) == expected_units(tissue)
        if tissue=='Coeur':
            assert sorted(map(len,specimens.values())) == [3,3]
        for unit, held in sorted(specimens.items()):
            if args.max_units is not None and completed >= args.max_units:
                break
            train_methods = sorted(m for m in methods if m.split('_')[0]!=tissue) if args.strategy=='cross' else [m for m in ms if m not in held]
            if args.strategy=='cross':
                assert {m.split('_')[0] for m in train_methods}==set(TISSUES)-{tissue}
            assert not {holdout_unit(m) for m in train_methods} & {holdout_unit(m) for m in held}
            unit_manifest.append(dict(index=completed, unit=unit, held_methods=held,
                training_methods=train_methods))
            (out/'UNITS.json').write_text(json.dumps(unit_manifest,indent=2))
            tr = load_rows(api, train_methods, args.fdr, drop_baseline=True)
            te = load_rows(api, held, args.fdr, drop_baseline=True)
            if tr.empty or te.empty:
                raise ValueError(f'Missing candidate rows: {unit}')
            if set(tr['sample']) != set(train_methods) or set(te['sample']) != set(held):
                raise ValueError(f'At least one run has no labelled candidate rows: {unit}')
            groups = build_gene_groups(pd.concat([tr,te],ignore_index=True))
            rng = np.random.default_rng(args.seed)
            keys = sorted(set(groups.values())) if args.arm=='disjoint' else sorted(groups)
            side = dict(zip(keys,rng.integers(0,2,len(keys))))
            mapping = {p:side[g] for p,g in groups.items()} if args.arm=='disjoint' else side
            train = tr[tr['Modified.Sequence'].map(mapping)==0].copy()
            test = te[te['Modified.Sequence'].map(mapping)==1].copy()
            before = len(test)
            if args.arm=='disjoint':
                test = test[~substring_overlap(test['Modified.Sequence'],train['Modified.Sequence'])]
            if train.empty or test.empty:
                raise ValueError(f'Empty partition: {unit}')
            train = train.reset_index(drop=True)
            y = train.label
            g = train['Modified.Sequence'].map(groups).astype(str).values
            oof, cuts = [], {t:[] for t in TARGETS}
            for fold,(a,b) in enumerate(StratifiedGroupKFold(3,shuffle=True,
                    random_state=args.seed).split(train,y,g)):
                fit, cal = train.iloc[a], train.iloc[b]
                assert not set(g[a]) & set(g[b])
                cal = cal[~substring_overlap(cal['Modified.Sequence'],fit['Modified.Sequence'])]
                if cal.empty:
                    raise ValueError(f'Empty calibration fold: {unit}/{fold}')
                model, features = api._train_model(fit,fit.label,'K-Sweep XGBoost')
                score = model.predict_proba(api._make_advanced_features(cal,features))[:,1]
                entities = peptide_entities(cal,score)
                entities['fold'] = fold
                oof.append(entities)
                th = thresholds(entities.label,entities.score,TARGETS)
                for t in TARGETS:
                    cuts[t].append(th[t])
                    folds.append(dict(unit=unit,tissue=tissue,fold=fold,target=t,
                        threshold=th[t],n_cal_rows=len(cal),n_cal_peptides=len(entities),
                        n_removed=len(b)-len(cal)))
            oo = pd.concat(oof,ignore_index=True)
            oo.to_parquet(out/f'{completed:02d}_oof.parquet',index=False)
            pooled = thresholds(oo.label,oo.score,TARGETS)
            model, features = api._train_model(train,train.label,'K-Sweep XGBoost')
            scores = model.predict_proba(api._make_advanced_features(test,features))[:,1]
            test_entities = peptide_entities(test,scores)
            test_entities.to_parquet(out/f'{completed:02d}_test.parquet',index=False)
            base = sum(len(api._load_baseline_peptides(m)) for m in held)
            base_true = sum(len(api._load_baseline_peptides(m) & api._load_ground_truth_peptides(m)) for m in held)
            for kind, th in [('pooled_oof',pooled),('mean_of_fold',{t:float(np.mean(cuts[t])) for t in TARGETS})]:
                for t in TARGETS:
                    s = test_entities[test_entities.score>=th[t]]
                    n, tp, ceiling = len(s),int(s.label.sum()),int(test_entities.label.sum())
                    result.append(dict(unit=unit,tissue=tissue,n_runs=len(held),fdr=args.fdr,strategy=args.strategy,
                        seed=args.seed,arm=args.arm,matched_training=True,calibration=kind,
                        target=t,threshold=th[t],accepted=n,true=tp,ceiling=ceiling,
                        baseline=base,baseline_true=base_true,actual_rdr=100*(n-tp)/n if n else np.nan,
                        pct_ceiling=100*tp/ceiling if ceiling else np.nan,
                        pct_gain_baseline=100*tp/base if base else np.nan,
                        outer_removed_rows=before-len(test)))
            completed += 1
            pd.DataFrame(result).to_csv(out/'results.csv',index=False)
            pd.DataFrame(folds).to_csv(out/'folds.csv',index=False)
            print(f'{completed}: {unit} saved {out}',flush=True)
    expected = sum(expected_units(t) for t in args.tissues)
    if args.max_units is not None:
        expected = min(expected,args.max_units)
    assert completed==expected and len(result)==expected*6 and len(folds)==expected*9
    # Rehash all inputs at completion: source edits invalidate this run.
    initial = pd.read_csv(out/'INPUTS.csv')
    final_inputs = input_ledger(api,selected,args.fdr)
    pd.testing.assert_frame_equal(initial,final_inputs)
    (out/'COMPLETE.json').write_text(json.dumps({'units':completed,'smoke_test':args.max_units is not None,
        'result_rows':len(result),'fold_rows':len(folds)},indent=2))
    print(f'COMPLETE {out}',flush=True)


if __name__=='__main__':
    main()
