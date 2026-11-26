"""All second-revision tables as CSV, from the audited strict v2 results.

Writes results/revision/r2_assets/tables/*.csv. Column meanings are in
results/revision/r2_assets/MANIFEST.md. Averaging rules are in r2_common.py.
"""
import json, re, shlex, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import ttest_rel

sys.path.insert(0, str(Path(__file__).resolve().parent))
from r2_common import (ROOT, GRID, TISSUE, ORDER, ROUTE, MODE, TARGETS, grid,
                       drop_heart_library, summarise, save)

R = ROOT / 'results/revision'


def label(df):
    df = df.copy()
    if 'route' in df:df['search'] = df.route.map(ROUTE)
    if 'mode' in df:df['validation'] = df['mode'].map(MODE)
    return df


def decoy_rates():
    d = pd.read_csv(GRID / 'decoy_consistent/ALL.csv')
    d = d[d.target.isin(TARGETS)]
    return d


def pooled_decoys(e):
    return pd.Series({'decoys_per_100_accepted': 100 * e.accepted_decoys.sum() / e.accepted_targets.sum(),
                      'runs_with_zero_decoys': int((e.accepted_decoys == 0).sum())})


def table1_library_free(d):
    e = d[d.route == 'FASTA']
    t = e.groupby(['mode', 'fdr', 'target']).apply(summarise, include_groups=False).reset_index()
    t = label(t)[['validation', 'fdr', 'target', 'runs', 'baseline_per_run', 'added_per_run', 'gain_pct',
                  'measured_rdr_pct', 'recoverable_per_run']]
    t['share_of_recoverable_pct'] = 100 * t.added_per_run / t.recoverable_per_run
    save(t.rename(columns={'fdr': 'candidate_pool_fdr', 'target': 'target_rdr_pct'}), 'Table1_library_free')
    return t


def table2_routes(d):
    dec = decoy_rates()
    e = drop_heart_library(d)
    t = e.groupby(['route', 'mode', 'fdr', 'target']).apply(summarise, include_groups=False).reset_index()
    de = drop_heart_library(dec).groupby(['route', 'mode', 'fdr', 'target']).apply(pooled_decoys, include_groups=False).reset_index()
    t = t.merge(de, on=['route', 'mode', 'fdr', 'target'], how='left')
    t = label(t)
    order = {'FASTA': 0, 'MBR': 1, 'LIBRARY': 2}
    t = t.sort_values(['fdr', 'target', 'mode', 'route'], key=lambda s: s.map(order) if s.name == 'route' else s)
    cols = ['candidate_pool_fdr', 'target_rdr_pct', 'validation', 'search', 'runs', 'baseline_per_run', 'added_per_run',
            'gain_pct', 'measured_rdr_pct', 'decoys_per_100_accepted', 'runs_with_zero_decoys']
    full = t.rename(columns={'fdr': 'candidate_pool_fdr', 'target': 'target_rdr_pct'})[cols]
    save(full, 'TableS_routes_all_operating_points')
    main = full[(full.candidate_pool_fdr == 20) & (full.target_rdr_pct.isin([1.0, 2.0]))]
    save(main, 'Table2_routes_main')
    # heart, empirical library, both modes
    h = d[(d.route == 'LIBRARY') & (d.tissue == 'Coeur')]
    hs = h.groupby(['mode', 'fdr', 'target']).apply(summarise, include_groups=False).reset_index()
    hd = dec[(dec.route == 'LIBRARY') & (dec.tissue == 'Coeur')].groupby(['mode', 'fdr', 'target']).apply(pooled_decoys, include_groups=False).reset_index()
    hs = label(hs.merge(hd, on=['mode', 'fdr', 'target']))
    save(hs.rename(columns={'fdr': 'candidate_pool_fdr', 'target': 'target_rdr_pct'})[
        ['validation', 'candidate_pool_fdr', 'target_rdr_pct', 'runs', 'baseline_per_run', 'added_per_run', 'gain_pct',
         'measured_rdr_pct', 'decoys_per_100_accepted']], 'TableS_heart_empirical_library')
    # per tissue, all routes
    pt = d.groupby(['route', 'mode', 'fdr', 'target', 'tissue']).agg(
        runs=('method', 'nunique'), baseline_per_run=('route_baseline', 'mean'), added_per_run=('rescored_true', 'mean'),
        added_sd=('rescored_true', 'std'), gain_pct=('gain', 'mean'), accepted=('rescored', 'sum'),
        confirmed=('rescored_true', 'sum')).reset_index()
    pt['measured_rdr_pct'] = 100 * (pt.accepted - pt.confirmed) / pt.accepted
    pt['gain_pct'] = 100 * pt.added_per_run / pt.baseline_per_run   # ratio of the printed averages
    pt['tissue'] = pt.tissue.map(TISSUE)
    pt = label(pt)
    save(pt.rename(columns={'fdr': 'candidate_pool_fdr', 'target': 'target_rdr_pct'})[
        ['search', 'validation', 'candidate_pool_fdr', 'target_rdr_pct', 'tissue', 'runs', 'baseline_per_run',
         'added_per_run', 'added_sd', 'gain_pct', 'measured_rdr_pct']], 'TableS_per_tissue_all_searches')
    return full


def within_vs_cross(d):
    rows = []
    for (route, fdr, tgt, tissue), e in d.groupby(['route', 'fdr', 'target', 'tissue']):
        w = e[e['mode'] == 'within'].set_index('method').rescored_true
        c = e[e['mode'] == 'cross'].set_index('method').rescored_true
        k = w.index.intersection(c.index)
        # paired t-test on biological samples (heart technical triplicates averaged first); heart (2 samples): no test
        don = e.drop_duplicates('method').set_index('method').unit[k] if tissue == 'Coeur' else pd.Series(k, index=k)
        wd, cd = w[k].groupby(don).mean(), c[k].groupby(don).mean()
        p = ttest_rel(wd, cd).pvalue if len(wd) >= 3 else np.nan
        rows.append(dict(search=ROUTE[route], candidate_pool_fdr=fdr, target_rdr_pct=tgt, tissue=TISSUE[tissue],
                         runs=len(k), samples=len(wd), within_mean=w[k].mean(), within_sd=w[k].std(), cross_mean=c[k].mean(),
                         cross_sd=c[k].std(), difference=w[k].mean() - c[k].mean(), paired_t_p=p))
    t = pd.DataFrame(rows)
    save(t, 'TableS_within_vs_cross_paired_t')
    return t


def matched_yield():
    s = pd.read_csv(GRID / 'derived/matched_yield_abundance_summary.csv')
    s = s[s.target.isin(TARGETS)]
    s = label(s).rename(columns={'fdr': 'candidate_pool_fdr', 'target': 'target_rdr_pct', 'added': 'accepted_per_run',
                                  'ml_rdr': 'peptidia_rdr_pct', 'diann_rdr': 'diann_qvalue_rdr_pct',
                                  'q': 'equivalent_diann_qvalue', 'fold_lower': 'fold_lower_abundance'})
    save(s[['validation', 'candidate_pool_fdr', 'target_rdr_pct', 'accepted_per_run', 'peptidia_rdr_pct',
            'diann_qvalue_rdr_pct', 'equivalent_diann_qvalue']], 'TableS_matched_yield_summary')
    save(s[['validation', 'candidate_pool_fdr', 'target_rdr_pct', 'fold_lower_abundance']], 'TableS_abundance_fold_lower')
    t = pd.read_csv(GRID / 'derived/matched_yield_by_tissue.csv')
    t = t[t.target.isin(TARGETS)]
    t['tissue'] = t.tissue.map(TISSUE)
    t = label(t).rename(columns={'fdr': 'candidate_pool_fdr', 'target': 'target_rdr_pct', 'added': 'accepted_per_run',
                                  'ml_rdr': 'peptidia_rdr_pct', 'diann_rdr': 'diann_qvalue_rdr_pct',
                                  'q': 'equivalent_diann_qvalue_median'})
    save(t[['validation', 'candidate_pool_fdr', 'target_rdr_pct', 'tissue', 'accepted_per_run', 'peptidia_rdr_pct',
            'diann_qvalue_rdr_pct', 'equivalent_diann_qvalue_median']], 'TableS_matched_yield_per_tissue')


def quant():
    q = pd.read_csv(GRID / 'derived/quant_by_run.csv')
    q = drop_heart_library(q)
    cols = ['baseline', 'rho_1', 'rho_2', 'rho_5', 'rho_10', 'n_1', 'n_2', 'n_5', 'n_10']
    pt = q.groupby(['route', 'mode', 'fdr', 'tissue'])[cols].mean().reset_index()
    s = pt.groupby(['route', 'mode', 'fdr'])[cols].mean().reset_index()
    ren = {'fdr': 'candidate_pool_fdr', 'baseline': 'rho_baseline_peptides', 'rho_1': 'rho_added_1pct',
           'rho_2': 'rho_added_2pct', 'rho_5': 'rho_added_5pct', 'rho_10': 'rho_added_10pct', 'n_1': 'added_per_run_1pct',
           'n_2': 'added_per_run_2pct', 'n_5': 'added_per_run_5pct', 'n_10': 'added_per_run_10pct'}
    save(label(s).rename(columns=ren)[['search', 'validation'] + [ren.get(c, c) for c in ['fdr'] + cols]], 'Table3_quantification')
    pt['tissue'] = pt.tissue.map(TISSUE)
    save(label(pt).rename(columns=ren)[['search', 'validation', 'tissue'] + [ren.get(c, c) for c in ['fdr'] + cols]],
         'TableS_quantification_per_tissue')


def proteins():
    p = pd.read_csv(GRID / 'derived/protein_by_run.csv')
    p = p[p.target.isin(TARGETS)]
    p = drop_heart_library(p)
    cols = ['baseline_groups', 'deepened', 'promoted', 'new_1', 'new_ge2', 'deepened_pct', 'promoted_pct', 'new_1_pct',
            'new_ge2_pct', 'gaining_evidence_pct']
    pt = p.groupby(['route', 'mode', 'fdr', 'target', 'tissue'])[cols].mean().reset_index()
    s = pt.groupby(['route', 'mode', 'fdr', 'target'])[cols].mean().reset_index()
    s['new_groups'] = s.new_1 + s.new_ge2
    for k in ('deepened', 'promoted', 'new_1', 'new_ge2'): s[k + '_pct'] = 100 * s[k] / s.baseline_groups   # ratio of the printed averages
    s['gaining_evidence_pct'] = s.deepened_pct + s.promoted_pct + s.new_1_pct + s.new_ge2_pct
    s['new_groups_pct'] = 100 * s.new_groups / s.baseline_groups
    s['share_new_with_one_peptide_pct'] = 100 * s.new_1 / s.new_groups
    ren = {'fdr': 'candidate_pool_fdr', 'target': 'target_rdr_pct'}
    save(label(s).rename(columns=ren).drop(columns=['route', 'mode']), 'TableS_protein_groups_summary')
    pt['tissue'] = pt.tissue.map(TISSUE)
    save(label(pt).rename(columns=ren).drop(columns=['route', 'mode']), 'TableS_protein_groups_per_tissue')


def importance():
    parts = []
    for f in (GRID / 'decoy').glob('*/FASTA/*/*_fdr*/importance.csv'):
        parts.append(pd.read_csv(f).assign(mode=f.parts[-5], tissue=f.parts[-3], unit=f.parent.name,
                                           fdr=int(f.parent.name.split('_fdr')[-1])))
    d = pd.concat(parts, ignore_index=True)
    t = d.groupby(['mode', 'fdr', 'feature']).gain.agg(['mean', 'std', 'count']).reset_index()
    t['rank'] = t.groupby(['mode', 'fdr'])['mean'].rank(ascending=False, method='first').astype(int)
    t = label(t.sort_values(['mode', 'fdr', 'rank']))
    save(t.rename(columns={'fdr': 'candidate_pool_fdr', 'mean': 'mean_gain', 'std': 'sd_gain', 'count': 'n_models'})[
        ['validation', 'candidate_pool_fdr', 'rank', 'feature', 'mean_gain', 'sd_gain', 'n_models']], 'TableS_feature_importance')
    return t


def dilution():
    d = pd.concat(pd.read_csv(f) for f in (GRID / 'dilution').glob('*/results.csv'))
    d = d[d.target.isin(TARGETS)]
    g = d.groupby(['load_pg', 'target']).agg(injections=('run', 'nunique'), baseline_total=('own_baseline', 'sum'),
                                              accepted=('accepted', 'sum'), added_total=('true', 'sum'),
                                              recoverable_total=('ceiling', 'sum')).reset_index()
    g['gain_pct'] = 100 * g.added_total / g.baseline_total
    g['measured_rdr_pct'] = 100 * (g.accepted - g.added_total) / g.accepted
    save(g.rename(columns={'target': 'target_rdr_pct'}), 'TableS_dilution_series')
    # post hoc sensitivity: calibration on the two nearest loads
    c = pd.read_csv(ROOT / 'results/revision/strict_calibration_study/per_run.csv')
    c = c[(c.kind == 'dilution') & (c.target.isin(TARGETS))]
    c['load_pg'] = c.unit.str.replace('pg', '').astype(int)
    base = d[['run', 'own_baseline']].drop_duplicates().rename(columns={'run': 'sample'})
    c = c.merge(base, on='sample', how='left')
    n = c.groupby(['load_pg', 'target']).agg(baseline_total=('own_baseline', 'sum'), accepted=('NEAR_acc', 'sum'),
                                             added_total=('NEAR_true', 'sum'), main_rule_added=('G5_true', 'sum')).reset_index()
    n['gain_pct'] = 100 * n.added_total / n.baseline_total
    n['measured_rdr_pct'] = 100 * (n.accepted - n.added_total) / n.accepted
    save(n.rename(columns={'target': 'target_rdr_pct'}), 'TableS_dilution_nearest_loads_posthoc')


def msfragger():
    m = pd.read_csv(GRID / 'msfragger_protfeat/beyond_diann_cutoff.csv')   # adapter with run-level protein evidence
    m = m[m.target.isin(TARGETS)]
    m['gain'] = 100 * m.true / m.diann_baseline
    t = m.groupby(['target', 'tissue']).agg(baseline=('diann_baseline', 'mean'), added=('true', 'mean'), gain=('gain', 'mean'),
                                            acc=('accepted', 'sum'), tru=('true', 'sum'), cand=('candidates', 'mean'),
                                            ceil=('ceiling', 'mean')).reset_index()
    s = t.groupby('target').agg(diann_baseline_per_run=('baseline', 'mean'), candidates_per_run=('cand', 'mean'),
                                confirmed_candidates_per_run=('ceil', 'mean'), added_per_run=('added', 'mean'),
                                gain_pct=('gain', 'mean'), accepted=('acc', 'sum'), confirmed=('tru', 'sum')).reset_index()
    s['measured_rdr_pct'] = np.where(s.accepted > 0, 100 * (s.accepted - s.confirmed) / s.accepted.where(s.accepted > 0), np.nan)
    save(s.rename(columns={'target': 'target_rdr_pct', 'accepted': 'accepted_all_runs', 'confirmed': 'confirmed_all_runs'}),
         'TableS_msfragger_beyond_diann')
    feats = json.loads((GRID / 'msfragger_protfeat/FEATURES.json').read_text())
    run_level = {'msf_q': "Percolator q-value of the peptide in the run", 'msf_score': "Percolator score of the peptide in the run",
                 'sib_conf': 'Other peptides of the same protein family in the run at Percolator q <= 1%',
                 'sib_best': 'Best Percolator score among the other peptides of the same protein family in the run'}
    if isinstance(feats, dict):
        rows = [dict(group='MSFragger .pin column', feature=f) for f in feats['pin_features'] if f not in run_level]
        rows += [dict(group='Run-level Percolator and protein evidence', feature=f'{k}: {v}') for k, v in run_level.items() if k in feats['pin_features']]
        rows.append(dict(group='PeptiDIA sequence descriptors',
                         feature=f"{feats['sequence_features']} descriptors: peptide length and amino-acid counts and frequencies (Table S1)"))
    else:
        rows = [dict(group='', feature=f) for f in feats]
    save(pd.DataFrame(rows), 'TableS_msfragger_features')


def entrapment():
    e = pd.concat(pd.read_csv(f) for f in (GRID / 'entrapment/within').glob('*/*/*/results.csv'))
    e = e[e.target.isin(TARGETS)]
    t = e.groupby(['route', 'target']).agg(runs=('sample', 'nunique'), accepted=('accepted', 'sum'),
                                           entrapment_hits=('entrapment', 'sum'), confirmed=('true', 'sum')).reset_index()
    t['estimated_fdp_pct'] = 200 * t.entrapment_hits / t.accepted
    t['measured_rdr_pct'] = 100 * (t.accepted - t.confirmed) / t.accepted
    t = label(t).rename(columns={'target': 'target_rdr_pct'})
    t['candidate_pool_fdr'] = 50
    save(t[['search', 'candidate_pool_fdr', 'target_rdr_pct', 'runs', 'accepted', 'entrapment_hits', 'estimated_fdp_pct',
            'measured_rdr_pct']], 'TableS_entrapment')


def decoys():
    d = decoy_rates()
    rows = []
    for heart in (True, False):
        e = d if heart else drop_heart_library(d)
        g = e.groupby(['route', 'mode', 'fdr', 'target']).apply(
            lambda x: pd.Series({'runs': x['sample'].nunique(), 'accepted_targets': x.accepted_targets.sum(),
                                 'accepted_decoys': x.accepted_decoys.sum(),
                                 'decoys_per_100_accepted': 100 * x.accepted_decoys.sum() / x.accepted_targets.sum(),
                                 'runs_with_zero_decoys': int((x.accepted_decoys == 0).sum())}), include_groups=False).reset_index()
        g['heart_within_library'] = 'included' if heart else 'excluded'
        rows.append(g)
    t = pd.concat(rows)
    t = t[~((t.route != 'LIBRARY') & (t.heart_within_library == 'included')) | (t['mode'] == 'cross') | (t.route != 'LIBRARY')]
    t = t[~((t.heart_within_library == 'included') & ~((t.route == 'LIBRARY') & (t['mode'] == 'within')))]
    t = label(t).rename(columns={'fdr': 'candidate_pool_fdr', 'target': 'target_rdr_pct'})
    save(t[['search', 'validation', 'candidate_pool_fdr', 'target_rdr_pct', 'heart_within_library', 'runs', 'accepted_targets',
            'accepted_decoys', 'decoys_per_100_accepted', 'runs_with_zero_decoys']], 'TableS_decoys')


def strip_paths(cmd):
    out, skip = [], False
    toks = shlex.split(cmd) if isinstance(cmd, str) else list(cmd)
    i = 0
    while i < len(toks):
        t = toks[i]
        if t.endswith('diann-linux'):out.append('diann');i += 1;continue
        if t in ('--f', '--lib', '--fasta', '--out') and i + 1 < len(toks):
            v = Path(toks[i + 1]).name
            if t == '--f':
                if out and out[-1].startswith('--f <'):i += 2;continue
                v = '<run files>' if toks[i + 2:i + 3] == ['--f'] else '<run file>'
            if t == '--out':v = '<output>'
            if t == '--lib':v = '<empirical library of the test donor>' if v.endswith('.parquet') else '<predicted library (UniProt proteome)>'
            if t == '--fasta':v = '<UniProt proteome>'
            out.append(f'{t} {v}');i += 2;continue
        if t in ('--threads', '--verbose'):i += 2;continue
        out.append(t);i += 1
    return ' '.join(out)


def commands():
    rows = []
    mbr = (R / 'mbr_Foie/B20_mbr_fdr20/report.log.txt').read_text().splitlines()
    line = next(l for l in mbr if 'diann-linux' in l)
    rows.append(dict(search='MBR (all fast-gradient runs of one tissue, searched together)', command=strip_paths(line)))
    plan = json.loads((R / 'nested_library_plan/PLAN.json').read_text())['units'][0]
    rows.append(dict(search="Empirical library build (other donors' long-gradient runs)", command=strip_paths(plan['library_command'])))
    s = next(x for x in plan['searches'] if x['role'] == 'test' and x['fdr'] == 20)
    rows.append(dict(search='Fast-gradient run against the empirical library', command=strip_paths(s['command'])))
    common = ('--cut K*,R* --missed-cleavages 1 --met-excision --unimod4 --var-mods 0 --min-pep-len 7 --max-pep-len 30 '
              '--min-pr-charge 1 --max-pr-charge 4 --min-pr-mz 300 --max-pr-mz 1800 --min-fr-mz 200 --max-fr-mz 1800')
    rows.insert(0, dict(search='Library-free (each run alone; predicted library from the FASTA)',
                        command=f'diann --f <run file> --lib <predicted library (UniProt proteome)> --fasta <UniProt proteome> --out <output> --qvalue <0.01 | 0.2 | 0.5> {common}'))
    rows.append(dict(search='Decoy searches (all three searches)', command='same commands with --report-decoys added'))
    for r in rows:   # each search was run at 1%, 20% and 50% FDR (the library build only at 1%)
        if not r['search'].startswith('Empirical library build'):
            r['command'] = re.sub(r'--qvalue [0-9.]+', '--qvalue <0.01 | 0.2 | 0.5>', r['command'])
        r['command'] = r['command'].replace('<empirical library of the test donor>', "<empirical library built from the other donors' long-gradient runs>")
    save(pd.DataFrame(rows), 'TableS_diann_commands')


def ceiling(d):
    e = d[(d.route == 'FASTA') & (d['mode'] == 'within') & (d.target == 1.0)]
    t = e.pivot_table(index=['tissue', 'method'], columns='fdr', values='ceiling').reset_index()
    b = e[e.fdr == 20][['method', 'route_baseline']]
    t = t.merge(b, on='method')
    s = t.groupby('tissue').agg(runs=('method', 'nunique'), baseline_per_run=('route_baseline', 'mean'),
                                recoverable_fdr20=(20, 'mean'), recoverable_fdr50=(50, 'mean')).reset_index()
    # as in R1 Figure 2: mean over runs of the per-run percentage
    t['p20'] = 100 * t[20] / t.route_baseline
    t['p50'] = 100 * t[50] / t.route_baseline
    pp = t.groupby('tissue')[['p20', 'p50']].mean()
    s['recoverable_fdr20_pct'] = 100 * s.recoverable_fdr20 / s.baseline_per_run   # ratio of the printed averages
    s['recoverable_fdr50_pct'] = 100 * s.recoverable_fdr50 / s.baseline_per_run
    s['tissue'] = s.tissue.map(TISSUE)
    save(s, 'Figure2_data_recoverable')
    return s


def main():
    d = grid()
    ceiling(d)
    table1_library_free(d)
    table2_routes(d)
    within_vs_cross(d)
    matched_yield()
    quant()
    proteins()
    importance()
    dilution()
    msfragger()
    entrapment()
    decoys()
    commands()
    print('tables written to', ROOT / 'results/revision/r2_assets/tables')


if __name__ == '__main__':
    main()
