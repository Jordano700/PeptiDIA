#!/usr/bin/env python3
"""Two SI tables added in R2.

TableS_split_effect.csv: gain at the 1% target in the previous version (training and test peptides
  not separated; values as printed in the first-revision manuscript, PeptiDIA_revised_clean.docx,
  Results) next to this version (Table 2 / Table S8 values).
TableS_cutoff_family_disjoint.csv: cutoff sensitivity (strict_cutoff_family_disjoint.py outputs):
  the reported cutoff vs a cutoff chosen after also removing calibration candidates that share a
  protein family with, or contain / are contained in, a tested peptide.
TableS_msfragger_standalone.csv: MSFragger-DIA used on its own (Percolator 1% list as baseline).
"""
import glob, sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from r2_common import TABLES, GRID

R1 = {  # first-revision manuscript, gain (%) at the 1% target, each search's own 1% list
 ('Library-free', 'Within-tissue', 20): 30.0, ('Library-free', 'Within-tissue', 50): 33.6,
 ('Library-free', 'Cross-tissue', 20): 27.9, ('Library-free', 'Cross-tissue', 50): 25.2,
 ('MBR', 'Within-tissue', 20): 48.7, ('MBR', 'Within-tissue', 50): 55.7,
 ('Empirical library', 'Within-tissue', 20): 46.7, ('Empirical library', 'Within-tissue', 50): 58.0}

def split_effect():
    r = pd.read_csv(TABLES / 'TableS_routes_all_operating_points.csv'); r = r[r.target_rdr_pct == 1]
    rows = []
    for (s, v, f), g in sorted(R1.items()):
        x = r[(r.search == s) & (r.validation == v) & (r.candidate_pool_fdr == f)].iloc[0]
        rows.append(dict(search=s, validation=v, candidate_pool_fdr=f, previous_gain_pct=g, gain_pct=round(x.gain_pct, 1),
                         added_per_run=round(x.added_per_run), measured_rdr_pct=round(x.measured_rdr_pct, 2)))
    for v in ('Within-tissue', 'Cross-tissue'):
        for f in (20, 50):
            x = r[(r.validation == v) & (r.candidate_pool_fdr == f)]
            for s in ('MBR', 'Empirical library'):
                if (s, v, f) in R1: continue
                y = x[x.search == s].iloc[0]
                rows.append(dict(search=s, validation=v, candidate_pool_fdr=f, previous_gain_pct=float('nan'), gain_pct=round(y.gain_pct, 1),
                                 added_per_run=round(y.added_per_run), measured_rdr_pct=round(y.measured_rdr_pct, 2)))
    d = pd.DataFrame(rows); d['o'] = d.search.map({'Library-free': 0, 'MBR': 1, 'Empirical library': 2})
    d.sort_values(['o', 'validation', 'candidate_pool_fdr'], ascending=[True, False, True]).drop(columns='o') \
        .to_csv(TABLES / 'TableS_split_effect.csv', index=False)

def cutoff_family_disjoint():
    d = pd.concat([pd.read_csv(f) for f in glob.glob(str(GRID / 'cutoff_family_disjoint' / '*.csv'))])
    d = d[~((d.route == 'LIBRARY') & (d['mode'] == 'within') & (d.tissue == 'Coeur'))]
    t = d.groupby(['route', 'mode', 'fdr', 'target', 'cutoff', 'tissue']).agg(a=('rescored_true', 'mean'), n=('rescored', 'sum'),
                                                                              tt=('rescored_true', 'sum'), cal=('cal_rows', 'mean')).reset_index()
    s = t.groupby(['route', 'mode', 'fdr', 'target', 'cutoff']).agg(added=('a', 'mean'), n=('n', 'sum'), tt=('tt', 'sum'), cal=('cal', 'mean')).reset_index()
    s['rdr'] = 100 * (s.n - s.tt) / s.n
    w = s.pivot_table(index=['route', 'mode', 'fdr', 'target'], columns='cutoff', values=['added', 'rdr', 'cal']).reset_index()
    out = pd.DataFrame({'search': w.route.map({'FASTA': 'Library-free', 'MBR': 'MBR', 'LIBRARY': 'Empirical library'}),
                        'validation': w['mode'].map({'within': 'Within-tissue', 'cross': 'Cross-tissue'}),
                        'candidate_pool_fdr': w.fdr, 'target_rdr_pct': w.target,
                        'reported_added_per_run': w[('added', 'grid')].round(0), 'reported_rdr_pct': w[('rdr', 'grid')].round(2),
                        'strict_cutoff_added_per_run': w[('added', 'family_disjoint')].round(0), 'strict_cutoff_rdr_pct': w[('rdr', 'family_disjoint')].round(2),
                        'calibration_rows_kept_pct': (100 * w[('cal', 'family_disjoint')] / w[('cal', 'grid')]).round(0)})
    out = out[out.target_rdr_pct.isin([1, 2])]
    out['o'] = out.search.map({'Library-free': 0, 'MBR': 1, 'Empirical library': 2})
    out.sort_values(['candidate_pool_fdr', 'target_rdr_pct', 'o', 'validation'], ascending=[True, True, True, False]).drop(columns='o') \
        .to_csv(TABLES / 'TableS_cutoff_family_disjoint.csv', index=False)

def msfragger_standalone():
    """MSFragger-DIA on its own (strict_msfragger_standalone.py --qsource mokapot): baseline = Percolator
    (mokapot) 1% list per run; pool = 1% < q <= 20% or 50%. Means over runs, then tissues; RDR pooled."""
    d = pd.read_csv(GRID / 'msfragger_protfeat' / 'standalone_mokapot.csv'); d['gain'] = 100 * d.true / d.msf_baseline
    t = d.groupby(['pool_fdr', 'target', 'tissue']).agg(b=('msf_baseline', 'mean'), c=('candidates', 'mean'), r=('ceiling', 'mean'),
                                                       a=('true', 'mean'), g=('gain', 'mean'), n=('accepted', 'sum'), tt=('true', 'sum'), runs=('sample', 'nunique'))
    s = t.groupby(['pool_fdr', 'target']).agg(runs=('runs', 'sum'), baseline_per_run=('b', 'mean'), candidates_per_run=('c', 'mean'),
                                              recoverable_per_run=('r', 'mean'), added_per_run=('a', 'mean'), gain_pct=('g', 'mean'),
                                              accepted_all_runs=('n', 'sum'), confirmed_all_runs=('tt', 'sum')).reset_index()
    s['measured_rdr_pct'] = 100 * (s.accepted_all_runs - s.confirmed_all_runs) / s.accepted_all_runs
    s['gain_pct'] = 100 * s.added_per_run / s.baseline_per_run   # ratio of the printed averages
    s.rename(columns={'pool_fdr': 'candidate_pool_fdr', 'target': 'target_rdr_pct'}).round(2).to_csv(TABLES / 'TableS_msfragger_standalone.csv', index=False)


if __name__ == '__main__':
    split_effect(); cutoff_family_disjoint(); msfragger_standalone()
    for n in ('TableS_split_effect', 'TableS_cutoff_family_disjoint', 'TableS_msfragger_standalone'):
        print(pd.read_csv(TABLES / f'{n}.csv').to_string(index=False))
