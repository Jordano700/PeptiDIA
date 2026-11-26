"""Shared loading and averaging rules for the second-revision tables and figures.

Every number in results/revision/r2_assets/ is computed with these rules:
- "added": confirmed peptides PeptiDIA adds to a run beyond that search's own 1%
  list (rescored_true);
- counts and gains are averaged over the runs of a tissue, then over tissues;
- gain % = added / that search's 1% list x 100, per run, averaged the same way;
- measured RDR = unconfirmed added / all added, pooled over runs;
- heart (Coeur) is excluded from within-tissue empirical-library averages (two donors;
  the cutoff fails) and reported separately.
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
GRID = ROOT / 'results/revision/strict_final_v3'
OUT = ROOT / 'results/revision/r2_assets'
TABLES = OUT / 'tables'
FIGURES = OUT / 'figures'
TISSUE = {'Artere': 'Artery', 'Coeur': 'Heart', 'Colon': 'Colon', 'Foie': 'Liver',
          'Gras': 'Adipose', 'Ileon': 'Ileum'}
ORDER = ['Artery', 'Heart', 'Colon', 'Liver', 'Adipose', 'Ileum']
ROUTE = {'FASTA': 'Library-free', 'MBR': 'MBR', 'LIBRARY': 'Empirical library'}
MODE = {'within': 'Within-tissue', 'cross': 'Cross-tissue'}
TARGETS = [1.0, 2.0, 5.0, 10.0]


def grid():
    d = pd.read_csv(GRID / 'ALL_RESULTS.csv')
    d = d[d.target.isin(TARGETS)].copy()
    d['tissue_name'] = d.tissue.map(TISSUE)
    d['gain'] = 100 * d.rescored_true / d.route_baseline
    return d


def drop_heart_library(d, mode_col='mode', route_col='route', tissue_col='tissue'):
    """Remove within-tissue empirical-library heart rows (reported separately)."""
    bad = (d[mode_col] == 'within') & (d[route_col] == 'LIBRARY') & (d[tissue_col] == 'Coeur')
    return d[~bad]


def summarise(e):
    """Mean over runs of a tissue, then over tissues; RDR pooled over runs."""
    t = e.groupby('tissue').agg(baseline=('route_baseline', 'mean'), added=('rescored_true', 'mean'),
                                gain=('gain', 'mean'), ceiling=('ceiling', 'mean'))
    acc, tru = e.rescored.sum(), e.rescored_true.sum()
    return pd.Series({'runs': e['method'].nunique(), 'baseline_per_run': t.baseline.mean(),
                      'added_per_run': t.added.mean(), 'gain_pct': 100 * t.added.mean() / t.baseline.mean(),
                      'measured_rdr_pct': 100 * (acc - tru) / acc if acc else np.nan,
                      'recoverable_per_run': t.ceiling.mean()})


def save(df, name, index=False):
    TABLES.mkdir(parents=True, exist_ok=True)
    p = TABLES / f'{name}.csv'
    df.to_csv(p, index=index, float_format='%.6g')
    return p
