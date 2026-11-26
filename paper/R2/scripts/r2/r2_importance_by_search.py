#!/usr/bin/env python3
"""Feature importance for each search (library-free, MBR, empirical library).

Gain importance of the strict fold models fitted by strict_decoy_consistent.py, which are
the grid's own models (same training rows, folds and parameters) for all three searches.
Mean and SD over every fold model of every held-out donor, per validation and candidate pool.
Writes tables/TableS_feature_importance_by_search.csv and, in the Figure 5 layout,
figures/FigureS_importance_MBR.png and FigureS_importance_EmpiricalLibrary.png.
"""
import glob, sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from r2_common import OUT, TABLES, GRID
import r2_plot_figure5

SEARCH = {'FASTA': 'Library-free', 'MBR': 'MBR', 'LIBRARY': 'Empirical library'}
VAL = {'within': 'Within-tissue', 'cross': 'Cross-tissue'}

def main():
    parts = []
    for f in glob.glob(str(GRID / 'decoy_consistent' / '*' / '*' / '*' / '*_fdr*' / 'importance.csv')):
        p = Path(f)
        parts.append(pd.read_csv(f).assign(mode=p.parts[-5], route=p.parts[-4], tissue=p.parts[-3],
                                           fdr=int(p.parent.name.split('_fdr')[-1])))
    d = pd.concat(parts, ignore_index=True)
    # heart within-tissue empirical library is excluded everywhere else (one training donor), so here too
    d = d[~((d.route == 'LIBRARY') & (d['mode'] == 'within') & (d.tissue == 'Coeur'))]
    print(d.groupby(['route', 'mode', 'fdr']).tissue.nunique().to_string())
    t = d.groupby(['route', 'mode', 'fdr', 'feature']).gain.agg(mean_gain='mean', sd_gain='std').reset_index()
    t['rank'] = t.groupby(['route', 'mode', 'fdr']).mean_gain.rank(ascending=False, method='first').astype(int)
    t['search'] = t.route.map(SEARCH); t['validation'] = t['mode'].map(VAL)
    t = t.rename(columns={'fdr': 'candidate_pool_fdr'}).sort_values(['route', 'mode', 'candidate_pool_fdr', 'rank'])
    t[['search', 'validation', 'candidate_pool_fdr', 'rank', 'feature', 'mean_gain', 'sd_gain']].round(2) \
        .to_csv(TABLES / 'TableS_feature_importance_by_search.csv', index=False)
    for route, name in (('MBR', 'FigureS_importance_MBR'), ('LIBRARY', 'FigureS_importance_EmpiricalLibrary')):
        x = t[t.route == route].copy()
        x['Condition'] = 'FDR' + x.candidate_pool_fdr.astype(str) + ' ' + x['mode'].map({'within': 'Within-Tissue', 'cross': 'Cross-Tissue'})
        src = OUT / 'fig_inputs' / f'TABLE_S7_strict_{route}.csv'
        x.rename(columns={'rank': 'No.', 'feature': 'Feature', 'mean_gain': 'Mean Importance', 'sd_gain': 'Std Importance'}) \
            [['Condition', 'No.', 'Feature', 'Mean Importance', 'Std Importance']].sort_values(['Condition', 'No.']).to_csv(src, index=False)
        r2_plot_figure5.main(src, name)
    for (r, m, f), x in t.groupby(['route', 'mode', 'candidate_pool_fdr']):
        print(f'{SEARCH[r]:18s} {m:6s} FDR{f}: ' + ', '.join(x.nsmallest(5, 'rank').feature))

if __name__ == '__main__':
    main()
