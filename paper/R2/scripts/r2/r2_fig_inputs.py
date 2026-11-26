"""Write the strict v2 results in the column layouts the R1 plotting scripts read.

The R2 figure scripts (r2_plot_*.py) are copies of the R1 scripts with only their
input and output paths changed; this file builds those inputs.
- COMBINED_strict.csv: one row per run x search x mode x pool x target, with the R1
  column names (fdr, target_rdr, tissue, mode, sample, additional_peptides, ceiling,
  actual_rdr) plus 'route'. additional_peptides = confirmed peptides added beyond that
  search's own 1% list (rescored_true); actual_rdr = measured RDR of that run (%).
- TABLE_S7_strict.csv: feature importance in the R1 Table S7 layout (Condition, No.,
  Feature, Mean Importance, Std Importance).
- route_summary_strict.csv: per search/mode/pool/target means for Figure 6.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from r2_common import OUT, TABLES, grid

INP = OUT / 'fig_inputs'


def main():
    INP.mkdir(parents=True, exist_ok=True)
    d = grid()
    c = pd.DataFrame({'route': d.route, 'fdr': d.fdr, 'target_rdr': d.target, 'tissue': d.tissue_name,
                      'mode': d['mode'], 'sample': d['method'], 'unit': d['unit'], 'additional_peptides': d.rescored_true,
                      'ceiling': d.ceiling,
                      'actual_rdr': np.where(d.rescored > 0, 100 * (d.rescored - d.rescored_true) / d.rescored.where(d.rescored > 0), 0.0)})
    c.to_csv(INP / 'COMBINED_strict.csv', index=False)
    imp = pd.read_csv(TABLES / 'TableS_feature_importance.csv')
    imp['Condition'] = 'FDR' + imp.candidate_pool_fdr.astype(str) + ' ' + imp.validation.map(
        {'Within-tissue': 'Within-Tissue', 'Cross-tissue': 'Cross-Tissue'})
    imp.rename(columns={'rank': 'No.', 'feature': 'Feature', 'mean_gain': 'Mean Importance',
                        'sd_gain': 'Std Importance'})[['Condition', 'No.', 'Feature', 'Mean Importance', 'Std Importance']] \
        .sort_values(['Condition', 'No.']).to_csv(INP / 'TABLE_S7_strict.csv', index=False)
    r = pd.read_csv(TABLES / 'TableS_routes_all_operating_points.csv')
    r['route'] = r.search.map({'Library-free': 'FASTA', 'MBR': 'MBR', 'Empirical library': 'LIBRARY'})
    r['mode'] = r.validation.map({'Within-tissue': 'within', 'Cross-tissue': 'cross'})
    r.rename(columns={'candidate_pool_fdr': 'fdr', 'target_rdr_pct': 'target'}).to_csv(INP / 'route_summary_strict.csv', index=False)

    # R1 layouts of Paper/results_tables/replot_fig3_4_sharedY.py (Figures 3/4) and of
    # generate_fdr_calibration_figure() in Paper/publication_figures/generate_figures_FDR20.py
    # (Figures S3/S4): library-free search unless a route is named.
    fr = {'Artery': 'Artere', 'Heart': 'Coeur', 'Colon': 'Colon', 'Liver': 'Foie', 'Adipose': 'Gras', 'Ileum': 'Ileon'}
    for route in ('FASTA', 'MBR', 'LIBRARY'):
        e = c[c.route == route]
        if route == 'LIBRARY':
            e = e[~((e['mode'] == 'within') & (e.tissue == 'Heart'))]
        det = pd.DataFrame({'fdr_input': e.fdr, 'tissue': e.tissue.map(fr), 'target_fdr': e.target_rdr,
                            'validation_type': e['mode'].map({'within': 'Within-Tissue', 'cross': 'Cross-Tissue'}),
                            'test_method': e['sample'], 'ml_peptides': e.additional_peptides,
                            'actual_fdr': e.actual_rdr, 'dataset': e.tissue.map(fr), 'test_dataset': e.tissue.map(fr), 'donor': e.unit})
        det.to_csv(INP / f'detailed_{route}.csv', index=False)
    f2 = pd.read_csv(TABLES / 'Figure2_data_recoverable.csv')
    pd.DataFrame({'Tissue': f2.tissue, 'N': f2.runs, 'Baseline': f2.baseline_per_run.round(0).astype(int),
                  'Recoverable@20': f2.recoverable_fdr20.round(0).astype(int),
                  'Recoverable@50': f2.recoverable_fdr50.round(0).astype(int),
                  '%Increase@20': f2.recoverable_fdr20_pct.round(1), '%Increase@50': f2.recoverable_fdr50_pct.round(1)}) \
        .to_csv(INP / 'peptide_recovery_potential_summary_strict.csv', index=False)
    print('fig inputs written to', INP)


if __name__ == '__main__':
    main()
