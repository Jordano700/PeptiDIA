"""Table S5 data: PeptiDIA with and without separation of training and test peptides, same pipeline otherwise.

Without separation: results/revision/noseparation_v3 (dev/revision/noseparation_runner.py: donors held out only; the
held-out donor's candidates scored by one model trained on all training rows; threshold from training rows scored out
of sample by 5 random row folds). With separation: the strict grid (strict_final_v3). Both summarised with the same
rule (r2_common.summarise): 1% target, per run then tissue then over tissues; RDR pooled; heart excluded from the
within-tissue empirical library. Writes tables/TableS_split_effect.csv (replaces the version built from first-revision
numbers, kept as TableS_split_effect_R1numbers.csv).
"""
import glob, sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from r2_common import ROOT, ROUTE, MODE, grid, drop_heart_library, summarise, TABLES

ns = pd.concat([pd.read_csv(f) for f in glob.glob(str(ROOT / 'results/revision/noseparation_v3/*/*/*/*/results.csv'))], ignore_index=True)
ns['gain'] = 100 * ns.rescored_true / ns.route_baseline
rows = []
for name, d in (('without', ns), ('with', grid())):
    d = drop_heart_library(d[d.target == 1.0])
    s = d.groupby(['route', 'mode', 'fdr']).apply(summarise, include_groups=False).reset_index()
    s['which'] = name; rows.append(s)
s = pd.concat(rows)
w = s.pivot_table(index=['route', 'mode', 'fdr'], columns='which', values=['gain_pct', 'added_per_run', 'measured_rdr_pct', 'runs']).reset_index()
w.columns = ['_'.join([c for c in col if c]) for col in w.columns]
w['search'] = w.route.map(ROUTE); w['validation'] = w['mode'].map(MODE)
w['o'] = w.route.map({'FASTA': 0, 'MBR': 1, 'LIBRARY': 2}); w['v'] = w['mode'].map({'within': 0, 'cross': 1})
w = w.sort_values(['o', 'v', 'fdr'])
out = w[['search', 'validation', 'fdr', 'runs_without', 'gain_pct_without', 'added_per_run_without', 'measured_rdr_pct_without',
         'gain_pct_with', 'added_per_run_with', 'measured_rdr_pct_with']].rename(columns={'fdr': 'candidate_pool_fdr'})
old = TABLES / 'TableS_split_effect.csv'
keep = TABLES / 'TableS_split_effect_R1numbers.csv'
if old.exists() and not keep.exists(): old.rename(keep)
out.to_csv(old, index=False, float_format='%.6g')
print(out.round(2).to_string(index=False))
