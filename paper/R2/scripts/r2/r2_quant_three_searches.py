"""Abundance (Figure S5 / Table S15) and Quantity.Quality (Figure S6 / Table S16) for all three searches.

Definitions are unchanged from the library-free versions (r2_plot_figure_s8.py, r2_plot_quality.py); only the search
changes. Quantities and Quantity.Quality come from each search's own DIA-NN output for the run (library-free per-run
reports, the joint MBR report of the tissue, the donor-excluded empirical-library search).
  Abundance: baseline = the search's fast 1% peptides also in the long-gradient reference; recovered = confirmed peptides
  added by PeptiDIA at the target (not in the baseline); fold lower = 2 ** (median log2 baseline - median log2 recovered)
  per run (runs with >= 10 recovered), median over runs. Quantity = summed Precursor.Quantity per Modified.Sequence.
  Quantity.Quality: within-tissue models; in each run candidates are ranked by PeptiDIA score; panels take the top 10%,
  20%, 50% and all candidates; confirmed vs unconfirmed (long-gradient reference); highest precursor value per peptide;
  Mann-Whitney U per tissue. Baseline peptides' Quantity.Quality is reported alongside.
Within-tissue empirical library: heart not included.
"""
import sys, os, glob
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import mannwhitneyu
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(ROOT / 'src'))
os.chdir(ROOT)
GRID = ROOT / 'results/revision/strict_final_v3'; TAB = ROOT / 'results/revision/r2_assets/tables'
FIG = ROOT / 'results/revision/r2_assets/figures/drafts'
TIS = ['Artere', 'Coeur', 'Colon', 'Foie', 'Gras', 'Ileon']
LAB = {'Artere': 'Artery', 'Coeur': 'Heart', 'Colon': 'Colon', 'Foie': 'Liver', 'Gras': 'Adipose', 'Ileon': 'Ileum'}
ROUTES = [('FASTA', 'Library-free'), ('MBR', 'MBR'), ('LIBRARY', 'Empirical library')]
RDRS = [1.0, 2.0, 5.0, 10.0]; TOPS = [(0.10, 'Top 10%'), (0.20, 'Top 20%'), (0.50, 'Top 50%'), (1.00, 'All candidates')]

from reproducible_model_api import ReproducibleModelAPI
from paper_tables import FEATURES
from strict_final_runner import Data
api = ReproducibleModelAPI(threads=4); api.feature_selection = FEATURES.copy(); D = Data(api)
RUN_OF = {m: (t, r) for t in TIS for r, m in D.methods[t].items()}
_cache = {}
def rows(route, m, fdr):
    k = (route, m, fdr)
    if k not in _cache:
        t, r = RUN_OF[m]; d, _ = D.rows(route, t, r, fdr)
        d = d.copy(); d['Precursor.Quantity'] = pd.to_numeric(d['Precursor.Quantity'], errors='coerce')
        _cache[k] = d
    return _cache[k]
def qty(d):
    x = d[d['Precursor.Quantity'] > 0]; return x.groupby('Modified.Sequence')['Precursor.Quantity'].sum()

# ------------------------------------------------------------------ abundance
ab = []
for route, name in ROUTES:
    for mode in ('within', 'cross'):
        for fdr in (20, 50):
            acc = pd.concat([pd.read_parquet(f) for f in glob.glob(str(GRID / mode / route / '*' / f'*_fdr{fdr}' / 'accepted.parquet'))])
            if route == 'LIBRARY' and mode == 'within': acc = acc[~acc['sample'].str.startswith('Coeur')]
            acc = acc[acc.from_model & acc.in_truth]
            for rdr in RDRS:
                per, npep = [], 0
                for m, g in acc[acc.target == rdr].groupby('sample'):
                    ref = D.reference(m); b1 = qty(rows(route, m, 1)); B = set(b1.index) & ref
                    if len(B) < 30: continue
                    R = set(g.Modified_Sequence) - B
                    if len(R) < 10: continue
                    rl = np.log2(qty(rows(route, m, fdr)).reindex(list(R)).dropna())
                    per.append(2 ** (float(np.log2(b1.reindex(list(B))).median()) - float(rl.median()))); npep += len(rl)
                ab.append(dict(search=name, validation=f'{mode.capitalize()}-tissue', candidate_pool_fdr=fdr, target_rdr_pct=int(rdr),
                               fold_lower=round(float(np.median(per)), 2) if per else np.nan, runs=len(per), added_peptides=npep))
                print(ab[-1], flush=True)
AB = pd.DataFrame(ab); AB.to_csv(TAB / 'TableS_abundance_fold_lower_three_searches.csv', index=False)

# ------------------------------------------------------------------ Quantity.Quality
qq_rows, base_rows = [], []
for route, name in ROUTES:
    for t in TIS:
        if route == 'LIBRARY' and t == 'Coeur': continue
        for fdr in (20, 50):
            for cell in (GRID / 'within' / route / t).glob(f'*_fdr{fdr}'):
                s = pd.read_parquet(cell / 'test.parquet')
                for m, x in s.groupby('sample'):
                    d = rows(route, m, fdr); q = d.groupby('Modified.Sequence')['Quantity.Quality'].max()
                    x = x.assign(qq=x['Modified.Sequence'].map(q)).dropna(subset=['qq']).sort_values('score', ascending=False)
                    for frac, tag in TOPS:
                        k = x.head(int(np.ceil(frac * len(x))))
                        qq_rows.append(k[['label', 'qq']].assign(search=name, tissue=t, fdr=fdr, top=tag))
                    if fdr == 20:
                        b = rows(route, m, 1); base_rows.append(dict(search=name, tissue=t, sample=m,
                                                                  qq=b.groupby('Modified.Sequence')['Quantity.Quality'].max().mean()))
QQ = pd.concat(qq_rows, ignore_index=True); BASE = pd.DataFrame(base_rows)
st = []
for (name, fdr, tag, t), g in QQ.groupby(['search', 'fdr', 'top', 'tissue']):
    a, b = g[g.label == 1].qq, g[g.label == 0].qq
    st.append(dict(search=name, candidate_pool_fdr=fdr, panel=tag, tissue=LAB[t], confirmed_n=len(a), unconfirmed_n=len(b),
                   confirmed_mean=a.mean(), confirmed_sd=a.std(), unconfirmed_mean=b.mean(), unconfirmed_sd=b.std(),
                   baseline_mean=BASE[(BASE.search == name) & (BASE.tissue == t)].qq.mean(),
                   mann_whitney_p=mannwhitneyu(a, b).pvalue if len(a) and len(b) else np.nan))
ST = pd.DataFrame(st); ST.to_csv(TAB / 'TableS_quantity_quality_three_searches.csv', index=False, float_format='%.6g')
print(ST[ST.panel == 'All candidates'].groupby(['search', 'candidate_pool_fdr'])[['baseline_mean', 'confirmed_mean', 'unconfirmed_mean']].mean().round(3))

# ------------------------------------------------------------------ figures
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
# Figure S5: fold-lower abundance, one panel per search
fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
sty = {('Within-tissue', 20): dict(color='#2C5F94', marker='o'), ('Cross-tissue', 20): dict(color='#6FA8DC', marker='o'),
       ('Within-tissue', 50): dict(color='#5E3A86', marker='s'), ('Cross-tissue', 50): dict(color='#B589D6', marker='s')}
for ax, (route, name) in zip(axes, ROUTES):
    for (v, f), s in sty.items():
        y = AB[(AB.search == name) & (AB.validation == v) & (AB.candidate_pool_fdr == f)].set_index('target_rdr_pct').fold_lower.reindex([1, 2, 5, 10])
        ax.plot([1, 2, 5, 10], y.values, '-', lw=2.2, ms=7, mec='white', mew=1.0, label=f'{f}% FDR candidates, {v.lower()} models', **s)
    ax.set_xticks([1, 2, 5, 10]); ax.set_xlabel('Target RDR (%)', fontsize=11); ax.set_title(name, fontsize=12, fontweight='bold')
    ax.grid(axis='y', color='#E6E9EF'); ax.set_axisbelow(True); ax.spines[['top', 'right']].set_visible(False)
axes[0].set_ylabel('Fold lower abundance\n(added vs 1% FDR baseline)', fontsize=11)
h, l = axes[0].get_legend_handles_labels(); fig.legend(h, l, loc='lower center', ncol=4, frameon=False, fontsize=9.5)
plt.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(FIG / 'FigureS5_abundance_three_searches.png', dpi=300, facecolor='white'); plt.close(fig)
# Figure S6: Quantity.Quality, rows = searches, columns = top 10/20/50/all, 20% FDR candidates
sig = lambda p: '' if pd.isna(p) else '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else 'ns'
fig, axes = plt.subplots(3, 4, figsize=(18, 12)); xx = np.arange(6); w = 0.35
for r, (route, name) in enumerate(ROUTES):
    for c, (frac, tag) in enumerate(TOPS):
        ax = axes[r, c]; g = ST[(ST.search == name) & (ST.candidate_pool_fdr == 20) & (ST.panel == tag)].set_index('tissue').reindex([LAB[t] for t in TIS])
        ax.bar(xx - w / 2, g.confirmed_mean, w, yerr=g.confirmed_sd, capsize=2.5, color='#9370DB', edgecolor='black', lw=0.6, label='Confirmed')
        ax.bar(xx + w / 2, g.unconfirmed_mean, w, yerr=g.unconfirmed_sd, capsize=2.5, color='#87CEEB', edgecolor='black', lw=0.6, label='Unconfirmed')
        for i, (_, rw) in enumerate(g.iterrows()):
            mk = sig(rw.mann_whitney_p)
            if mk: ax.text(i, np.nanmax([rw.confirmed_mean + rw.confirmed_sd, rw.unconfirmed_mean + rw.unconfirmed_sd]) + 0.03, mk,
                           ha='center', va='bottom', fontsize=8 if mk == 'ns' else 10, fontweight='bold')
        ax.set_ylim(0, 1.05); ax.set_xticks(xx); ax.set_xticklabels(g.index, fontsize=8.5)
        ax.set_title(f'{name}, {tag.lower()}', fontsize=10.5, fontweight='bold', loc='left')
        ax.grid(axis='y', ls='--', alpha=0.6); ax.set_axisbelow(True); ax.spines[['top', 'right']].set_visible(False)
        if c == 0: ax.set_ylabel('Quantity.Quality', fontsize=10)
for i, ax in enumerate(axes.flat): ax.text(-0.1, 1.06, 'ABCDEFGHIJKL'[i], transform=ax.transAxes, fontsize=12, fontweight='bold')
h, l = axes[0, 0].get_legend_handles_labels(); fig.legend(h, l, loc='lower center', ncol=2, frameon=False, fontsize=11)
plt.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(FIG / 'FigureS6_quantity_quality_three_searches.png', dpi=300, facecolor='white')
print('done')
