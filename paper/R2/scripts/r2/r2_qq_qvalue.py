"""Quantity.Quality of confirmed vs unconfirmed candidates, model-independent (as in R1 SI Figures S5-S6, now for the
three searches): in each fast-gradient run, the candidates (20% or 50% FDR results minus the run's 1% list) are ranked
by DIA-NN q-value (best precursor per peptide); panels take the top 10%, 20%, 50% and all candidates; labels from the
paired long-gradient reference; highest precursor Quantity.Quality per peptide; Mann-Whitney U per tissue.
Labels are read from the cross-tissue test sets (every candidate of every run, heart included); no model score is used.
Writes TableS_quantity_quality_three_searches.csv (replaces the PeptiDIA-ranked version) and FigureS6."""
import sys, os, glob
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import mannwhitneyu
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(ROOT / 'src')); os.chdir(ROOT)
GRID = ROOT / 'results/revision/strict_final_v3'; TAB = ROOT / 'results/revision/r2_assets/tables'
FIG = ROOT / 'results/revision/r2_assets/figures/drafts'
TIS = ['Artere', 'Coeur', 'Colon', 'Foie', 'Gras', 'Ileon']
LAB = {'Artere': 'Artery', 'Coeur': 'Heart', 'Colon': 'Colon', 'Foie': 'Liver', 'Gras': 'Adipose', 'Ileon': 'Ileum'}
ROUTES = [('FASTA', 'Library-free'), ('MBR', 'MBR'), ('LIBRARY', 'Empirical library')]
TOPS = [(0.10, 'Top 10%'), (0.20, 'Top 20%'), (0.50, 'Top 50%'), (1.00, 'All candidates')]
from reproducible_model_api import ReproducibleModelAPI
from paper_tables import FEATURES
from strict_final_runner import Data
api = ReproducibleModelAPI(threads=4); api.feature_selection = FEATURES.copy(); D = Data(api)
RUN_OF = {m: (t, r) for t in TIS for r, m in D.methods[t].items()}
def rows(route, m, fdr):
    t, r = RUN_OF[m]; d, _ = D.rows(route, t, r, fdr); return d
qq_rows, base_rows = [], []
for route, name in ROUTES:
    for t in TIS:
        for fdr in (20, 50):
            for cell in (GRID / 'cross' / route / t).glob(f'*_fdr{fdr}'):
                s = pd.read_parquet(cell / 'test.parquet')
                for m, x in s.groupby('sample'):
                    lab = x.groupby('Modified.Sequence').label.max()
                    d = rows(route, m, fdr)
                    g = d.groupby('Modified.Sequence').agg(q=('Q.Value', 'min'), qq=('Quantity.Quality', 'max'))
                    g = g.reindex(lab.index).assign(label=lab).dropna(subset=['q', 'qq']).sort_values('q')
                    for frac, tag in TOPS:
                        k = g.head(int(np.ceil(frac * len(g))))
                        qq_rows.append(k[['label', 'qq']].assign(search=name, tissue=t, fdr=fdr, top=tag))
                    if fdr == 20:
                        b = rows(route, m, 1)
                        base_rows.append(dict(search=name, tissue=t, sample=m, qq=b.groupby('Modified.Sequence')['Quantity.Quality'].max().mean()))
                print(name, t, fdr, cell.name, flush=True)
QQ = pd.concat(qq_rows, ignore_index=True); BASE = pd.DataFrame(base_rows)
st = []
for (name, fdr, tag, t), g in QQ.groupby(['search', 'fdr', 'top', 'tissue']):
    a, b = g[g.label == 1].qq, g[g.label == 0].qq
    st.append(dict(search=name, candidate_pool_fdr=fdr, panel=tag, tissue=LAB[t], confirmed_n=len(a), unconfirmed_n=len(b),
                   confirmed_mean=a.mean(), confirmed_sd=a.std(), unconfirmed_mean=b.mean(), unconfirmed_sd=b.std(),
                   baseline_mean=BASE[(BASE.search == name) & (BASE.tissue == t)].qq.mean(),
                   mann_whitney_p=mannwhitneyu(a, b).pvalue if len(a) and len(b) else np.nan))
ST = pd.DataFrame(st)
old = TAB / 'TableS_quantity_quality_three_searches.csv'
if old.exists(): old.rename(TAB / 'TableS_quantity_quality_three_searches_PeptiDIA_ranked.csv')
ST.to_csv(old, index=False, float_format='%.6g')
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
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
        ax.set_ylim(0, 1.1); ax.set_xticks(xx); ax.set_xticklabels(g.index, fontsize=8.5)
        ax.set_title(f'{name}, {tag.lower()}', fontsize=10.5, fontweight='bold', loc='left')
        ax.grid(axis='y', ls='--', alpha=0.6); ax.set_axisbelow(True); ax.spines[['top', 'right']].set_visible(False)
        if c == 0: ax.set_ylabel('Quantity.Quality', fontsize=10)
for i, ax in enumerate(axes.flat): ax.text(-0.1, 1.06, 'ABCDEFGHIJKL'[i], transform=ax.transAxes, fontsize=12, fontweight='bold')
h, l = axes[0, 0].get_legend_handles_labels(); fig.legend(h, l, loc='lower center', ncol=2, frameon=False, fontsize=11)
plt.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(FIG / 'FigureS6_quantity_quality_qvalue.png', dpi=300, facecolor='white')
x = ST.pivot_table(index=['search', 'candidate_pool_fdr', 'tissue'], columns='panel', values='mann_whitney_p')
print(x.map(lambda v: f'{v:.1g}').to_string())
print(ST[ST.panel == 'All candidates'].groupby(['search', 'candidate_pool_fdr'])[['baseline_mean', 'confirmed_mean', 'unconfirmed_mean']].mean().round(3))
