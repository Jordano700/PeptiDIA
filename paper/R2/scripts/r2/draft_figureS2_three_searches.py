"""Supplementary Figure S2, three searches: per-tissue peptides added by within- vs cross-tissue models, same design as
the R1-style per-tissue figure (bars, red ceiling lines, paired t-test over donors). Rows = library-free, MBR, empirical
library; columns = target RDR 1/2/5/10%. Plain bars = 20% FDR candidates, hatched = 50%. One y-axis per row.
Within-tissue empirical library: heart not included (no bar)."""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.stats import ttest_rel
ROOT = Path(__file__).resolve().parents[3]; A = ROOT / 'results/revision/r2_assets'
TISSUES = ['Artere', 'Coeur', 'Colon', 'Foie', 'Gras', 'Ileon']
LAB = {'Artere': 'Artery', 'Coeur': 'Heart', 'Colon': 'Colon', 'Foie': 'Liver', 'Gras': 'Adipose', 'Ileon': 'Ileum'}
RDRS = [1.0, 2.0, 5.0, 10.0]; WC, CC, CEIL_C = '#8060CB', '#77BEDE', '#D62728'
raw = pd.read_csv(ROOT / 'results/revision/strict_final_v3/ALL_RESULTS.csv')
CEIL = raw[(raw['mode'] == 'cross') & (raw.target == 1)].groupby(['route', 'fdr', 'tissue']).ceiling.mean().to_dict()
sig = lambda p: '' if pd.isna(p) else '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else 'ns'

def stats(df, fdr, tissue, tf):
    g = df[(df.fdr_input == fdr) & (df.tissue == tissue) & (df.target_fdr == tf)]
    w = g[g.validation_type == 'Within-Tissue'][['test_method', 'ml_peptides', 'donor']]
    c = g[g.validation_type == 'Cross-Tissue'][['test_method', 'ml_peptides', 'donor']]
    wm, ws = (w.ml_peptides.mean(), w.ml_peptides.std(ddof=1)) if len(w) else (np.nan, np.nan)
    cm, cs = c.ml_peptides.mean(), c.ml_peptides.std(ddof=1)
    m = w.merge(c, on=['test_method', 'donor'], suffixes=('_w', '_c'))
    dd = m.groupby(m.donor if tissue == 'Coeur' else m.test_method)[['ml_peptides_w', 'ml_peptides_c']].mean()   # biological samples (heart triplicates averaged)
    p = ttest_rel(dd.ml_peptides_w, dd.ml_peptides_c)[1] if len(dd) >= 3 else np.nan
    return wm, ws, cm, cs, p

plt.rcParams.update({'font.family': 'sans-serif', 'font.size': 10, 'axes.linewidth': 1.0})
fig, axes = plt.subplots(3, 4, figsize=(18, 13.5))
x = np.arange(6); w = 0.2
pos = {(20, 'W'): -1.5 * w, (20, 'C'): -0.5 * w, (50, 'W'): 0.5 * w, (50, 'C'): 1.5 * w}
ek = {'linewidth': 0.8, 'capthick': 0.8}
for r, (route, name) in enumerate((('FASTA', 'Library-free'), ('MBR', 'MBR'), ('LIBRARY', 'Empirical library'))):
    df = pd.read_csv(A / f'fig_inputs/detailed_{route}.csv')
    S = {(f, t, tf): stats(df, f, t, tf) for f in (20, 50) for t in TISSUES for tf in RDRS}
    ymax = max(max(np.nan_to_num(v[0] + v[1]), v[2] + v[3]) for v in S.values())
    ymax = max(ymax, max(CEIL[(route, f, t)] for f in (20, 50) for t in TISSUES)); ymax = np.ceil(ymax * 1.12 / 100) * 100
    for c, tf in enumerate(RDRS):
        ax = axes[r, c]
        for f, hatch in ((20, None), (50, '///')):
            vals = [S[(f, t, tf)] for t in TISSUES]
            ax.bar(x + pos[(f, 'W')], [v[0] for v in vals], w, yerr=[v[1] for v in vals], capsize=2, color=WC, edgecolor='black', lw=0.6, hatch=hatch, error_kw=ek)
            ax.bar(x + pos[(f, 'C')], [v[2] for v in vals], w, yerr=[v[3] for v in vals], capsize=2, color=CC, edgecolor='black', lw=0.6, hatch=hatch, error_kw=ek)
            for i, t in enumerate(TISSUES):
                xc = x[i] + (pos[(f, 'W')] + pos[(f, 'C')]) / 2
                ax.hlines(CEIL[(route, f, t)], xc - w * 1.1, xc + w * 1.1, colors=CEIL_C, linestyles=(0, (5, 2)) if f == 20 else (0, (1.5, 1.5)), lw=1.6, zorder=6)
                mk = sig(vals[i][4])
                if mk:
                    top = np.nanmax([vals[i][0] + vals[i][1], vals[i][2] + vals[i][3]])
                    ax.text(xc, top + ymax * 0.015, mk, ha='center', va='bottom', fontsize=8 if mk == 'ns' else 9.5, fontweight='bold')
        ax.set_xticks(x); ax.set_xticklabels([LAB[t] for t in TISSUES], fontsize=9)
        ax.set_ylim(0, ymax); ax.yaxis.grid(True, ls='--', alpha=0.6); ax.set_axisbelow(True); ax.spines[['top', 'right']].set_visible(False)
        ax.set_title(f'{name}, {int(tf)}% RDR', fontsize=11, fontweight='bold', loc='left')
        if c == 0: ax.set_ylabel('Additional peptides', fontsize=10.5)
for i, ax in enumerate(axes.flat): ax.text(-0.08, 1.06, 'ABCDEFGHIJKL'[i], transform=ax.transAxes, fontsize=12, fontweight='bold')
h = [Patch(facecolor=WC, edgecolor='black', label='Within-tissue'), Patch(facecolor=CC, edgecolor='black', label='Cross-tissue'),
     Patch(facecolor='white', edgecolor='black', label='20% FDR candidates'), Patch(facecolor='white', edgecolor='black', hatch='///', label='50% FDR candidates'),
     Line2D([0], [0], color=CEIL_C, ls=(0, (5, 2)), lw=2, label='Maximum recovery (20% FDR pool)'),
     Line2D([0], [0], color=CEIL_C, ls=(0, (1.5, 1.5)), lw=2, label='Maximum recovery (50% FDR pool)')]
fig.legend(handles=h, loc='lower center', ncol=6, fontsize=10, frameon=False)
plt.tight_layout(rect=(0, 0.03, 1, 1), h_pad=2.0)
fig.savefig(A / 'figures/drafts/FigureS2_per_tissue_three_searches.png', dpi=300, facecolor='white'); print('ok')
