"""Draft Figure 3 split by candidate pool (one figure per pool, as the R1 Figures 3/4).
Panels A-D = target RDR 1/2/5/10%, shared y-axis (0-4000). Per search: within-tissue (purple) and
cross-tissue (blue). Label: confirmed added peptides per run and increase over the search's own 1% list.
Error bars: SD of tissue means. Within-tissue empirical library: five tissues (heart excluded)."""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from scipy.stats import ttest_rel
ROOT = Path(__file__).resolve().parents[3]; OUT = ROOT / 'results/revision/r2_assets/figures/drafts'
d = pd.read_csv(ROOT / 'results/revision/strict_final_v3/ALL_RESULTS.csv')
d = d[~((d.route == 'LIBRARY') & (d['mode'] == 'within') & (d.tissue == 'Coeur'))].assign(g=lambda x: 100 * x.rescored_true / x.route_baseline)
t = d.groupby(['route', 'mode', 'fdr', 'target', 'tissue']).agg(a=('rescored_true', 'mean'), b=('route_baseline', 'mean')).reset_index()
s = t.groupby(['route', 'mode', 'fdr', 'target']).agg(mean=('a', 'mean'), std=('a', 'std'), base=('b', 'mean')).reset_index()
s['gain'] = 100 * s['mean'] / s['base']   # ratio of the printed averages
SEARCH = [('FASTA', 'Library-free'), ('MBR', 'MBR'), ('LIBRARY', 'Empirical library')]
# recovery ceiling: confirmed candidates in the pool beyond the search's 1% list (as Figure 2), mean over tissues
cw = d[(d['mode'] == 'cross') & (d.target == 1.0)]   # six tissues (DIA-NN property).groupby(['route', 'fdr', 'tissue']).ceiling.mean().reset_index()
CEIL = cw.groupby(['route', 'fdr', 'tissue']).ceiling.mean().groupby(['route', 'fdr']).mean().to_dict()   # per tissue, then over tissues (as Figure 2)
# paired t-test within vs cross over donors (runs of a donor averaged; donors from all tissues pooled)
u = d.groupby(['route', 'fdr', 'target', 'mode', 'unit']).rescored_true.mean().reset_index()
PV = {}
for (r, fdr, tg), x in u.groupby(['route', 'fdr', 'target']):
    p = x.pivot_table(index='unit', columns='mode', values='rescored_true').dropna()
    PV[r, fdr, tg] = (ttest_rel(p['within'], p['cross']).pvalue, len(p))
sig = lambda p: '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else 'ns'
CEIL_C = '#D62728'; GHOST = '#ECECEC'
WITHIN_C, CROSS_C = '#8060CB', '#77BEDE'; w = 0.36; x = np.arange(3)

YMAX = 5000
w2 = 0.44
LABELS = []; LCEIL = []; ROWAX = []
plt.rcParams.update({'font.family': 'sans-serif', 'font.size': 11, 'axes.linewidth': 1.2})
fig, axes = plt.subplots(2, 4, figsize=(24, 11), sharey=True)
for row, fdr in enumerate((20, 50)):
    for col_i, tg in enumerate((1.0, 2.0, 5.0, 10.0)):
        ax = axes[row, col_i]
        for k, (r, name) in enumerate(SEARCH):
            ax.bar(x[k], CEIL[r, fdr], 2 * w2 + 0.04, color=GHOST, edgecolor='#B8B8B8', linewidth=0.8, zorder=1)
            ys = {}
# ---------------- portrait layout for the page: rows = target RDR, columns = candidate pool
YMAX = 5000
plt.rcParams.update({'font.family': 'sans-serif', 'font.size': 8, 'axes.linewidth': 0.8})
fig, axes = plt.subplots(4, 2, figsize=(7.0, 9.0), sharey=True)
LABELS, LCEIL = [], []
for col_i, fdr in enumerate((20, 50)):
    for row, tg in enumerate((1.0, 2.0, 5.0, 10.0)):
        ax = axes[row, col_i]
        for k, (r, name) in enumerate(SEARCH):
            ax.bar(x[k], CEIL[r, fdr], 2 * w2 + 0.04, color=GHOST, edgecolor='#B8B8B8', linewidth=0.6, zorder=1)
            for mode, col, off in (('within', WITHIN_C, -0.5), ('cross', CROSS_C, 0.5)):
                y = s[(s.route == r) & (s['mode'] == mode) & (s.fdr == fdr) & (s.target == tg)].iloc[0]
                xi = x[k] + off * w2
                ax.bar(xi, y['mean'], w2, color=col, edgecolor='black', linewidth=0.5, zorder=3)   # no error bars: SD over tissues mostly reflects tissue size (per tissue SD: Figure S2)
                t = ax.text(xi, y['mean'] + YMAX * 0.015, f"{y['mean']:,.0f}\n+{y['gain']:.1f}%", ha='center',
                            va='bottom', fontsize=6.2, linespacing=1.0, zorder=8)
                LABELS.append(t); LCEIL.append((t, ax, CEIL[r, fdr]))
        ax.set_ylim(0, YMAX * 1.06); ax.set_xticks(x)
        ax.set_xticklabels(['Library-free', 'MBR', 'Empirical library'], fontsize=7.5)
        ax.tick_params(axis='x', length=0); ax.tick_params(axis='y', labelsize=7)
        ax.yaxis.grid(True, linestyle='--', alpha=0.5, linewidth=0.5); ax.set_axisbelow(True); ax.spines[['top', 'right']].set_visible(False)
        ax.text(0.02, 0.97, f'{int(tg)}% RDR', transform=ax.transAxes, fontsize=8, fontweight='bold', va='top')
        if col_i == 0: ax.set_ylabel('Additional peptides', fontsize=8)
for col_i, fdr in enumerate((20, 50)):
    axes[0, col_i].set_title(f'{"AB"[col_i]}   {fdr}% FDR candidates', fontsize=9.5, fontweight='bold', loc='left', pad=8)
fig.legend(handles=[Patch(facecolor=WITHIN_C, edgecolor='black', label='Within-tissue'), Patch(facecolor=CROSS_C, edgecolor='black', label='Cross-tissue'),
                    Patch(facecolor=GHOST, edgecolor='#B8B8B8', label='Maximum recovery potential')],
           loc='lower center', ncol=3, fontsize=8, frameon=False, bbox_to_anchor=(0.5, 0.0))
plt.tight_layout(rect=(0, 0.035, 1, 1), h_pad=0.6, w_pad=1.2)
fig.canvas.draw(); rend = fig.canvas.get_renderer()
for t, ax, ceil in LCEIL:      # move labels that cross the top of their grey box to just above it
    inv = ax.transData.inverted(); e = t.get_window_extent(rend)
    y0, y1 = inv.transform((0, e.y0))[1], inv.transform((0, e.y1))[1]
    if y0 - YMAX * 0.01 <= ceil <= y1 + YMAX * 0.01: t.set_y(ceil + YMAX * 0.015)
fig.canvas.draw()
for i in range(0, len(LABELS), 2):      # within/cross pair: if they touch, lift the cross label above the within label
    a, b = LABELS[i], LABELS[i + 1]
    ea, eb = a.get_window_extent(rend), b.get_window_extent(rend)
    if ea.overlaps(eb):
        inv = b.axes.transData.inverted()
        top_a = inv.transform((0, ea.y1))[1]; b.set_y(top_a + YMAX * 0.005)
fig.canvas.draw()
boxes = [(t, t.get_window_extent(rend)) for t in LABELS]
clash = [(a.get_text(), b.get_text()) for i, (a, ba) in enumerate(boxes) for b, bb in boxes[i + 1:] if ba.overlaps(bb)]
cross = [t.get_text() for t, ax, ceil in LCEIL if (lambda e, inv: inv.transform((0, e.y0))[1] - 5 <= ceil <= inv.transform((0, e.y1))[1] + 5)(t.get_window_extent(rend), ax.transData.inverted())]
print('overlaps:', clash, '| crossing grey edge:', cross)
fig.savefig(OUT / 'Figure3_searches_portrait.png', dpi=600, facecolor='white'); print('ok')
