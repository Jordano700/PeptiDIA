"""Draft figures for the restructured Results (not yet in the manuscript).
Figure2_three_searches: DIA-NN's own confirmed identifications per run for the three searches
  (1% list; confirmed extra in the 20% FDR result; further confirmed extra in the 50% FDR result),
  mean over the six tissues. R1 Figure 2 colours.
Figure_within_cross_lines: library-free, per tissue, confirmed peptides added per run vs target RDR,
  within (purple) and cross (blue), FDR20 solid / FDR50 dashed, with the two ceilings."""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
ROOT = Path(__file__).resolve().parents[3]; A = ROOT / 'results/revision/r2_assets'; OUT = A / 'figures/drafts'
BASE, ADD20, ADD50 = '#5B8FD4', '#B589D6', '#7E4FA3'; WITHIN, CROSS = '#7E5BC8', '#6BB8DE'

# ---- Figure 2: three searches
d = pd.read_csv(ROOT / 'results/revision/strict_final_v3/ALL_RESULTS.csv')
d = d[(d['mode'] == 'cross') & (d.target == 1.0)]   # DIA-NN only (no model): all six tissues; baseline/ceiling identical in both modes
rows = []
for route, name in (('FASTA', 'Library-free'), ('MBR', 'MBR'), ('LIBRARY', 'Empirical library')):
    x = d[d.route == route]
    x = x.assign(p=100 * x.ceiling / x.route_baseline)
    t = x.groupby(['tissue', 'fdr']).agg(b=('route_baseline', 'mean'), c=('ceiling', 'mean'), p=('p', 'mean')).reset_index()
    b = t[t.fdr == 20].b.mean(); c20 = t[t.fdr == 20].c.mean(); c50 = t[t.fdr == 50].c.mean()
    rows.append((name, b, c20, c50 - c20, 100 * c20 / b, 100 * c50 / b))   # % = ratio of the printed averages
fig, ax = plt.subplots(figsize=(11, 4.6))       # as in the R1-style draft, but less wide so it is larger on the page
for i, (name, b, a20, a50, p20, p50) in enumerate(rows[::-1]):
    kw = dict(height=0.62, edgecolor='white', linewidth=1.0)
    ax.barh(i, b, color=BASE, **kw); ax.barh(i, a20, left=b, color=ADD20, **kw); ax.barh(i, a50, left=b + a20, color=ADD50, **kw)
    ax.text(b / 2, i, f'{b:,.0f}', ha='center', va='center', color='white', fontsize=11, fontweight='bold')
    ax.text(b + a20 / 2, i, f'+{a20:,.0f}', ha='center', va='center', color='white', fontsize=10.5, fontweight='bold')
    xr = b + a20 + a50 + 70
    if a50 > 600:      # wide enough: label inside, as for the other segments
        ax.text(b + a20 + a50 / 2, i, f'+{a50:,.0f}', ha='center', va='center', color='white', fontsize=10.5, fontweight='bold')
    else:              # too thin for a 10.5 pt label: same label just after the bar, in the segment colour
        t = ax.text(xr, i, f'+{a50:,.0f}', ha='left', va='center', color=ADD50, fontsize=10.5, fontweight='bold')
        fig.canvas.draw(); e = t.get_window_extent(); xr = ax.transData.inverted().transform((e.x1, 0))[0] + 160
    ax.text(xr, i, f'+{p20:.0f}% / +{p50:.0f}%', va='center', fontsize=11)
ax.set_yticks(range(3)); ax.set_yticklabels([r[0] for r in rows[::-1]], fontsize=12); ax.set_ylim(-0.5, 2.7)
ax.tick_params(axis='x', labelsize=10.5)
ax.set_xlabel('Average number of unique peptides per run', fontsize=11.5)
ax.spines[['top', 'right']].set_visible(False); ax.set_xlim(0, max(r[1] + r[2] + r[3] for r in rows) * 1.15)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=BASE, label='Baseline (Fast 1% FDR)'), Patch(color=ADD20, label='Confirmed additional at 20% FDR'),
                   Patch(color=ADD50, label='Confirmed additional at 50% FDR')], loc='upper center', bbox_to_anchor=(0.5, 1.15), ncol=3, fontsize=11, frameon=False)
fig.tight_layout(); fig.savefig(OUT / 'Figure2_three_searches.png', dpi=300, facecolor='white'); plt.close(fig)

# ---- within vs cross, lines
x = pd.read_csv(A / 'fig_inputs/detailed_FASTA.csv'); ceil = pd.read_csv(A / 'tables/Figure2_data_recoverable.csv').set_index('tissue')
FR = {'Artere': 'Artery', 'Coeur': 'Heart', 'Colon': 'Colon', 'Foie': 'Liver', 'Gras': 'Adipose', 'Ileon': 'Ileum'}
x['T'] = x.tissue.map(FR)
m = x.groupby(['T', 'fdr_input', 'validation_type', 'target_fdr']).ml_peptides.mean().reset_index()
fig, axes = plt.subplots(2, 3, figsize=(13, 7.6), sharex=True); tg = [1, 2, 5, 10]
for ax, T in zip(axes.ravel(), ['Artery', 'Heart', 'Colon', 'Liver', 'Adipose', 'Ileum']):
    for fdr, ls in ((20, '-'), (50, '--')):
        for v, col in (('Within-Tissue', WITHIN), ('Cross-Tissue', CROSS)):
            y = m[(m['T'] == T) & (m.fdr_input == fdr) & (m.validation_type == v)].sort_values('target_fdr')
            ax.plot(range(4), y.ml_peptides.values, ls, color=col, marker='o', ms=4, lw=1.8)
        ax.axhline(ceil.loc[T, f'recoverable_fdr{fdr}'], color='#d62728', ls=ls, lw=1.1, alpha=.8)
    ax.set_title(T, fontsize=12, fontweight='bold'); ax.set_xticks(range(4)); ax.set_xticklabels([f'{t}%' for t in tg])
    ax.spines[['top', 'right']].set_visible(False); ax.grid(axis='y', ls=':', alpha=.5); ax.set_ylim(0, None)
for ax in axes[:, 0]: ax.set_ylabel('Confirmed peptides added per run', fontsize=10)
for ax in axes[1]: ax.set_xlabel('Target RDR', fontsize=10)
fig.legend(handles=[Line2D([], [], color=WITHIN, lw=2, label='Within-tissue'), Line2D([], [], color=CROSS, lw=2, label='Cross-tissue'),
                    Line2D([], [], color='gray', lw=2, ls='-', label='20% FDR candidates'), Line2D([], [], color='gray', lw=2, ls='--', label='50% FDR candidates'),
                    Line2D([], [], color='#d62728', lw=1.2, label='Maximum recovery (20% / 50% pool)')],
           loc='lower center', ncol=5, fontsize=10, frameon=False)
fig.tight_layout(rect=[0, 0.05, 1, 1]); fig.savefig(OUT / 'Figure_within_cross_lines.png', dpi=300, facecolor='white'); plt.close(fig)
print('written', OUT)
