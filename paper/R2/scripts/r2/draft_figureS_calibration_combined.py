"""Combined SI figure: measured vs target RDR for the three searches x two candidate pools (replaces six figures).
Each point = one tissue (mean over its runs); purple = within-tissue, blue = cross-tissue; black dash = target.
Within-tissue empirical library: five tissues (heart not included)."""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
A = Path(__file__).resolve().parents[3] / 'results/revision/r2_assets'
WC, CC = '#8060CB', '#77BEDE'; T = [1, 2, 5, 10]
fig, axes = plt.subplots(3, 2, figsize=(7.0, 8.4), sharey=True)
rng = np.random.default_rng(1)
for r, (route, name) in enumerate((('FASTA', 'Library-free'), ('MBR', 'MBR'), ('LIBRARY', 'Empirical library'))):
    d = pd.read_csv(A / f'fig_inputs/detailed_{route}.csv')
    for c, fdr in enumerate((20, 50)):
        ax = axes[r, c]; x = d[d.fdr_input == fdr]
        t = x.groupby(['validation_type', 'tissue', 'target_fdr']).actual_fdr.mean().reset_index()
        for k, tg in enumerate(T):
            ax.plot([k - 0.32, k + 0.32], [tg, tg], color='black', lw=1.4, zorder=2)
            for v, col, off, mk in (('Within-Tissue', WC, -0.13, 'o'), ('Cross-Tissue', CC, 0.13, 's')):
                y = t[(t.validation_type == v) & (t.target_fdr == tg)].actual_fdr.clip(lower=0.25)
                ax.scatter(k + off + rng.uniform(-0.05, 0.05, len(y)), y, s=16, color=col, edgecolor='black', lw=0.4, marker=mk, zorder=3)
        ax.set_yscale('log'); ax.set_yticks([0.5, 1, 2, 5, 10, 20]); ax.set_yticklabels(['0.5', '1', '2', '5', '10', '20'])
        ax.set_ylim(0.22, 30); ax.set_xticks(range(4)); ax.set_xticklabels([f'{tg}%' for tg in T])
        ax.tick_params(labelsize=7); ax.grid(axis='y', ls='--', alpha=0.4, lw=0.5); ax.spines[['top', 'right']].set_visible(False)
        ax.set_title(f'{name}, {fdr}% FDR candidates', fontsize=8.5, fontweight='bold', loc='left')
        if c == 0: ax.set_ylabel('Measured RDR (%)', fontsize=8)
        if r == 2: ax.set_xlabel('Target RDR', fontsize=8)
for i, ax in enumerate(axes.flat):
    ax.text(-0.12, 1.06, 'ABCDEF'[i], transform=ax.transAxes, fontsize=10, fontweight='bold')
fig.legend(handles=[Line2D([], [], marker='o', ls='', color=WC, mec='black', label='Within-tissue (one point per tissue)'),
                    Line2D([], [], marker='s', ls='', color=CC, mec='black', label='Cross-tissue (one point per tissue)'),
                    Line2D([], [], color='black', lw=1.4, label='Target RDR')], loc='lower center', ncol=3, fontsize=7.5, frameon=False)
plt.tight_layout(rect=(0, 0.04, 1, 1), h_pad=1.5)
fig.savefig(A / 'figures/drafts/FigureS_RDR_calibration_combined.png', dpi=600, facecolor='white'); print('ok')
