"""Draft Figure 4 (bars grid): rows = 20% / 50% FDR candidates, columns = searches. Each panel shows the
8 features with the highest mean importance over within- and cross-tissue models; paired bars show within
(purple) and cross (blue). Value = share of the model's total gain (%), mean +/- SD over fold models."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parent))
from r2_plot_figure5 import NICE
A = Path(__file__).resolve().parents[3] / 'results/revision/r2_assets'
d = pd.read_csv(A / 'tables/TableS_feature_importance_by_search.csv')
tot = d.groupby(['search', 'validation', 'candidate_pool_fdr']).mean_gain.transform('sum')
d['share'], d['sd'] = 100 * d.mean_gain / tot, 100 * d.sd_gain / tot
SEARCHES = ('Library-free', 'MBR', 'Empirical library'); COL = {'Within-tissue': '#8060CB', 'Cross-tissue': '#77BEDE'}
fig, axes = plt.subplots(2, 3, figsize=(11.5, 7.2))
xmax = 0
for r, pool in enumerate((20, 50)):
    for c, s in enumerate(SEARCHES):
        ax = axes[r, c]; x = d[(d.search == s) & (d.candidate_pool_fdr == pool)]
        top = x.groupby('feature').share.mean().nlargest(8).index[::-1]
        y = np.arange(len(top)); h = 0.38
        for k, v in enumerate(('Within-tissue', 'Cross-tissue')):
            z = x[x.validation == v].set_index('feature').reindex(top)
            ax.barh(y + (h / 2 if k == 0 else -h / 2), z.share, xerr=z.sd, height=h, color=COL[v], edgecolor='black', lw=0.6,
                    error_kw=dict(ecolor='black', elinewidth=0.8, capsize=2), label=v.replace('-tissue', '-tissue models'))
            xmax = max(xmax, (z.share + z.sd).max())
        ax.set_yticks(y); ax.set_yticklabels([NICE.get(f, f) for f in top], fontsize=10.5)
        if r == 0: ax.set_title(s, fontsize=13, fontweight='bold')
        ax.set_facecolor('#F7F7F7'); ax.grid(axis='x', color='white', lw=1.1); ax.set_axisbelow(True)
        ax.spines[['top', 'right']].set_visible(False)
for ax in axes.flat: ax.set_xlim(0, xmax * 1.05)
for r, t in enumerate(('A   20% FDR candidates', 'B   50% FDR candidates')):
    fig.text(0.005, 0.965 - r * 0.48, t, fontsize=13, fontweight='bold', va='top')
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc='upper center', ncol=2, frameon=False, fontsize=11, bbox_to_anchor=(0.5, 1.03))
plt.tight_layout(rect=(0, 0.035, 0.99, 0.95), h_pad=2.5)
fig.text(0.5, 0.008, 'Share of total importance (%)', ha='center', va='bottom', fontsize=11)
fig.savefig(A / 'figures/drafts/Figure4_importance_bars_grid.png', dpi=300, bbox_inches='tight', facecolor='white'); print('ok', xmax)
