"""Supplementary Figure S3: (A) long-gradient identifications per tissue (existing panel, the reference shared by all
searches); (B-D) maximum recovery potential per tissue for each search, as Figure 2 per tissue: each search's own 1% FDR
list (baseline) and the peptides in its 20% and 50% FDR results confirmed by the paired long-gradient run. Six tissues."""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from PIL import Image
ROOT = Path(__file__).resolve().parents[3]; F = ROOT / 'results/revision/r2_assets/figures'
raw = pd.read_csv(ROOT / 'results/revision/strict_final_v3/ALL_RESULTS.csv')
raw = raw[(raw['mode'] == 'cross') & (raw.target == 1)]
TIS = ['Ileon', 'Colon', 'Coeur', 'Foie', 'Artere', 'Gras']   # same top-to-bottom order as panel A
LAB = {'Artere': 'Artery', 'Coeur': 'Heart', 'Colon': 'Colon', 'Foie': 'Liver', 'Gras': 'Adipose', 'Ileon': 'Ileum'}
BASE, ADD20, ADD50 = '#5B8FD4', '#B589D6', '#7E4FA3'
fig, axes = plt.subplots(1, 3, figsize=(16, 4.4), sharey=True)
tab = []
for ax, (route, name), lab in zip(axes, (('FASTA', 'Library-free'), ('MBR', 'MBR'), ('LIBRARY', 'Empirical library')), 'BCD'):
    x = raw[raw.route == route].assign(p=lambda d: 100 * d.ceiling / d.route_baseline)
    t = x.groupby(['tissue', 'fdr']).agg(b=('route_baseline', 'mean'), c=('ceiling', 'mean'), p=('p', 'mean')).reset_index()
    xmax = 0
    for i, ts in enumerate(TIS[::-1]):
        r20 = t[(t.tissue == ts) & (t.fdr == 20)].iloc[0]; r50 = t[(t.tissue == ts) & (t.fdr == 50)].iloc[0]
        b, a20, a50 = r20.b, r20.c, r50.c - r20.c
        ax.barh(i, b, color=BASE, height=0.62, edgecolor='white'); ax.barh(i, a20, left=b, color=ADD20, height=0.62, edgecolor='white')
        ax.barh(i, a50, left=b + a20, color=ADD50, height=0.62, edgecolor='white')
        ax.text(b + a20 + a50 + 60, i, f'+{r20.p:.0f}% / +{r50.p:.0f}%', va='center', fontsize=8.5)
        xmax = max(xmax, b + a20 + a50)
        tab.append(dict(search=name, tissue=LAB[ts], baseline_per_run=round(b), confirmed_20=round(a20), confirmed_50=round(r50.c),
                        gain_20_pct=round(r20.p, 1), gain_50_pct=round(r50.p, 1)))
    ax.set_xlim(0, xmax * 1.28); ax.set_yticks(range(6)); ax.set_yticklabels([LAB[s] for s in TIS[::-1]], fontsize=10)
    ax.set_title(name, fontsize=11.5, fontweight='bold'); ax.set_xlabel('Unique peptides per run', fontsize=10)
    ax.spines[['top', 'right']].set_visible(False); ax.text(-0.12 if lab == 'B' else -0.05, 1.04, lab, transform=ax.transAxes, fontsize=13, fontweight='bold')
fig.legend(handles=[Patch(color=BASE, label='Baseline (Fast 1% FDR)'), Patch(color=ADD20, label='Validated additional at 20% FDR'),
                    Patch(color=ADD50, label='Validated additional at 50% FDR')], loc='upper center', ncol=3, frameon=False, fontsize=10)
plt.tight_layout(rect=(0, 0, 1, 0.92)); fig.savefig(F / 'drafts/_S3_bcd.png', dpi=300, facecolor='white'); plt.close(fig)
pd.DataFrame(tab).to_csv(ROOT / 'results/revision/r2_assets/tables/TableS_potential_per_tissue_three_searches.csv', index=False)
top = Image.open(F / 'FigureS1_600dpi.png').convert('RGB'); bot = Image.open(F / 'drafts/_S3_bcd.png').convert('RGB')
W = bot.width; top = top.resize((int(W * 0.62), int(top.height * W * 0.62 / top.width)))
out = Image.new('RGB', (W, top.height + bot.height + 60), 'white')
out.paste(top, ((W - top.width) // 2, 40)); out.paste(bot, (0, top.height + 60))
from PIL import ImageDraw, ImageFont
ImageDraw.Draw(out).text((40, 10), 'A', fill='black', font=ImageFont.truetype(matplotlib.get_data_path() + '/fonts/ttf/DejaVuSans-Bold.ttf', 60))
out.save(F / 'drafts/FigureS3_reference_and_potential.png', dpi=(300, 300)); print('ok')
