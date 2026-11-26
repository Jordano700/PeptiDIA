"""Main-text Tables 1-3 (R2) in the R1 LaTeX/booktabs style. Writes .tex, compiles, and saves cropped PNGs
to results/revision/r2_assets/figures/drafts/."""
import subprocess
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image
ROOT = Path(__file__).resolve().parents[3]; T = ROOT / 'results/revision/r2_assets/tables'
OUT = ROOT / 'results/revision/r2_assets/figures/drafts/latex_tables'; OUT.mkdir(parents=True, exist_ok=True)
HEAD = r"""\documentclass[10pt]{article}
\usepackage[a2paper,margin=8pt]{geometry}
\usepackage{booktabs}
\usepackage{amsmath}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{textcomp}
\pagestyle{empty}
\setlength{\parindent}{0pt}
\begin{document}
\setlength{\tabcolsep}{5pt}
\renewcommand{\arraystretch}{1.12}
\small
"""
S = ('Library-free', 'MBR', 'Empirical library')

def build(name, body):
    (OUT / f'{name}.tex').write_text(HEAD + body + '\n\\end{document}\n')
    subprocess.run(['pdflatex', '-interaction=nonstopmode', f'{name}.tex'], cwd=OUT, check=True, capture_output=True)
    subprocess.run(['pdftoppm', '-r', '600', '-png', '-singlefile', f'{name}.pdf', name], cwd=OUT, check=True)
    im = Image.open(OUT / f'{name}.png').convert('RGB'); a = np.asarray(im).min(axis=2) < 250
    ys, xs = np.where(a); p = 30
    im.crop((max(xs.min() - p, 0), max(ys.min() - p, 0), xs.max() + p, ys.max() + p)).save(OUT / f'{name}.png')

def f0(x): return f'{x:,.0f}'

# Table 1: three searches, 20% FDR candidates, within vs cross side by side
d = pd.read_csv(T / 'TableS_routes_all_operating_points.csv'); d = d[d.candidate_pool_fdr == 20]
rows = []
for s in S:
    for i, t in enumerate((1, 2, 5, 10)):
        w = d[(d.search == s) & (d.validation == 'Within-tissue') & (d.target_rdr_pct == t)].iloc[0]
        c = d[(d.search == s) & (d.validation == 'Cross-tissue') & (d.target_rdr_pct == t)].iloc[0]
        lab = rf'\textbf{{{s}}}' if i == 0 else ''
        base = f0(c.baseline_per_run) if i == 0 else ''
        rows.append(f'{lab} & {base} & {t}\\% & {f0(w.added_per_run)} & {w.gain_pct:.1f} & {w.measured_rdr_pct:.1f} & '
                    f'{f0(c.added_per_run)} & {c.gain_pct:.1f} & {c.measured_rdr_pct:.1f} \\\\')
    rows.append(r'\midrule' if s != S[-1] else '')
body = r"""\begin{tabular}{@{}lrcrrrrrr@{}}
\toprule
 & Baseline & Target & \multicolumn{3}{c}{Within-Tissue} & \multicolumn{3}{c}{Cross-Tissue} \\
\cmidrule(lr){4-6}\cmidrule(l){7-9}
Search & (per run) & RDR & Add. Pep. & Gain (\%) & RDR (\%) & Add. Pep. & Gain (\%) & RDR (\%) \\
\midrule
""" + '\n'.join(r for r in rows if r) + '\n\\bottomrule\n\\end{tabular}'
build('Table1', body)

# Table 2: quantification. Peptide rho (added peptides vs long gradient) at each target (as R1 Table 3), plus
# protein groups at the 1% target. Both candidate pools.
pq = pd.read_csv(T / 'Table3_quantification.csv')
inc = pd.read_csv(ROOT / 'results/revision/strict_final_v3/derived/quant_incremental_summary.csv')   # newly added peptides at each target
_R = {'Library-free': 'FASTA', 'MBR': 'MBR', 'Empirical library': 'LIBRARY'}
q = pd.read_csv(T / 'TableS_protein_quant_summary.csv')
rows = []
for fdr in (20, 50):
    rows.append(rf'\multicolumn{{10}}{{@{{}}l}}{{\textit{{{fdr}\% FDR candidates}}}} \\')
    for s in S:
        for i, (k, v) in enumerate((('within', 'Within-Tissue'), ('cross', 'Cross-Tissue'))):
            p = pq[(pq.search == s) & (pq.validation == v.replace('T', 't')) & (pq.candidate_pool_fdr == fdr)].iloc[0]
            x = q[(q.search == s) & (q['mode'] == k) & (q.fdr == fdr)].iloc[0]
            lab = s if i == 0 else ''
            ic = inc[(inc.route == _R[s]) & (inc['mode'] == k) & (inc.fdr == fdr)].iloc[0]
            rows.append(f'{lab} & {v} & {p.rho_baseline_peptides:.2f} & ' + ' & '.join(f'{ic[f"inc_{t}"]:.2f}' for t in (1, 2, 5, 10))
                        + f' & {x.pg_ge2_before:.0f} & {x.pg_ge2_after:.0f} & {x.rho_gained_before:.2f} & {x.rho_gained_after:.2f} \\\\')
    if fdr == 20: rows.append(r'\midrule')
body = r"""\begin{tabular}{@{}llrrrrrrrrr@{}}
\toprule
 & & \multicolumn{5}{c}{Peptide $\rho$ with long gradient} & \multicolumn{4}{c}{Protein groups per run (1\% RDR)} \\
\cmidrule(lr){3-7}\cmidrule(l){8-11}
 & & & \multicolumn{4}{c}{Newly added peptides} & \multicolumn{2}{c}{Quantified from $\geq$2 pep.} & \multicolumn{2}{c}{$\rho$, groups that gained pep.} \\
\cmidrule(lr){4-7}\cmidrule(lr){8-9}\cmidrule(l){10-11}
Search & Model & Baseline & 1\% & 2\% & 5\% & 10\% & Before & After & Before & After \\
\midrule
""" + '\n'.join(rows) + '\n\\bottomrule\n\\end{tabular}'
build('Table2', body)

# Table 3: Astral dilution series
z = pd.read_csv(T / 'TableS_dilution_series.csv'); rows = []
for L in sorted(z.load_pg.unique()):
    x = z[z.load_pg == L].set_index('target_rdr_pct')
    cells = ' & '.join(f'{f0(x.added_total[t])} & {x.gain_pct[t]:.1f} & {x.measured_rdr_pct[t]:.1f}' for t in (1, 2, 5, 10))
    rows.append(f'{L:,} pg & {f0(x.baseline_total[1])} & {cells} \\\\')
grp = ' & '.join(rf'\multicolumn{{3}}{{c}}{{Target RDR {t}\%}}' for t in (1, 2, 5, 10))
cm = ''.join(rf'\cmidrule(lr){{{3 + 3 * k}-{5 + 3 * k}}}' for k in range(4))
body = (r'\begin{tabular}{@{}lr' + 'rrr' * 4 + '@{}}\n\\toprule\n & & ' + grp + ' \\\\\n' + cm + '\n'
        + 'Load & Baseline & ' + ' & '.join(['Add. Pep. & Gain (\\%) & RDR (\\%)'] * 4) + ' \\\\\n\\midrule\n'
        + '\n'.join(rows) + '\n\\bottomrule\n\\end{tabular}')
build('Table3', body)
print('ok', OUT)
