"""Protein-level effect of the peptides PeptiDIA adds, from the strict v2 grid (1% target).

Per run and search: BEFORE = the search's own 1% peptides; AFTER = those plus every
peptide PeptiDIA accepted (confirmed or not). Peptide quantity = Precursor.Quantity summed
over the peptide's precursors in the fast-run report of the candidate search; protein
group = that report's Protein.Group. Protein quantity = median log2 peptide quantity
(also mean of the top-3 peptides). The long-gradient reference is aggregated the same
way from its 1% peptides (heart: three long runs per donor, peptide quantities averaged).
Accuracy = correlation of fast and long protein quantities; completeness = protein groups
with >=1 / >=2 peptides per run and protein groups quantified in every run of a tissue;
heart triplicate CV. Heart within-tissue empirical library is excluded as elsewhere.
"""
import glob, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr, wilcoxon

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / 'src')); sys.path.insert(0, str(HERE.parent))
from peptidia.core.dataset_utils import get_files_for_configured_method, discover_available_files_by_dataset
from peptidia.core.peptide_validator_api import PeptideValidatorAPI

GRID = ROOT / 'results/revision/strict_final_v3'
OUT = ROOT / 'results/revision/r2_assets/tables'
PLAN = json.loads((ROOT / 'results/revision/nested_library_plan/PLAN.json').read_text())['units']
Q = 'Precursor.Quantity'
COLS = ['Run', 'Modified.Sequence', 'Protein.Group', Q, 'Q.Value']
NAMES = {'Artere': 'Artery', 'Coeur': 'Heart', 'Colon': 'Colon', 'Foie': 'Liver', 'Gras': 'Adipose', 'Ileon': 'Ileum'}
ROUTE = {'FASTA': 'Library-free', 'MBR': 'MBR', 'LIBRARY': 'Empirical library'}


def peptides(d, qmax):
    d = d[(d['Q.Value'] <= qmax)].copy()
    if 'Decoy' in d:
        d = d[d.Decoy == 0]
    d[Q] = pd.to_numeric(d[Q], errors='coerce'); d = d[d[Q] > 0]
    g = d.groupby('Modified.Sequence').agg(qty=(Q, 'sum'), pg=('Protein.Group', 'first'))
    return g


_mbr = {}
def fast_report(route, tissue, m, cell, fdr):
    run = m.split('_' + tissue + '_')[-1]
    if route == 'FASTA':
        d = pd.concat([pd.read_parquet(p, columns=COLS + ['Decoy']) for p in get_files_for_configured_method(m, fdr)])
    elif route == 'MBR':
        if (tissue, fdr) not in _mbr:
            _mbr[tissue, fdr] = pd.read_parquet(ROOT / f'results/revision/mbr_{tissue}/B{fdr}_mbr_fdr{fdr}/report.parquet', columns=COLS)
        d = _mbr[tissue, fdr]; d = d[d.Run.astype(str).str.endswith('_' + tissue + '_' + run)]
    else:
        unit = cell.name.rsplit('_fdr', 1)[0]
        u = next(x for x in PLAN if x['held_donor'] == unit)
        s = next(x for x in u['searches'] if x['run'] == run and x['fdr'] == fdr); cmd = s['command']
        d = pd.read_parquet(Path(cmd[cmd.index('--out') + 1]).with_suffix('.parquet'), columns=COLS)
        d = d[d.Run.astype(str).str.endswith(run)]
    return peptides(d, fdr / 100)


_long = {}
def long_peptides(api, files, m):
    if m not in _long:
        parts = []
        for p in api._get_matching_ground_truth_files(m, files):
            d = pd.read_parquet(p)
            parts.append(peptides(d[[c for c in COLS + ['Decoy'] if c in d.columns]], 0.01))
        q = pd.concat([x.qty for x in parts], axis=1).mean(axis=1)
        pg = pd.concat([x.pg for x in parts]).groupby(level=0).first()
        _long[m] = pd.DataFrame({'qty': q, 'pg': pg.reindex(q.index)})
    return _long[m]


def proteins(pep, top3=False):
    x = pep.assign(l=np.log2(pep.qty))
    if top3:
        return x.groupby('pg').l.apply(lambda v: v.nlargest(3).mean())
    return x.groupby('pg').l.median()


def corr(a, b):
    k = a.index.intersection(b.index)
    if len(k) < 20:
        return np.nan, np.nan, len(k)
    return spearmanr(a[k], b[k]).correlation, pearsonr(a[k], b[k])[0], len(k)


def main():
    api = PeptideValidatorAPI(); files = discover_available_files_by_dataset()
    runs, sets = [], {}
    for fdr in (20, 50):
        for mode in ('within', 'cross'):
            for route in ('FASTA', 'MBR', 'LIBRARY'):
                for c in sorted(glob.glob(str(GRID / mode / route / '*' / f'*_fdr{fdr}' / 'COMPLETE.json'))):
                    cell = Path(c).parent; tissue = cell.parent.name
                    if mode == 'within' and route == 'LIBRARY' and tissue == 'Coeur':
                        continue
                    acc = pd.read_parquet(cell / 'accepted.parquet'); acc = acc[acc.target == 1.0]
                    for m, a in acc.groupby('sample'):
                        rep = fast_report(route, tissue, m, cell, fdr)
                        before = rep.loc[rep.index.intersection(a[a.in_route_baseline].Modified_Sequence)]
                        after = rep.loc[rep.index.intersection(a.Modified_Sequence)]
                        lp = long_peptides(api, files, m)
                        lprot = proteins(lp); lprot3 = proteins(lp, True)
                        pb, pa = proteins(before), proteins(after)
                        pb3, pa3 = proteins(before, True), proteins(after, True)
                        nb, na = before.groupby('pg').size(), after.groupby('pg').size()
                        gained = na.index[(na.reindex(na.index).values > nb.reindex(na.index).fillna(0).values)]
                        both = pb.index.intersection(pa.index)
                        row = dict(fdr=fdr, mode=mode, route=route, tissue=tissue, run=m,
                                   pg_ge1_before=len(nb), pg_ge1_after=len(na),
                                   pg_ge2_before=int((nb >= 2).sum()), pg_ge2_after=int((na >= 2).sum()),
                                   peptides_before=len(before), peptides_after=len(after), groups_gained=len(gained))
                        for tag, b_, a_, L in (('med', pb, pa, lprot), ('top3', pb3, pa3, lprot3)):
                            row[f'{tag}_rho_before'], row[f'{tag}_r_before'], row[f'{tag}_n_before'] = corr(b_, L)
                            row[f'{tag}_rho_after'], row[f'{tag}_r_after'], row[f'{tag}_n_after'] = corr(a_, L)
                            row[f'{tag}_rho_paired_before'], _, row[f'{tag}_n_paired'] = corr(b_[both], L)
                            row[f'{tag}_rho_paired_after'], _, _ = corr(a_[both], L)
                            g = both.intersection(gained)
                            row[f'{tag}_rho_gained_before'], _, row[f'{tag}_n_gained'] = corr(b_[g], L)
                            row[f'{tag}_rho_gained_after'], _, _ = corr(a_[g], L)
                        runs.append(row)
                        sets[(fdr, mode, route, tissue, m)] = (pb, pa)
                print(f'done FDR{fdr} {mode}', flush=True)
    R = pd.DataFrame(runs); R.to_csv(OUT / 'TableS_protein_quant_per_run.csv', index=False)

    comp = []
    for (fdr, mode, route, tissue), g in R.groupby(['fdr', 'mode', 'route', 'tissue']):
        ms = list(g.run)
        allb = set.intersection(*[set(sets[(fdr, mode, route, tissue, m)][0].index) for m in ms])
        alla = set.intersection(*[set(sets[(fdr, mode, route, tissue, m)][1].index) for m in ms])
        row = dict(fdr=fdr, mode=mode, route=route, tissue=tissue, runs=len(ms), pg_all_runs_before=len(allb), pg_all_runs_after=len(alla))
        if tissue == 'Coeur':
            cvs = {}
            for donor in ('A08', 'A55'):
                dm = [m for m in ms if f'_{donor}_' in m]
                if len(dm) < 3:
                    continue
                for k, idx in (('before', 0), ('after', 1)):
                    M = pd.concat([sets[(fdr, mode, route, tissue, m)][idx] for m in dm], axis=1).dropna()
                    lin = 2 ** M
                    cvs.setdefault(k, []).append(lin.std(axis=1) / lin.mean(axis=1))
            if cvs:
                row['heart_median_cv_before'] = float(pd.concat(cvs['before']).median())
                row['heart_median_cv_after'] = float(pd.concat(cvs['after']).median())
        comp.append(row)
    C = pd.DataFrame(comp); C.to_csv(OUT / 'TableS_protein_quant_completeness_by_tissue.csv', index=False)

    rows = []
    for (fdr, mode, route), g in R.groupby(['fdr', 'mode', 'route']):
        t = g.groupby('tissue').mean(numeric_only=True)
        c = C[(C.fdr == fdr) & (C['mode'] == mode) & (C.route == route)]
        d = (g.med_rho_paired_after - g.med_rho_paired_before).dropna()
        rows.append(dict(fdr=fdr, mode=mode, search=ROUTE[route], runs=len(g), tissues=g.tissue.nunique(),
            rho_before=t.med_rho_before.mean(), rho_after=t.med_rho_after.mean(),
            rho_paired_before=t.med_rho_paired_before.mean(), rho_paired_after=t.med_rho_paired_after.mean(),
            paired_runs_better=int((d > 0).sum()), paired_runs_worse=int((d < 0).sum()),
            paired_wilcoxon_p=float(wilcoxon(d).pvalue) if len(d) > 5 else np.nan,
            rho_gained_before=t.med_rho_gained_before.mean(), rho_gained_after=t.med_rho_gained_after.mean(),
            top3_rho_paired_before=t.top3_rho_paired_before.mean(), top3_rho_paired_after=t.top3_rho_paired_after.mean(),
            pg_ge1_before=t.pg_ge1_before.mean(), pg_ge1_after=t.pg_ge1_after.mean(),
            pg_ge2_before=t.pg_ge2_before.mean(), pg_ge2_after=t.pg_ge2_after.mean(),
            pg_all_runs_before=c.pg_all_runs_before.mean(), pg_all_runs_after=c.pg_all_runs_after.mean()))
    S = pd.DataFrame(rows); S.to_csv(OUT / 'TableS_protein_quant_summary.csv', index=False)
    print(S.round(3).to_string())
    print(C[C.tissue == 'Coeur'].round(3).to_string())


if __name__ == '__main__':
    main()
