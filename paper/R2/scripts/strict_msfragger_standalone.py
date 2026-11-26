"""MSFragger-DIA as a stand-alone search, treated like the DIA-NN routes.

Baseline = MSFragger's own 1% list (target-decoy q <= 1%, from strict_msfragger_fdr_pool.qvalues).
Candidate pool = MSFragger targets with 1% < q <= 20% (or 50%). Saved strict scores reused (no
refitting); cutoff re-chosen on the training donors' calibration rows filtered the same way
(their own runs' q-values). Labels: paired long-gradient 1% reference, as everywhere.
Writes results/revision/strict_final_v3/msfragger/standalone.csv.
--qsource mokapot: q-values from Percolator-style rescoring (msfragger_mokapot.py, peptide level,
best q per bare peptide per run) instead of hyperscore target-decoy; writes standalone_mokapot.csv.
"""
import argparse, glob, sys
from pathlib import Path
import pandas as pd
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'src')); sys.path.insert(0, str(HERE))
from validated_calibration import thresholds
from strict_final_runner import TARGETS
from strict_msfragger_fdr_pool import qvalues, GRID
from msfragger_loo import strip

def mokapot_q():
    out = []
    for f in sorted((ROOT / 'results/revision/strict_final_v3/msfragger/mokapot').glob('*.tsv')):
        p = pd.read_csv(f, sep='\t'); p = p[p.Label.astype(str) == 'True'] if 'Label' in p else p
        p['pep'] = p.Peptide.map(strip)
        out.append(p.groupby('pep', as_index=False).q.min().assign(sample=f.stem, is_decoy=False))
    return pd.concat(out, ignore_index=True)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--qsource', choices=['hyperscore', 'mokapot'], default='hyperscore'); a = ap.parse_args()
    q = qvalues() if a.qsource == 'hyperscore' else mokapot_q(); qt = q[~q.is_decoy].set_index(['sample', 'pep']).q
    base = q[~q.is_decoy & (q.q <= .01)].groupby('sample').pep.apply(set)
    rows = []
    for cell in sorted(Path(c).parent for c in glob.glob(str(GRID / '*' / '*' / 'COMPLETE.json'))):
        cal = pd.read_parquet(cell / 'calibration.parquet'); test = pd.read_parquet(cell / 'test.parquet')
        test = test[~test.is_decoy]
        cq = qt.reindex(list(zip(cal['sample'], cal.pep))).values; tq = qt.reindex(list(zip(test['sample'], test.pep))).values
        for pool in (20, 50):
            c = cal[(cq > .01) & (cq <= pool / 100)]; x = test[(tq > .01) & (tq <= pool / 100)]
            cuts = thresholds(c.label, c.score, TARGETS)
            for t, cut in cuts.items():
                for m, y in x.groupby('sample'):
                    acc = y[y.score >= cut]
                    rows.append(dict(tissue=cell.parent.name, unit=cell.name, sample=m, pool_fdr=pool, target=t, threshold=cut,
                                     msf_baseline=len(base.get(m, set())), candidates=len(y), ceiling=int(y.label.sum()),
                                     accepted=len(acc), true=int(acc.label.sum())))
    d = pd.DataFrame(rows); d.to_csv(GRID / ('standalone.csv' if a.qsource == 'hyperscore' else 'standalone_mokapot.csv'), index=False)
    d['gain'] = 100 * d.true / d.msf_baseline
    per = d.groupby(['pool_fdr', 'target', 'tissue']).agg(base=('msf_baseline', 'mean'), cand=('candidates', 'mean'), ceil=('ceiling', 'mean'),
                                                         added=('true', 'mean'), gain=('gain', 'mean'), acc=('accepted', 'sum'), tr=('true', 'sum'))
    s = per.groupby(['pool_fdr', 'target']).agg(baseline=('base', 'mean'), candidates=('cand', 'mean'), recoverable=('ceil', 'mean'),
                                                added=('added', 'mean'), gain_pct=('gain', 'mean'), acc=('acc', 'sum'), tr=('tr', 'sum')).reset_index()
    s['rdr_pct'] = 100 * (s.acc - s.tr) / s.acc.where(s.acc > 0)
    print(s.round(2).to_string(index=False))
    print(per.xs((20, 1.0)).round(1).to_string())

if __name__ == '__main__':
    main()
