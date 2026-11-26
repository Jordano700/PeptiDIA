"""MSFragger-DIA with an FDR-filtered candidate pool, like the DIA-NN routes.

The locked MSFragger run scored every target in the .pin files (no FDR filter, ~30,000 per run).
Here each run's pool is limited to MSFragger's own target-decoy q-value <= 20% or 50%: best PSM
per peptide (highest hyperscore, as in strict_msfragger.py), targets and decoys ranked together
by hyperscore, q = min over lower scores of decoys/targets. Peptides in the run's DIA-NN 1% list
are removed (as in strict_msfragger_beyond_diann.py). Saved strict scores are reused (no
refitting); the cutoff is re-chosen on calibration rows filtered the same way.
Writes results/revision/strict_final_v3/msfragger/fdr_pool.csv.
"""
import glob, os, sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'src')); sys.path.insert(0, str(HERE))
from validated_calibration import thresholds
from msfragger_loo import ARCHIVE, strip
from strict_final_runner import TARGETS
from final_standard_routes import TISSUES
from peptidia.core.peptide_validator_api import PeptideValidatorAPI
GRID = Path(os.environ.get('MSF_GRID', ROOT / 'results/revision/strict_final_v3/msfragger'))

def qvalues():
    out = []
    for t in TISSUES:
        for f in sorted((ARCHIVE / t).glob('*.pin')):
            p = pd.read_csv(f, sep='\t', usecols=['Label', 'hyperscore', 'Peptide'], low_memory=False)
            p['pep'] = p.Peptide.map(strip); p['is_decoy'] = p.Label == -1
            p = p.sort_values('hyperscore', ascending=False).drop_duplicates(['pep', 'is_decoy'])
            d = np.cumsum(p.is_decoy.values); tg = np.cumsum(~p.is_decoy.values)
            q = np.minimum.accumulate((d / np.maximum(tg, 1))[::-1])[::-1]
            out.append(pd.DataFrame({'sample': f'{t}_{f.stem}', 'pep': p.pep.values, 'is_decoy': p.is_decoy.values, 'q': q}))
    return pd.concat(out, ignore_index=True)

def main():
    q = qvalues(); qt = q[~q.is_decoy].set_index(['sample', 'pep']).q
    api = PeptideValidatorAPI(); base = {}
    def nb(m):
        if m not in base: base[m] = {strip(x) for x in api._load_baseline_peptides(m)}
        return base[m]
    rows = []
    for cell in sorted(Path(c).parent for c in glob.glob(str(GRID / '*' / '*' / 'COMPLETE.json'))):
        cal = pd.read_parquet(cell / 'calibration.parquet'); test = pd.read_parquet(cell / 'test.parquet')
        test = test[~test.is_decoy & ~test.in_base]
        cal = cal[[p not in nb(m) for m, p in zip(cal['sample'], cal.pep)]]
        for pool in (20, 50):
            c = cal[qt.reindex(list(zip(cal['sample'], cal.pep))).values <= pool / 100]
            x = test[qt.reindex(list(zip(test['sample'], test.pep))).values <= pool / 100]
            cuts = thresholds(c.label, c.score, TARGETS)
            for t, cut in cuts.items():
                for m, y in x.groupby('sample'):
                    acc = y[y.score >= cut]
                    rows.append(dict(tissue=cell.parent.name, unit=cell.name, sample=m, pool_fdr=pool, target=t, threshold=cut,
                                     diann_baseline=len(nb(m)), candidates=len(y), ceiling=int(y.label.sum()),
                                     accepted=len(acc), true=int(acc.label.sum())))
    d = pd.DataFrame(rows); d.to_csv(GRID / 'fdr_pool.csv', index=False)
    s = d.groupby(['pool_fdr', 'target']).agg(runs=('sample', 'nunique'), candidates=('candidates', 'mean'), ceiling=('ceiling', 'mean'),
                                              added=('true', 'mean'), accepted=('accepted', 'sum'), true=('true', 'sum')).reset_index()
    s['rdr_pct'] = 100 * (s.accepted - s.true) / s.accepted.where(s.accepted > 0)
    print(s.round(2).to_string(index=False))

if __name__ == '__main__':
    main()
