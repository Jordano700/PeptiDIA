"""Raw score vs isotonic-calibrated score for choosing the cutoff, on the final strict grid (v3).
Isotonic regression is fitted on each cell's out-of-fold calibration scores (training donors, real
labels), as in the first-revision method; the same thresholds() rule is then applied to the calibrated
calibration scores, and the held-out runs are scored with the same mapping. Ranking is unchanged; only
the possible cutoff positions differ (isotonic creates ties). Library: within-tissue heart excluded.
Writes results/revision/strict_final_v3/derived/isotonic_compare.csv."""
import glob, sys
from pathlib import Path
import pandas as pd
from sklearn.isotonic import IsotonicRegression
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / 'dev/revision'))
from validated_calibration import thresholds
G = ROOT / 'results/revision/strict_final_v3'; rows = []
for mode in ('within', 'cross'):
    for cell in sorted(Path(p).parent for p in glob.glob(str(G / mode / '*' / '*' / '*_fdr20' / 'COMPLETE.json'))):
        route, tissue = cell.parts[-3], cell.parts[-2]
        if route == 'LIBRARY' and mode == 'within' and tissue == 'Coeur': continue
        cal = pd.read_parquet(cell / 'calibration.parquet'); te = pd.read_parquet(cell / 'test.parquet')
        iso = IsotonicRegression(out_of_bounds='clip', y_min=0, y_max=1).fit(cal.score, cal.label)
        c_iso = iso.predict(cal.score); t_iso = iso.predict(te.score)
        for kind, cs, ts in (('raw', cal.score.values, te.score.values), ('isotonic', c_iso, t_iso)):
            cuts = thresholds(cal.label, pd.Series(cs), [1., 2., 5.])
            for t, cut in cuts.items():
                acc = te[ts >= cut]
                for m, x in acc.groupby('sample'):
                    rows.append(dict(mode=mode, route=route, tissue=tissue, sample=m, target=t, kind=kind, added=int(x.label.sum()), accepted=len(x)))
                for m in set(te['sample']) - set(acc['sample']):
                    rows.append(dict(mode=mode, route=route, tissue=tissue, sample=m, target=t, kind=kind, added=0, accepted=0))
d = pd.DataFrame(rows); d.to_csv(G / 'derived' / 'isotonic_compare.csv', index=False)
t = d.groupby(['route', 'mode', 'target', 'kind', 'tissue']).agg(a=('added', 'mean'), n=('accepted', 'sum'), c=('added', 'sum')).reset_index()
s = t.groupby(['route', 'mode', 'target', 'kind']).agg(added_per_run=('a', 'mean'), n=('n', 'sum'), c=('c', 'sum')).reset_index()
s['rdr'] = 100 * (s.n - s.c) / s.n
w = s.pivot_table(index=['route', 'mode', 'target'], columns='kind', values=['added_per_run', 'rdr']).round(2)
print(w.to_string())
