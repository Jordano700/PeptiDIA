"""Platt scaling vs raw score on the final strict grid (v3): Platt (logistic regression on the score,
fitted on each cell's training-donor calibration scores and real labels) is applied to calibration and
test scores; the same thresholds() rule picks the cutoff. Reports whether the accepted peptides differ.
Writes results/revision/strict_final_v3/derived/platt_check.csv."""
import glob, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / 'dev/revision'))
from validated_calibration import thresholds
G = ROOT / 'results/revision/strict_final_v3'; rows = []
for mode in ('within', 'cross'):
    for fdr in (20, 50):
        for cell in sorted(Path(p).parent for p in glob.glob(str(G / mode / '*' / '*' / f'*_fdr{fdr}' / 'COMPLETE.json'))):
            cal = pd.read_parquet(cell / 'calibration.parquet'); te = pd.read_parquet(cell / 'test.parquet')
            lr = LogisticRegression(C=1e6).fit(cal[['score']].values, cal.label.values)
            pc = lr.predict_proba(cal[['score']].values)[:, 1]; pt = lr.predict_proba(te[['score']].values)[:, 1]
            raw = thresholds(cal.label, cal.score, [1., 2., 5., 10.]); pl = thresholds(cal.label, pd.Series(pc), [1., 2., 5., 10.])
            for t in raw:
                a = set(te.loc[te.score >= raw[t], 'Modified.Sequence'] + '|' + te.loc[te.score >= raw[t], 'sample'])
                b = set(te.loc[pt >= pl[t], 'Modified.Sequence'] + '|' + te.loc[pt >= pl[t], 'sample'])
                rows.append(dict(mode=mode, route=cell.parts[-3], tissue=cell.parts[-2], unit=cell.name, target=t,
                                 raw_accepted=len(a), platt_accepted=len(b), differ=len(a ^ b)))
d = pd.DataFrame(rows); d.to_csv(G / 'derived' / 'platt_check.csv', index=False)
print('cells x targets:', len(d), '| total accepted raw:', d.raw_accepted.sum(), '| Platt:', d.platt_accepted.sum(), '| peptides that differ:', d.differ.sum())
print(d[d.differ > 0].groupby(['route', 'mode', 'target']).differ.sum().to_string() if (d.differ > 0).any() else 'identical in every cell')
