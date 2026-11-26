#!/usr/bin/env python3
"""Combined searches: union of the searches' 1% lists, and what PeptiDIA adds beyond it.

Within-tissue, FDR20 candidate pools, five tissues (heart excluded, as for the empirical
library). Per run and target: base = union of the 1% lists of the searches in the
combination; added = peptides accepted by PeptiDIA in any of those searches and not in
that union; confirmed = in the paired long-gradient reference. Means over runs, then
tissues; rdr = unconfirmed added / all added, pooled. Usage: [--grid DIR] (default v3).
"""
import argparse, glob, itertools, sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from r2_common import TABLES, GRID

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--grid', type=Path, default=GRID); ap.add_argument('--out', type=Path, default=TABLES / 'TableS_combined_searches_peptides.csv')
    a = ap.parse_args()
    acc = {}
    for r in ('FASTA', 'MBR', 'LIBRARY'):
        fs = [f for f in glob.glob(str(a.grid / 'within' / r / '*' / '*_fdr20' / 'accepted.parquet')) if '/Coeur/' not in f]
        acc[r] = pd.concat([pd.read_parquet(f).assign(tissue=Path(f).parts[-3]) for f in fs], ignore_index=True)
    rows = []
    for k in (1, 2, 3):
        for combo in itertools.combinations(('FASTA', 'MBR', 'LIBRARY'), k):
            d = pd.concat([acc[r] for r in combo], ignore_index=True)
            g = d.groupby(['tissue', 'sample', 'target', 'Modified_Sequence']).agg(base=('in_route_baseline', 'any'), model=('from_model', 'any'), true=('in_truth', 'any')).reset_index()
            g['added'] = g.model & ~g.base; g['added_true'] = g.added & g.true
            run = g.groupby(['tissue', 'sample', 'target']).agg(base=('base', 'sum'), added=('added_true', 'sum'), n=('added', 'sum')).reset_index()
            run['pct'] = 100 * run.added / run.base
            for t, x in run.groupby('target'):
                tis = x.groupby('tissue')[['base', 'added', 'pct']].mean()
                rows.append(dict(target=t, combo='+'.join(combo), base=round(tis.base.mean(), 1), added=round(tis.added.mean(), 1),
                                 pct=round(100 * tis.added.mean() / tis.base.mean(), 1), rdr=round(100 * (1 - x.added.sum() / x.n.sum()), 1)))
    o = pd.DataFrame(rows).sort_values(['target', 'combo']); o.to_csv(a.out, index=False); print(o.to_string(index=False))

if __name__ == '__main__':
    main()
