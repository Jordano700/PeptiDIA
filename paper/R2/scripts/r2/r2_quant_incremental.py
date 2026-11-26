"""Peptide-level quantification with incremental bins: correlation (Spearman, log2 fast vs long intensity) of the peptides
added at each target that were NOT already added at the next stricter target (1%: all added at 1%; 2%: added at 2% but not
at 1%; ...). Same quantities and averaging as Table 2 (strict_derived.quant): per run, mean over runs of a tissue, then over
tissues; within-tissue empirical library without heart. Cumulative values are recomputed alongside as a check."""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parent))
import strict_derived as S, pandas as pd, numpy as np
api = S.PeptideValidatorAPI(); files = S.discover_available_files_by_dataset(); rows = []; cache = {}
for route in ('FASTA', 'MBR', 'LIBRARY'):
    for mode in ('within', 'cross'):
        for cell in S.cells(mode, route):
            tissue = cell.parent.name; fdr = int(cell.name.split('_fdr')[-1])
            if route == 'LIBRARY' and mode == 'within' and tissue == 'Coeur': continue
            acc = pd.read_parquet(cell / 'accepted.parquet')
            for m, x in acc.groupby('sample'):
                if m not in cache: cache[m] = S.qty_map(api._get_matching_ground_truth_files(m, files))
                long_q = cache[m]
                if route == 'FASTA': fast_q = S.qty_map(S.get_files_for_configured_method(m, fdr), fdr / 100)
                elif route == 'MBR': fast_q = S.mbr_qty(tissue, m, fdr)
                else: fast_q = S.lib_qty(tissue, cell, m, fdr)
                prev = set(); rec = dict(route=route, mode=mode, tissue=tissue, sample=m, fdr=fdr)
                for t, y in x[x.from_model].groupby('target'):
                    cur = set(y.Modified_Sequence)
                    rec[f'cum_{t:g}'], _ = S.rho(fast_q, long_q, cur)
                    rec[f'inc_{t:g}'], rec[f'n_inc_{t:g}'] = S.rho(fast_q, long_q, cur - prev); prev = cur
                rows.append(rec)
d = pd.DataFrame(rows); out = Path('results/revision/strict_final_v3/derived'); d.to_csv(out / 'quant_incremental_by_run.csv', index=False)
t = d.groupby(['route', 'mode', 'fdr', 'tissue']).mean(numeric_only=True).groupby(['route', 'mode', 'fdr']).mean()
t.to_csv(out / 'quant_incremental_summary.csv'); print(t.round(2).to_string())
