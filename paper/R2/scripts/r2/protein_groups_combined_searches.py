"""Protein-group evidence when the 1% lists of several searches are combined (within-tissue, FDR20).

Same mapping as strict_derived.protein(): peptides (mods stripped, I=L) mapped to the unique
protein group of the run's long-gradient reference. Baseline = union of the chosen searches'
1% lists; added = confirmed PeptiDIA additions from any chosen search, minus that baseline.
Heart is excluded (no valid within-tissue empirical-library result).
"""
import glob, itertools, sys
from collections import defaultdict
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'src')); sys.path.insert(0, str(ROOT / 'dev/revision'))
from validated_calibration import bare_sequence
from peptidia.core.peptide_validator_api import PeptideValidatorAPI
from peptidia.core.dataset_utils import discover_available_files_by_dataset
GRID = ROOT / 'results/revision/strict_final_v3/within'
api = PeptideValidatorAPI(); files = discover_available_files_by_dataset()
data = {}
for r in ('FASTA', 'MBR', 'LIBRARY'):
    for f in glob.glob(str(GRID / r / '*' / '*_fdr20' / 'accepted.parquet')):
        t = Path(f).parts[-3]
        if t == 'Coeur': continue
        a = pd.read_parquet(f)
        for (m, tg), x in a.groupby(['sample', 'target']):
            d = data.setdefault((m, tg), {'tissue': t})
            d[r] = (set(x[x.in_route_baseline].Modified_Sequence.map(bare_sequence)),
                    set(x[x.from_model & x.in_truth & ~x.in_route_baseline].Modified_Sequence.map(bare_sequence)))
refmap = {}
rows = []
for (m, tg), d in data.items():
    if len(d) < 4: continue
    if m not in refmap:
        ref = pd.concat([pd.read_parquet(p, columns=['Modified.Sequence', 'Protein.Group']) for p in api._get_matching_ground_truth_files(m, files)])
        mp = defaultdict(set)
        for s, g in zip(ref['Modified.Sequence'].map(bare_sequence), ref['Protein.Group']):
            if isinstance(g, str) and g.strip(): mp[s].add(';'.join(sorted(set(g.split(';')))))
        refmap[m] = {s: next(iter(v)) for s, v in mp.items() if len(v) == 1}
    uniq = refmap[m]
    for k in (1, 2, 3):
        for combo in itertools.combinations(('FASTA', 'MBR', 'LIBRARY'), k):
            bseq = set().union(*[d[r][0] for r in combo]); resc = set().union(*[d[r][1] for r in combo]) - bseq
            base = defaultdict(int); add = defaultdict(int)
            for s in bseq:
                if s in uniq: base[uniq[s]] += 1
            for s in resc:
                if s in uniq: add[uniq[s]] += 1
            c = dict(deepened=0, promoted=0, new_1=0, new_ge2=0)
            for g, a in add.items():
                b = base.get(g, 0)
                c['deepened' if b >= 2 else 'promoted' if b == 1 else 'new_1' if a == 1 else 'new_ge2'] += 1
            rows.append(dict(tissue=d['tissue'], sample=m, target=tg, searches='+'.join(combo), baseline_groups=len(base), **c))
df = pd.DataFrame(rows); df['new'] = df.new_1 + df.new_ge2
out = ROOT / 'results/revision/r2_assets/tables'
df.to_csv(out / 'TableS_protein_groups_combined_searches_by_run.csv', index=False)
s = df.groupby(['target', 'searches', 'tissue']).mean(numeric_only=True).groupby(['target', 'searches']).mean().round(1)
s.to_csv(out / 'TableS_protein_groups_combined_searches.csv')
print(s[['baseline_groups', 'new', 'new_ge2', 'promoted', 'deepened']].to_string())
