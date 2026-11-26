"""Summarise the MBR/LIBRARY decoy diagnostic on the v2 grid: decoys per 100 accepted targets."""
import glob
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[2];G=ROOT/'results/revision/strict_final_v2/decoy'
f=[x for x in glob.glob(str(G/'*'/'*'/'*'/'*'/'results.csv')) if '/FASTA/' not in x]
d=pd.concat(pd.read_csv(x) for x in f)
g=d.groupby(['route','mode','fdr','target']).agg(runs=('sample','nunique'),targets=('accepted_targets','sum'),decoys=('accepted_decoys','sum'),zero_runs=('accepted_decoys',lambda x:int((x==0).sum())))
g['decoys_per_100']=(100*g.decoys/g.targets).round(2)
g.to_csv(G/'ROUTES_SUMMARY.csv');print(g.to_string())
