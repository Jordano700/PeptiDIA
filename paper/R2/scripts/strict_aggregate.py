"""Collect the per-cell outputs of the locked strict grid into the summary files the
tables read: ALL_RESULTS.csv (grid results.csv) and decoy_consistent/ALL.csv."""
import glob, sys
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[2];GRID=ROOT/'results/revision/strict_final_v3'
for pattern,dest in [('{within,cross}','ALL_RESULTS.csv'),('decoy_consistent/{within,cross}','decoy_consistent/ALL.csv')]:
    files=[f for m in ('within','cross') for f in sorted(glob.glob(str(GRID/pattern.replace('{within,cross}',m)/'*'/'*'/'*_fdr*'/'results.csv')))
           if (Path(f).parent/'COMPLETE.json').exists()]
    if not files:print(dest,"no complete cells yet");continue
    d=pd.concat([pd.read_csv(f) for f in files],ignore_index=True)
    d.to_csv(GRID/dest,index=False);print(dest,len(files),'cells',len(d),'rows')
