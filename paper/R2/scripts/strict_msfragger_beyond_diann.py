"""MSFragger-DIA strict route, cutoff chosen on candidates beyond DIA-NN's 1% list.

Reuses the saved strict scores (no refitting). The locked run chose the point_G5
cutoff on every MSFragger candidate, so the 1% target was spent mostly on easy
peptides DIA-NN already reports. Here peptides in each run's DIA-NN 1% list are
removed from both the calibration scores and the test scores before the cutoff
is chosen, as the main routes remove their own 1% list.
"""
import glob, os, sys
from pathlib import Path
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(HERE))
from validated_calibration import thresholds
from msfragger_loo import strip
from strict_final_runner import TARGETS
from peptidia.core.peptide_validator_api import PeptideValidatorAPI

GRID=Path(os.environ.get('MSF_GRID',ROOT/'results/revision/strict_final_v3/msfragger'))

def main():
    api=PeptideValidatorAPI();base={}
    def in_base(d):
        for m in d['sample'].unique():
            if m not in base:base[m]={strip(x) for x in api._load_baseline_peptides(m)}
        return [p in base[m] for m,p in zip(d['sample'],d['pep'])]
    rows=[]
    for cell in sorted(Path(c).parent for c in glob.glob(str(GRID/'*'/'*'/'COMPLETE.json'))):
        cal=pd.read_parquet(cell/'calibration.parquet');test=pd.read_parquet(cell/'test.parquet')
        cal=cal[~pd.Series(in_base(cal),index=cal.index)]
        test=test[~test.is_decoy&~test.in_base]
        cuts=thresholds(cal.label,cal.score,TARGETS)
        for t,cut in cuts.items():
            for m,x in test.groupby('sample'):
                acc=x[x.score>=cut]
                rows.append(dict(tissue=cell.parent.name,unit=cell.name,sample=m,target=t,threshold=cut,
                    diann_baseline=len(base.get(m) or {strip(p) for p in api._load_baseline_peptides(m)}),
                    candidates=len(x),ceiling=int(x.label.sum()),accepted=len(acc),true=int(acc.label.sum())))
    out=pd.DataFrame(rows);out.to_csv(GRID/'beyond_diann_cutoff.csv',index=False)
    g=out.groupby('target').agg(runs=('sample','nunique'),acc=('accepted','sum'),true=('true','sum'),per_run=('true','mean'),base=('diann_baseline','mean'))
    g['pct']=100*g.per_run/g.base;g['rdr']=100*(g.acc-g.true)/g.acc
    print(g.round(2).to_string())

if __name__=='__main__':main()
