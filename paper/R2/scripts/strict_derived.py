"""Derived tables from the locked strict grid, without any training.

quant     Table 3 / S6 definition (quant_validation_86.py): Spearman correlation of
          log2 Precursor.Quantity between the fast run and its long-gradient
          reference, quantities averaged over a peptide's precursor rows. Baseline
          = the run's own 1% list; each target = the peptides PeptiDIA accepted
          beyond it. all three routes, within and cross, FDR20 and FDR50.
protein   Table S18-S20 categories (build_validated_protein_support.py): reference-
          confirmed additions, as distinct bare I=L sequences, mapped to the run's
          own reference protein group when the mapping is unique. Baseline = the
          route's own 1% list. Deepened (group already had >=2 peptides), promoted
          (1 -> >=2), new with 1, new with >=2. Not protein-level FDR control.
matched   Table 2 / S5: for each run and target, the same number of extra peptides
          taken by raising the DIA-NN q-value cutoff instead (lowest q first among
          the same candidates beyond the 1% list); measured RDR of both sets.
          Library-free, within and cross, FDR20 and FDR50.
abundance Figure S8: per run, median Precursor.Quantity of the 1% baseline divided
          by the median of the peptides PeptiDIA added (fast-run quantities,
          averaged over a peptide's precursor rows); mean of tissue means.
importance  mean gain of the strict fold models saved by the decoy job
          (strict_followup.py), per condition (library-free, within/cross x FDR20/50).
"""
import argparse, glob, json, os, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(HERE))
from peptidia.core.dataset_utils import get_files_for_configured_method, discover_available_files_by_dataset
from peptidia.core.peptide_validator_api import PeptideValidatorAPI
from validated_calibration import bare_sequence

GRID=ROOT/'results/revision/strict_final_v3';OUT=GRID/'derived';QTY='Precursor.Quantity'

def qty_map(paths,q=None):
    d=pd.concat([pd.read_parquet(p,columns=['Modified.Sequence',QTY,'Q.Value']) for p in paths],ignore_index=True)
    if q is not None:d=d[d['Q.Value']<=q]
    d[QTY]=pd.to_numeric(d[QTY],errors='coerce');d=d[d[QTY]>0]
    return d.groupby('Modified.Sequence')[QTY].mean()

def rho(fast,long,peps):
    peps=[p for p in peps if p in fast.index and p in long.index]
    if len(peps)<10:return np.nan,len(peps)
    x=np.log2(fast.loc[peps].to_numpy(float));y=np.log2(long.loc[peps].to_numpy(float))
    return float(spearmanr(x,y).correlation),len(peps)

def cells(mode,route):
    return sorted(Path(c).parent for c in glob.glob(str(GRID/mode/route/'*'/'*_fdr*'/'COMPLETE.json')))

def mbr_qty(tissue,m,q,cache={}):
    if (tissue,q) not in cache:
        folder='B_mbr_fdr1' if q==1 else f'B{q}_mbr_fdr{q}'
        cache[tissue,q]=pd.read_parquet(ROOT/f'results/revision/mbr_{tissue}/{folder}/report.parquet',columns=['Run','Modified.Sequence',QTY,'Q.Value'])
    d=cache[tissue,q];run=m[len(tissue)+1:];d=d[d.Run.astype(str).str.endswith(run)&(d['Q.Value']<=q/100)].copy()
    d[QTY]=pd.to_numeric(d[QTY],errors='coerce');d=d[d[QTY]>0]
    return d.groupby('Modified.Sequence')[QTY].mean()

def lib_qty(tissue,cell,m,q):
    unit=cell.name.rsplit('_fdr',1)[0];run=m.split('_'+tissue+'_')[-1]
    u=next(x for x in json.loads((ROOT/'results/revision/nested_library_plan/PLAN.json').read_text())['units'] if x['held_donor']==unit)
    s=next(x for x in u['searches'] if x['run']==run and x['fdr']==q);cmd=s['command']
    d=pd.read_parquet(Path(cmd[cmd.index('--out')+1]).with_suffix('.parquet'),columns=['Run','Modified.Sequence',QTY,'Q.Value'])
    d=d[d.Run.astype(str).str.endswith(run)&(d['Q.Value']<=max(q,1)/100)].copy()
    d[QTY]=pd.to_numeric(d[QTY],errors='coerce');d=d[d[QTY]>0]
    return d.groupby('Modified.Sequence')[QTY].mean()

def quant(api,files):
    rows=[];cache={}
    for route in ('FASTA','MBR','LIBRARY'):
        for mode in ('within','cross'):
            for cell in cells(mode,route):
                tissue=cell.parent.name;fdr=int(cell.name.split('_fdr')[-1]);acc=pd.read_parquet(cell/'accepted.parquet')
                for m,x in acc.groupby('sample'):
                    if m not in cache:cache[m]=qty_map(api._get_matching_ground_truth_files(m,files))
                    long_q=cache[m]
                    if route=='FASTA':base_q=qty_map(get_files_for_configured_method(m,1),.01);fast_q=qty_map(get_files_for_configured_method(m,fdr),fdr/100)
                    elif route=='MBR':base_q=mbr_qty(tissue,m,1);fast_q=mbr_qty(tissue,m,fdr)
                    else:base_q=lib_qty(tissue,cell,m,1);fast_q=lib_qty(tissue,cell,m,fdr)
                    rec=dict(route=route,mode=mode,tissue=tissue,unit=cell.name.rsplit('_fdr',1)[0],sample=m,fdr=fdr)
                    rec['baseline'],rec['n_baseline']=rho(base_q,long_q,base_q.index)
                    for t,y in x.groupby('target'):
                        rec[f'rho_{t:g}'],rec[f'n_{t:g}']=rho(fast_q,long_q,y[y.from_model].Modified_Sequence)
                    rows.append(rec)
    d=pd.DataFrame(rows);d.to_csv(OUT/'quant_by_run.csv',index=False)
    t=d.groupby(['route','mode','fdr','tissue']).mean(numeric_only=True).groupby(['route','mode','fdr']).mean()
    t.to_csv(OUT/'quant_summary_mean_of_tissues.csv');return t

def protein(api,files):
    rows=[];refmap={}
    for mode,routes in (('within',('FASTA','MBR','LIBRARY')),('cross',('FASTA','MBR','LIBRARY'))):
        for route in routes:
            for cell in cells(mode,route):
                fdr=int(cell.name.split('_fdr')[-1]);acc=pd.read_parquet(cell/'accepted.parquet')
                for m,x in acc.groupby('sample'):
                    if m not in refmap:
                        ref=pd.concat([pd.read_parquet(p,columns=['Modified.Sequence','Protein.Group']) for p in api._get_matching_ground_truth_files(m,files)])
                        mp=defaultdict(set)
                        for s,g in zip(ref['Modified.Sequence'].map(bare_sequence),ref['Protein.Group']):
                            if isinstance(g,str) and g.strip():mp[s].add(';'.join(sorted(set(g.split(';')))))
                        refmap[m]={s:next(iter(v)) for s,v in mp.items() if len(v)==1}
                    uniq=refmap[m]
                    for t,y in x.groupby('target'):
                        bseq=set(y[y.in_route_baseline].Modified_Sequence.map(bare_sequence))
                        resc=set(y[y.from_model&y.in_truth&~y.in_route_baseline].Modified_Sequence.map(bare_sequence))-bseq
                        base=defaultdict(int);add=defaultdict(int)
                        for s in bseq:
                            if s in uniq:base[uniq[s]]+=1
                        for s in resc:
                            if s in uniq:add[uniq[s]]+=1
                        bt=len(base);c=dict(deepened=0,promoted=0,new_1=0,new_ge2=0)
                        for g,a in add.items():
                            b=base.get(g,0)
                            c['deepened' if b>=2 else 'promoted' if b==1 else 'new_1' if a==1 else 'new_ge2']+=1
                        rows.append(dict(mode=mode,route=route,tissue=cell.parent.name,sample=m,fdr=fdr,target=t,baseline_groups=bt,**c,
                            rescued_sequences=len(resc),unmapped_rescued=sum(s not in uniq for s in resc)))
    d=pd.DataFrame(rows)
    for k in ('deepened','promoted','new_1','new_ge2'):d[k+'_pct']=100*d[k]/d.baseline_groups
    d['new_groups']=d.new_1+d.new_ge2;d['gaining_evidence_pct']=d[['deepened_pct','promoted_pct','new_1_pct','new_ge2_pct']].sum(axis=1)
    d.to_csv(OUT/'protein_by_run.csv',index=False)
    t=d.groupby(['mode','route','fdr','target','tissue']).mean(numeric_only=True).groupby(['mode','route','fdr','target']).mean()
    t.to_csv(OUT/'protein_summary_mean_of_tissues.csv');return t

def matched_abundance(api):
    rows=[];pools={};bases={}
    for mode in ('within','cross'):
        for cell in cells(mode,'FASTA'):
            fdr=int(cell.name.split('_fdr')[-1]);acc=pd.read_parquet(cell/'accepted.parquet');res=pd.read_csv(cell/'results.csv')
            for m,x in acc.groupby('sample'):
                if (m,fdr) not in pools:
                    d=pd.concat([pd.read_parquet(p,columns=['Modified.Sequence','Q.Value',QTY]) for p in get_files_for_configured_method(m,fdr)])
                    d=d[d['Q.Value']<=fdr/100];d[QTY]=pd.to_numeric(d[QTY],errors='coerce')
                    pools[m,fdr]=d.groupby('Modified.Sequence').agg(q=('Q.Value','min'),qty=(QTY,lambda v:v[v>0].mean()))
                if m not in bases:bases[m]=qty_map(get_files_for_configured_method(m,1),.01)
                pool=pools[m,fdr];base=bases[m]
                truth=set(x[x.in_truth].Modified_Sequence)|set(api._load_ground_truth_peptides(m))
                beyond=pool[~pool.index.isin(set(api._load_baseline_peptides(m)))].sort_values('q',kind='stable')
                for t,y in x.groupby('target'):
                    added=y[y.from_model].Modified_Sequence;n=len(added)
                    q=beyond.iloc[:n];qfalse=int((~q.index.isin(truth)).sum())
                    qa=pool.qty.reindex(added).dropna()
                    rows.append(dict(mode=mode,tissue=cell.parent.name,sample=m,fdr=fdr,target=t,added=n,
                        ml_false=int((~y[y.from_model].in_truth).sum()),diann_false=qfalse,
                        diann_q_cutoff=float(q.q.iloc[-1]) if n else np.nan,
                        fold_lower=float(base.median()/qa.median()) if len(qa) else np.nan))
    d=pd.DataFrame(rows);d.to_csv(OUT/'matched_yield_abundance_by_run.csv',index=False)
    g=d.groupby(['mode','fdr','target','tissue']).agg(added=('added','mean'),n=('added','sum'),mlf=('ml_false','sum'),dnf=('diann_false','sum'),
        q=('diann_q_cutoff','median'),fold_lower=('fold_lower','mean'))
    g['ml_rdr']=100*g.mlf/g.n;g['diann_rdr']=100*g.dnf/g.n
    t=g[['added','ml_rdr','diann_rdr','q','fold_lower']].groupby(['mode','fdr','target']).mean()
    g.to_csv(OUT/'matched_yield_by_tissue.csv');t.to_csv(OUT/'matched_yield_abundance_summary.csv');return t

def importance():
    parts=[]
    for f in glob.glob(str(GRID/'decoy'/'*'/'FASTA'/'*'/'*_fdr*'/'importance.csv')):
        p=Path(f);parts.append(pd.read_csv(f).assign(mode=p.parts[-5],tissue=p.parts[-3],fdr=int(p.parent.name.split('_fdr')[-1]),unit=p.parent.name))
    d=pd.concat(parts,ignore_index=True)
    t=d.groupby(['mode','fdr','feature']).gain.mean().reset_index()
    t['rank']=t.groupby(['mode','fdr']).gain.rank(ascending=False,method='first').astype(int)
    t.sort_values(['mode','fdr','rank']).to_csv(OUT/'feature_importance_strict.csv',index=False);return t

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--parts',nargs='+',default=['quant','protein','matched','importance'])
    a=ap.parse_args();os.chdir(ROOT);OUT.mkdir(parents=True,exist_ok=True)
    api=PeptideValidatorAPI();files=discover_available_files_by_dataset()
    if 'quant' in a.parts:print(quant(api,files).round(3).to_string(),flush=True)
    if 'protein' in a.parts:print(protein(api,files).round(2).to_string(),flush=True)
    if 'matched' in a.parts:print(matched_abundance(api).round(2).to_string(),flush=True)
    if 'importance' in a.parts:print(importance().groupby(['mode','fdr']).head(8).to_string(),flush=True)

if __name__=='__main__':main()
