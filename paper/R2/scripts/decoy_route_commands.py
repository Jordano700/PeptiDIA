"""Emit DIA-NN commands that repeat the MBR and empirical-library searches with --report-decoys.

Each command is the recorded one (MBR: first line of report.log.txt; LIBRARY:
PLAN.json test searches at FDR20/50) with only --out redirected and
--report-decoys added. Output: one shell line per search, "<target parquet>\t<cmd>".
"""
import json, shlex, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];R=ROOT/'results/revision'
TISSUES=['Coeur','Artere','Gras','Foie','Ileon','Colon']

def redirect(cmd,out):
    c=list(cmd);i=c.index('--out');c[i+1]=str(out);c.append('--report-decoys');return c

def mbr():
    for t in TISSUES:
        for n in (20,50):
            log=R/f'mbr_{t}/B{n}_mbr_fdr{n}/report.log.txt'
            line=next(l for l in log.read_text().splitlines() if 'diann-linux' in l)
            out=R/f'decoy_mbr_{t}/B{n}/report.tsv'
            yield out.with_suffix('.parquet'),redirect(shlex.split(line),out)

def library():
    for u in json.loads((R/'nested_library_plan/PLAN.json').read_text())['units']:
        for s in u['searches']:
            if s['role']=='test' and s['fdr'] in (20,50):
                out=R/f"decoy_library/{u['held_donor']}/{s['run']}_fdr{s['fdr']}/report.tsv"
                yield out.with_suffix('.parquet'),redirect(s['command'],out)

if __name__=='__main__':
    for target,cmd in {'mbr':mbr,'library':library}[sys.argv[1]]():
        print(f'{target}\t{shlex.join(cmd)}')
