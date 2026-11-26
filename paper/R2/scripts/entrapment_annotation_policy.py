"""Exclude ambiguous run-peptide annotations from the entrapment estimand.

Shared target/entrapment peptides cannot identify their population of origin.
Persist them as exclusions; never assign them to either numerator population.
"""
import pandas as pd

def separate_ambiguous(frame):
    required=['sample','Modified.Sequence','Protein.Ids']
    missing=set(required)-set(frame)
    if missing:
        raise ValueError(f'Missing annotation columns: {missing}')
    marks=frame[required].copy()
    def populations(value):
        if not isinstance(value,str) or not value.strip():
            raise ValueError('Missing target/entrapment annotation')
        parts=[p.strip() for p in value.replace(',',';').split(';') if p.strip()]
        if not parts:
            raise ValueError('Empty target/entrapment annotation')
        return frozenset(p.startswith('ENTRAP_') for p in parts)
    marks['populations']=marks['Protein.Ids'].map(populations)
    grouped=marks.groupby(['sample','Modified.Sequence'],sort=True)['populations'].agg(lambda s:frozenset().union(*s))
    bad=grouped[grouped.map(len)>1].index
    index=pd.MultiIndex.from_frame(frame[['sample','Modified.Sequence']])
    excluded=frame.loc[index.isin(bad),required].drop_duplicates().copy()
    excluded['reason']='shared_target_entrapment_annotation'
    return frame.loc[~index.isin(bad)].copy(),excluded
