#!/usr/bin/env python3
"""Validate V1/V2/V3 and construct reproducible combined Parquet data.

The source data remain untouched. All snapshots are preserved. Optional
mechanical datasets may have fewer campaigns; coverage is reported explicitly.
"""
from pathlib import Path
import json,sys
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.state_diagram import (DATASETS,CAMPAIGN_POINTS,ALL_POINTS,
                               RUN,POINT,SEEDS_PER_POINT,T_FINAL)

REQUIRED=set(DATASETS)  # All five data families are present after V3 processing.

root=Path(__file__).resolve().parents[1]
base=root/'processed'/'campaigns';out=root/'processed'/'combined'
out.mkdir(parents=True,exist_ok=True)
report={}
for name,relative in DATASETS.items():
    parts=[];coverage={}
    for campaign,expected in CAMPAIGN_POINTS.items():
        path=base/campaign/relative
        if not path.is_file():
            if name in REQUIRED:raise FileNotFoundError(f'Required dataset missing: {path}')
            print('OPTIONAL missing:',path);continue
        df=pd.read_parquet(path)
        missing=set(RUN)-set(df.columns)
        if missing:raise ValueError(f'{path}: missing columns {missing}')
        df['rho']=df['rho'].round(6);df['kappa']=df['kappa'].round(6)
        counts=df.groupby(POINT)['seed'].nunique()
        observed=set(counts.index.to_list())
        if observed!=expected or not counts.eq(SEEDS_PER_POINT).all():
            raise ValueError(f'{path}: wrong points/seeds; missing={expected-observed}; extra={observed-expected}')
        if name in ('order_parameters','motion'):
            if 'time' not in df:raise ValueError(f'Missing time: {path}')
            if df.duplicated(RUN+['time']).any():raise ValueError(f'Duplicated snapshots: {path}')
            n=df.groupby(RUN)['time'].nunique()
            if len(n)!=len(expected)*SEEDS_PER_POINT or not n.eq(101).all():
                raise ValueError(f'{path}: each run must have 101 snapshots')
            end=df.groupby(RUN)['time'].agg(['min','max'])
            if not (np.isclose(end['min'],0).all() and np.isclose(end['max'],T_FINAL).all()):
                raise ValueError(f'{path}: wrong temporal endpoints')
        if name=='clusters':
            k=RUN+['time','phenotype','alignment','range_factor']
            if df.duplicated(k).any():raise ValueError(f'Duplicated graph snapshots: {path}')
            pol=df.loc[df['phenotype'].eq('elongated')&df['alignment'].eq('polar') & np.isclose(df['range_factor'],1)]
            pol_counts=pol.groupby(RUN).size()
            if len(pol_counts)!=len(expected)*SEEDS_PER_POINT or not pol_counts.eq(21).all():
                raise ValueError(f'{path}: each run must have 21 elongated polar graph snapshots')
        if name in ('deformation','overlap'):
            if df.duplicated(RUN+['time_end']).any():
                raise ValueError(f'{path}: duplicated event intervals')
            expected_per_run = 40 if name=='deformation' else 20
            sizes=df.groupby(RUN).size()
            if len(sizes)!=len(expected)*SEEDS_PER_POINT or not sizes.eq(expected_per_run).all():
                raise ValueError(f'{path}: expected {expected_per_run} event intervals per run')
            ends=df.groupby(RUN)['time_end'].max()
            if not np.isclose(ends,T_FINAL).all():
                raise ValueError(f'{path}: event intervals do not reach t={T_FINAL}')
        coverage[campaign]={'points':len(observed),'runs':len(counts)*64,'rows':len(df)}
        # Preserve native columns; source traceability is stored in a separate manifest.
        parts.append(df)
    if not parts:continue
    combined=pd.concat(parts,ignore_index=True,sort=False)
    if name in ('order_parameters','motion') and len(combined)!=5632*101:
        raise ValueError(f'{name}: expected 568832 rows, got {len(combined)}')
    if name in REQUIRED:
        observed=set(combined.groupby(POINT).size().index.to_list())
        if observed!=ALL_POINTS:raise ValueError(f'{name}: combined grid does not have 88 points')
    path=out/f'{name}.parquet';combined.to_parquet(path,index=False)
    report[name]={'rows':len(combined),'coverage':coverage,'path':str(path.relative_to(root))}
    print('PASS',name,'rows=',f'{len(combined):,}','campaigns=',list(coverage))
if set(report)!=REQUIRED:raise RuntimeError(f'Missing data families: {REQUIRED-set(report)}')
(root/'processed'/'combined'/'build_manifest.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print('PASS: 88 parameter points, 5632 runs, combined datasets saved.')
