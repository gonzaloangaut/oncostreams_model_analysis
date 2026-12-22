#!/usr/bin/env python3
"""Extend notebook 04 using the existing landmark output; resumable per run."""
import argparse,json,sys
from pathlib import Path
from time import perf_counter
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.recruitment import discover_runs
from src.selection_mechanisms import process_run
from process_local_geometry import write_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=ROOT/'data'/'job_449903')
    p.add_argument('--selection',type=Path)
    p.add_argument('--output',type=Path)
    p.add_argument('--runs-per-density',type=int)
    a=p.parse_args();data=a.data.resolve(strict=True)
    if a.runs_per_density is not None and (a.runs_per_density<1 or a.output is None):p.error('Positive smoke count and separate --output required')
    selection=(a.selection or ROOT/'processed'/data.name/'dynamic_selection').resolve()
    previous=json.loads((selection/'_SUCCESS.json').read_text());assert previous['data_root']==str(data)
    stride=int(previous['stride']);assert stride>0
    reports={(float(x['rho']),int(x['seed'])):x for x in previous['outputs']}
    runs=discover_runs(data);assert not runs.duplicated(['rho','seed']).any()
    runs=runs[[ (r,s) in reports for r,s in zip(runs.rho,runs.seed) ]]
    assert len(runs)==len(reports)
    if a.runs_per_density is not None:runs=runs.groupby('rho',sort=True).head(a.runs_per_density)
    out=(a.output or ROOT/'processed'/data.name/'selection_mechanisms').resolve();out.mkdir(parents=True,exist_ok=True)
    cfg=dict(schema=1,data_root=str(data),selection_root=str(selection),stride=stride,
             runs=runs.drop(columns='path').to_dict('records'))
    meta=out/'configuration.json';marker=out/'_SUCCESS.json'
    if meta.exists():
        if json.loads(meta.read_text())!=cfg:raise RuntimeError('Different configuration: use a new --output')
    else:
        if any(out.iterdir()):raise RuntimeError('Nonempty unrecognized output directory')
        write_json(meta,cfg)
    marker.unlink(missing_ok=True);done=[]
    for run in runs.to_dict('records'):
        name=f"rho_{run['rho']:.2f}_seed_{run['seed']}";report=out/f'{name}.json'
        suffixes=('removals','windows','episodes');paths=[out/f'{name}_{s}.parquet' for s in suffixes]
        if all(x.is_file() for x in paths+[report]):
            row=json.loads(report.read_text());print('SKIP',name,flush=True)
        else:
            t=perf_counter();old=reports[(run['rho'],run['seed'])]
            l=pd.read_parquet(selection/old['landmarks']);assert len(l)==old['n_landmarks']
            tables=process_run(run,l,stride)
            for path,table in zip(paths,tables):
                tmp=path.with_suffix('.tmp');table.to_parquet(tmp,index=False);tmp.replace(path)
            row=dict(rho=run['rho'],seed=run['seed'],seconds=perf_counter()-t)
            for s,path,table in zip(suffixes,paths,tables):row[s]=path.name;row['n_'+s]=len(table)
            write_json(report,row);print('PASS',row,flush=True)
        done.append(row)
    write_json(marker,dict(**cfg,outputs=done));print('Saved',out,flush=True)


if __name__=='__main__':main()
