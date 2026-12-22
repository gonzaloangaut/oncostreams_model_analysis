#!/usr/bin/env python3
"""Process one parent at a time. Reuse completed per-parent Parquets on restart."""
import argparse
import json
from pathlib import Path
import sys
from time import perf_counter
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.recruitment import discover_runs
from src.local_geometry import process_run


def write_json(path,value):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=ROOT/'data'/'job_449903')
    p.add_argument('--output',type=Path)
    p.add_argument('--controls-per-run',type=int,default=5000)
    p.add_argument('--sampling-seed',type=int,default=20261214)
    p.add_argument('--runs-per-density',type=int,help='Smoke test; use a separate output directory')
    a=p.parse_args();data=a.data.resolve(strict=True)
    if a.controls_per_run<1 or (a.runs_per_density is not None and a.runs_per_density<1):p.error('positive sample sizes required')
    if a.runs_per_density is not None and a.output is None:p.error('smoke test requires --output')
    validated=ROOT/'processed'/data.name/'_SUCCESS.json'
    if not validated.is_file():raise RuntimeError('Run 00_data_validation first')
    validation=json.loads(validated.read_text())
    assert validation['data_root']==str(data)
    runs=discover_runs(data)
    assert not runs.duplicated(['rho','seed']).any()
    assert len(runs)==validation['n_runs']
    if a.runs_per_density is not None:runs=runs.groupby('rho',sort=True).head(a.runs_per_density)
    out=(a.output or ROOT/'processed'/data.name/'local_geometry').resolve();out.mkdir(parents=True,exist_ok=True)
    config=dict(schema=1,data_root=str(data),controls=a.controls_per_run,sampling_seed=a.sampling_seed,
                runs=runs.drop(columns='path').to_dict('records'))
    meta=out/'configuration.json'
    if meta.exists():
        if json.loads(meta.read_text())!=config:raise RuntimeError('Different processing configuration: use a new --output')
    else:
        if any(out.iterdir()):raise RuntimeError('Nonempty unrecognized output directory')
        write_json(meta,config)
    marker=out/'_SUCCESS.json'
    marker.unlink(missing_ok=True)
    results=[]
    for run in runs.to_dict('records'):
        name=f"rho_{run['rho']:.2f}_seed_{run['seed']}"
        path=out/f'{name}.parquet';report=out/f'{name}.json'
        if path.is_file() and report.is_file():
            row=json.loads(report.read_text());print('SKIP',name,flush=True)
        else:
            t=perf_counter();table,row=process_run(run,a.controls_per_run,a.sampling_seed)
            tmp=path.with_suffix('.tmp');table.to_parquet(tmp,index=False);tmp.replace(path)
            row.update(rho=run['rho'],seed=run['seed'],file=path.name,rows=len(table),seconds=perf_counter()-t)
            write_json(report,row);print('PASS',row,flush=True)
        results.append(row)
    write_json(marker,dict(**config,outputs=results));print('Saved',out,flush=True)


if __name__=='__main__':main()
