#!/usr/bin/env python3
"""Active motion and propagation from complete microscopic trajectories."""
import argparse
import json
from pathlib import Path
import sys
from time import perf_counter
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.recruitment import discover_runs
from src.active_propagation import process_run, LAGS, RADIUS
from process_local_geometry import write_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=ROOT/'data'/'job_449903')
    p.add_argument('--output',type=Path)
    p.add_argument('--births-per-run',type=int,default=100)
    p.add_argument('--sampling-seed',type=int,default=20261216)
    p.add_argument('--runs-per-density',type=int)
    a=p.parse_args();data=a.data.resolve(strict=True)
    if a.births_per_run<1 or (a.runs_per_density is not None and a.runs_per_density<1):p.error('positive sample sizes required')
    if a.runs_per_density is not None and a.output is None:p.error('smoke test requires separate --output')
    validation=json.loads((ROOT/'processed'/data.name/'_SUCCESS.json').read_text())
    assert validation['data_root']==str(data)
    runs=discover_runs(data)
    assert not runs.duplicated(['rho','seed']).any() and len(runs)==validation['n_runs']
    if a.runs_per_density is not None:runs=runs.groupby('rho',sort=True).head(a.runs_per_density)
    out=(a.output or ROOT/'processed'/data.name/'active_propagation').resolve();out.mkdir(parents=True,exist_ok=True)
    config=dict(schema=1,data_root=str(data),births_per_run=a.births_per_run,
                sampling_seed=a.sampling_seed,lags=list(LAGS),radius=RADIUS,
                runs=runs.drop(columns='path').to_dict('records'))
    meta=out/'configuration.json';marker=out/'_SUCCESS.json'
    if meta.exists():
        if json.loads(meta.read_text())!=config:raise RuntimeError('Different configuration: use a new --output')
    else:
        if any(out.iterdir()):raise RuntimeError('Nonempty unrecognized output directory')
        write_json(meta,config)
    marker.unlink(missing_ok=True);reports=[]
    for run in runs.to_dict('records'):
        name=f"rho_{run['rho']:.2f}_seed_{run['seed']}"
        paths=[out/f'{name}_{suffix}.parquet' for suffix in ('neighbors','anchors')];report=out/f'{name}.json'
        if all(x.is_file() for x in paths+[report]):
            row=json.loads(report.read_text());print('SKIP',name,flush=True)
        else:
            t=perf_counter()
            obs,anchors,n_eligible=process_run(run,a.births_per_run,a.sampling_seed)
            for path,table in zip(paths,(obs,anchors)):
                tmp=path.with_suffix('.tmp');table.to_parquet(tmp,index=False);tmp.replace(path)
            row=dict(rho=run['rho'],seed=run['seed'],neighbors=paths[0].name,anchors=paths[1].name,
                     rows=len(obs),n_births=len(anchors),n_eligible=n_eligible,seconds=perf_counter()-t)
            write_json(report,row);print('PASS',row,flush=True)
        reports.append(row)
    write_json(marker,dict(**config,outputs=reports));print('Saved',out,flush=True)


if __name__=='__main__':main()
