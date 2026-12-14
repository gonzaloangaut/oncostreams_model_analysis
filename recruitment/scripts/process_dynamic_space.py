#!/usr/bin/env python3
"""Event-triggered space generation, using the local-geometry case/control data."""
import argparse
import json
from pathlib import Path
import sys
from time import perf_counter
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.recruitment import discover_runs
from src.dynamic_space import process_run, LAGS, RADIUS
from process_local_geometry import write_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=ROOT/'data'/'job_449903')
    p.add_argument('--geometry',type=Path)
    p.add_argument('--output',type=Path)
    p.add_argument('--instant-per-run',type=int,default=100)
    p.add_argument('--pairs-per-run',type=int,default=24)
    p.add_argument('--sampling-seed',type=int,default=20261215)
    p.add_argument('--runs-per-density',type=int)
    a=p.parse_args();data=a.data.resolve(strict=True)
    if min(a.instant_per_run,a.pairs_per_run)<1 or (a.runs_per_density is not None and a.runs_per_density<1):p.error('positive sample sizes required')
    if a.runs_per_density is not None and a.output is None:p.error('smoke test requires separate --output')
    geometry=(a.geometry or ROOT/'processed'/data.name/'local_geometry').resolve()
    manifest=json.loads((geometry/'_SUCCESS.json').read_text())
    assert manifest['data_root']==str(data)
    runs=discover_runs(data)
    assert not runs.duplicated(['rho','seed']).any()
    lookup={(float(x['rho']),int(x['seed'])):x for x in manifest['outputs']}
    assert set(lookup)==set(zip(runs.rho,runs.seed))
    if a.runs_per_density is not None:runs=runs.groupby('rho',sort=True).head(a.runs_per_density)
    out=(a.output or ROOT/'processed'/data.name/'dynamic_space').resolve();out.mkdir(parents=True,exist_ok=True)
    config=dict(schema=1,data_root=str(data),geometry=str(geometry),geometry_config=manifest,
                instant_per_run=a.instant_per_run,pairs_per_run=a.pairs_per_run,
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
            t=perf_counter();entry=lookup[(run['rho'],run['seed'])]
            calls=pd.read_parquet(geometry/entry['file'])
            assert len(calls)==entry['rows'] and int(calls.success.sum())==entry['n_success']
            obs,anchors=process_run(run,calls,a.pairs_per_run,a.sampling_seed,a.instant_per_run)
            for path,table in zip(paths,(obs,anchors)):
                tmp=path.with_suffix('.tmp');table.to_parquet(tmp,index=False);tmp.replace(path)
            row=dict(rho=run['rho'],seed=run['seed'],neighbors=paths[0].name,anchors=paths[1].name,
                     rows=len(obs),n_instant=int((anchors.group=='instant').sum()),
                     n_pairs=int(((anchors.group=='matched')&(anchors.arm=='birth')).sum()),seconds=perf_counter()-t)
            write_json(report,row);print('PASS',row,flush=True)
        reports.append(row)
    write_json(marker,dict(**config,outputs=reports));print('Saved',out,flush=True)


if __name__=='__main__':main()
