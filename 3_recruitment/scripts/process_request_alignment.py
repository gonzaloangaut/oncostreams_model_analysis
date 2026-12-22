#!/usr/bin/env python3
"""Optional request-time alignment diagnostic; one raw parent at a time."""
import argparse, json, os, sys
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.recruitment import discover_runs
from src.request_alignment import process_run
from process_local_geometry import write_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=Path(os.environ.get('RECRUITMENT_DATA',ROOT/'data'/'job_449903')))
    p.add_argument('--output',type=Path)
    p.add_argument('--runs-per-density',type=int)
    a=p.parse_args(); data=a.data.resolve(strict=True)
    if a.runs_per_density is not None and (a.output is None or a.runs_per_density<1):
        p.error('Smoke processing needs a separate --output and positive count')
    runs=discover_runs(data); assert not runs.duplicated(['rho','seed']).any()
    if a.runs_per_density is not None:runs=runs.groupby('rho').head(a.runs_per_density)
    out=(a.output or ROOT/'processed'/data.name/'request_alignment').resolve()
    out.mkdir(parents=True,exist_ok=True)
    cfg=dict(schema=1,data_root=str(data),runs=runs.drop(columns='path').to_dict('records'))
    config=out/'configuration.json'; marker=out/'_SUCCESS.json'
    if config.exists():
        if json.loads(config.read_text()) != cfg:raise RuntimeError('Different configuration; choose a new output')
    else:
        if any(out.iterdir()):raise RuntimeError('Unrecognized output directory')
        write_json(config,cfg)
    marker.unlink(missing_ok=True); reports=[]
    for run in runs.to_dict('records'):
        name=f"rho_{run['rho']:.2f}_seed_{run['seed']}"; path=out/f'{name}.parquet'
        if path.exists():
            n=len(pd.read_parquet(path,columns=['step']));print('SKIP',name,flush=True)
        else:
            x=process_run(run);n=len(x);tmp=path.with_suffix('.tmp');x.to_parquet(tmp,index=False);tmp.replace(path)
            print('PASS',name,n,flush=True)
        reports.append(dict(rho=run['rho'],seed=run['seed'],file=path.name,rows=n))
    write_json(marker,dict(**cfg,outputs=reports))

if __name__=='__main__':main()
