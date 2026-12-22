#!/usr/bin/env python3
"""One-parent-at-a-time polar balance and sampled prospective risk windows."""
import argparse,json,sys
from pathlib import Path
from time import perf_counter
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.recruitment import discover_runs
from src.dynamic_selection import process_run
from process_local_geometry import write_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=ROOT/'data'/'job_449903')
    p.add_argument('--output',type=Path)
    p.add_argument('--stride',type=int,default=100,help='Landmark spacing and prospective window in steps')
    p.add_argument('--runs-per-density',type=int)
    a=p.parse_args();data=a.data.resolve(strict=True)
    if a.stride<1 or (a.runs_per_density is not None and a.runs_per_density<1):p.error('Positive stride and run counts required')
    if a.runs_per_density is not None and a.output is None:p.error('Smoke test requires separate --output')
    validated=json.loads((ROOT/'processed'/data.name/'_SUCCESS.json').read_text())
    assert validated['data_root']==str(data)
    runs=discover_runs(data);assert not runs.duplicated(['rho','seed']).any() and len(runs)==validated['n_runs']
    if a.runs_per_density is not None:runs=runs.groupby('rho',sort=True).head(a.runs_per_density)
    out=(a.output or ROOT/'processed'/data.name/'dynamic_selection').resolve();out.mkdir(parents=True,exist_ok=True)
    cfg=dict(schema=1,data_root=str(data),stride=a.stride,runs=runs.drop(columns='path').to_dict('records'))
    meta=out/'configuration.json';marker=out/'_SUCCESS.json'
    if meta.exists():
        if json.loads(meta.read_text())!=cfg:raise RuntimeError('Different configuration: use a new --output')
    else:
        if any(out.iterdir()):raise RuntimeError('Nonempty unrecognized output directory')
        write_json(meta,cfg)
    marker.unlink(missing_ok=True);reports=[]
    for run in runs.to_dict('records'):
        name=f"rho_{run['rho']:.2f}_seed_{run['seed']}"
        paths=[out/f'{name}_{suffix}.parquet' for suffix in ('budget','landmarks')];report=out/f'{name}.json'
        if all(x.is_file() for x in paths+[report]):
            row=json.loads(report.read_text());print('SKIP',name,flush=True)
        else:
            t=perf_counter();b,l=process_run(run,a.stride)
            for path,table in zip(paths,(b,l)):
                tmp=path.with_suffix('.tmp');table.to_parquet(tmp,index=False);tmp.replace(path)
            row=dict(rho=run['rho'],seed=run['seed'],budget=paths[0].name,landmarks=paths[1].name,
                     n_budget=len(b),n_landmarks=len(l),seconds=perf_counter()-t)
            write_json(report,row);print('PASS',row,flush=True)
        reports.append(row)
    write_json(marker,dict(**cfg,outputs=reports));print('Saved',out,flush=True)


if __name__=='__main__':main()
