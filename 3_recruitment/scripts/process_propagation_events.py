#!/usr/bin/env python3
"""Complement notebook 05 using the exact geometry of subsequent births."""
import argparse,json,sys
from pathlib import Path
from time import perf_counter
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.recruitment import discover_runs
from src.propagation_events import process_run
from process_local_geometry import write_json

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=ROOT/'data'/'job_449903');p.add_argument('--source',type=Path);p.add_argument('--output',type=Path);p.add_argument('--runs-per-density',type=int)
    args=p.parse_args();data=args.data.resolve(strict=True)
    source=(args.source or ROOT/'processed'/data.name/'active_propagation').resolve()
    out=(args.output or ROOT/'processed'/data.name/'propagation_events').resolve()
    if args.runs_per_density is not None and (args.output is None or args.runs_per_density<1):p.error('smoke test requires positive count and separate output')
    manifest=json.loads((source/'_SUCCESS.json').read_text());assert manifest['data_root']==str(data)
    runs=discover_runs(data);lookup={(float(r['rho']),int(r['seed'])):r for r in runs.to_dict('records')}
    selected=manifest['outputs']
    if args.runs_per_density is not None:selected=pd.DataFrame(selected).groupby('rho').head(args.runs_per_density).to_dict('records')
    config=dict(schema=1,data_root=str(data),source=str(source),source_manifest=manifest,selected=selected)
    out.mkdir(parents=True,exist_ok=True);meta=out/'configuration.json';marker=out/'_SUCCESS.json'
    if meta.exists():assert json.loads(meta.read_text())==config,'Different configuration: use a new output directory'
    else:
        assert not any(out.iterdir()),'Unrecognized output directory';write_json(meta,config)
    marker.unlink(missing_ok=True);reports=[]
    for r in selected:
        key=(float(r['rho']),int(r['seed']));name=f'rho_{key[0]:.2f}_seed_{key[1]}';path=out/f'{name}_links.parquet';report=out/f'{name}.json'
        if path.exists() and report.exists():rep=json.loads(report.read_text());print('SKIP',name,flush=True)
        else:
            t=perf_counter();a=pd.read_parquet(source/r['anchors']);d=pd.read_parquet(source/r['neighbors']);table=process_run(lookup[key],a,d)
            tmp=path.with_suffix('.tmp');table.to_parquet(tmp,index=False);tmp.replace(path)
            rep=dict(rho=key[0],seed=key[1],links=path.name,rows=len(table),seconds=perf_counter()-t);write_json(report,rep);print('PASS',rep,flush=True)
        reports.append(rep)
    write_json(marker,dict(**config,outputs=reports))
if __name__=='__main__':main()
