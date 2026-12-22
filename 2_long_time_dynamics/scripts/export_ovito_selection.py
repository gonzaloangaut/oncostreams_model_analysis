#!/usr/bin/env python3
"""Export only requested OVITO frames, without modifying source simulations."""
import argparse
import csv
from pathlib import Path
import tarfile

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('selection',type=Path)
p.add_argument('--root',type=Path,default=Path.home()/'state_diagram_longtime')
p.add_argument('--output',type=Path,default=Path.home()/'longtime_ovito_selection.tar.gz')
a=p.parse_args()
with a.selection.open(newline='') as f: rows=list(csv.DictReader(f))
assert rows,'Empty selection'
files={}
for r in rows:
    rho=float(r['rho']); k=float(r['kappa']); seed=int(r['seed']); step=int(r['step'])
    if rho not in (.94,.96,.98,1.) or k!=2.5 or not 0<=step<=1000000 or step%10000:
        raise ValueError(f'Invalid request: {r}')
    label=f'rho_{rho:.2f}'.replace('.','_')
    campaign='state_diagram_v1' if rho==.98 else 'state_diagram_v2'
    folder=a.root/campaign/label/'krep_2_50'/'ovito'
    found=[x for x in folder.glob(f'*_seed={seed}.*') if x.suffix[1:].isdigit() and int(x.suffix[1:])==step]
    if len(found)!=1:raise FileNotFoundError(f'Expected one frame for {rho}, {seed}, {step}: {found}')
    src=found[0]
    with src.open() as f:
        if int(f.readline().strip())!=1000:raise ValueError(f'Wrong cell count: {src}')
    dest=f'ovito/{label}/seed_{seed}/{src.name}'
    files[dest]=src
out=a.output;out.parent.mkdir(parents=True,exist_ok=True)
tmp=out.with_name(out.name+'.tmp')
with tarfile.open(tmp,'w:gz') as tar:
    for dest,src in sorted(files.items()):tar.add(src,arcname=dest,recursive=False)
tmp.replace(out)
print(f'Exported {len(files)} unique frames to {out} ({out.stat().st_size:,} bytes)')
