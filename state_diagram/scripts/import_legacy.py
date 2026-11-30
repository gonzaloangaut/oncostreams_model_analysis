#!/usr/bin/env python3
"""Import already-processed campaign files without modifying legacy data.

By default creates hard links (no extra storage) to immutable Parquet inputs.
Hard links survive renaming the old folder; do NOT edit imported Parquets in place.
Fallback is a byte-for-byte copy if a link cannot be created.
"""
from pathlib import Path
import argparse,os,shutil,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.state_diagram import DATASETS

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--old',type=Path,required=True,help='Path to the original state_diagram folder')
parser.add_argument('--new',type=Path,default=Path(__file__).resolve().parents[1])
parser.add_argument('--copy',action='store_true',help='Always copy (instead of hard-linking when possible)')
args=parser.parse_args()
old=args.old.expanduser().resolve();new=args.new.expanduser().resolve()
if old==new or not (old/'processed').is_dir():raise ValueError(f'Wrong original directory: {old}')

def transfer(source,target):
    if not source.is_file():return False
    target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():
        if target.stat().st_size!=source.stat().st_size:
            raise FileExistsError(f'Existing destination with different size: {target}')
        return True
    if not args.copy:
        try:os.link(source,target);return True
        except OSError:pass
    shutil.copy2(source,target);return True

n=0
for name,base in [('v1',old/'processed'),('v2',old/'processed'/'v2'),('v3',old/'processed'/'v3')]:
    for key,relative in DATASETS.items():
        src=base/relative
        dst=new/'processed'/'campaigns'/name/relative
        if transfer(src,dst):
            n+=1;print(f'{name:<3} {key:<18} OK')
        else:print(f'{name:<3} {key:<18} NOT LOCAL (optional if not one of order/motion/clusters)')
for directory in ('ovito_atlas_88','ovito_round_order'):
    src=old/'processed'/directory
    if src.is_dir():
        for f in src.rglob('*'):
            if f.is_file() and transfer(f,new/'processed'/directory/f.relative_to(src)):
                n+=1
for filename in ('ovito_atlas_88_selection.csv','ovito_round_order_selection.csv','round_hexatic_metrics_r0_98_k2_50.csv'):
    if transfer(old/'processed'/filename,new/'processed'/filename):n+=1
if transfer(old/'circular_colormap.png',new/'circular_colormap.png'):n+=1
print('Imported files:',n)
print('Next: python scripts/build_combined.py')
