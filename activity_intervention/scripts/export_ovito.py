#!/usr/bin/env python3
"""Convert selected paired frames to extended XYZ, no OVITO dependency."""
import argparse
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser(description=__doc__);p.add_argument('processed',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
for src in sorted((a.processed/'visual').glob('*.npz')):
    with np.load(src) as z, (a.out/(src.stem+'.xyz')).open('w') as f:
        L=float(z['side']);r0=np.sqrt(float(z['cell_area'])/np.pi);ids=z['cell_id'];dt=float(z['delta_t']);steps=z['tic']
        for step,pos,phi,ar in zip(steps,z['positions'],z['phi'],z['aspect_ratio']):
            # OVITO quaternion order x,y,z,w. Semiaxes are lengths, not diameters.
            f.write(f'{len(ids)}\nLattice="{L} 0 0 0 {L} 0 0 0 {L}" pbc="T T F" Properties=id:I:1:pos:R:3:AspectRatio:R:1:Phi:R:1:AsphericalShape:R:3:Orientation:R:4 Time={(step-steps[0])*dt:.8g}\n')
            shape=np.column_stack([r0*np.sqrt(ar),r0/np.sqrt(ar),np.full(len(ar),r0)])
            quat=np.column_stack([np.zeros(len(ar)),np.zeros(len(ar)),np.sin(phi/2),np.cos(phi/2)])
            np.savetxt(f,np.column_stack([ids,pos,ar,phi,shape,quat]),fmt=['%d']+['%.10g']*12)
    print(src.stem,flush=True)
