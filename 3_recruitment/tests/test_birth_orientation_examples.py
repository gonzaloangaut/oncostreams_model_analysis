"""Unit tests for the optional visualization; the data here are synthetic."""
import unittest
import tempfile
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.birth_orientation_examples import select_examples, reconstruct, draw_case


class BirthExamplesTest(unittest.TestCase):
    def test_select_single_parent_and_density(self):
        rows=[]
        # Exact large IDs must survive the merge and selection.
        seeds=[873456432950595, 873456432950596]
        for seed in seeds:
            for i,(label,angle) in enumerate([('Aligned',20),('Oblique',90),('Opposed',160)]):
                rows.append(dict(rho=.94,seed=seed,step=200100+i,cell_id=i,nearest_E=7,
                                 distance_E=2.,winner_cos_observed=np.cos(np.radians(angle)),birth_alignment=label))
        data=pd.DataFrame(rows)
        runs=pd.DataFrame(dict(rho=[.94]*2,seed=seeds,start=[200000]*2,end=[210000]*2))
        chosen=select_examples(data,runs)
        self.assertEqual(chosen.birth_alignment.tolist(),['Aligned','Oblique','Opposed'])
        self.assertEqual(chosen.seed.tolist(),[seeds[0]]*3)
        self.assertTrue(select_examples(data,runs.iloc[:0]).empty)

    def test_reconstruct_periodic_and_plot(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); folder=root/'binary_pos_ar'/'run';folder.mkdir(parents=True)
            # Nearest elongated neighbour across the periodic boundary.
            pos=np.array([[.2,5.,0.],[9.2,5.,0.],[4.,4.,0.]])
            phi=np.array([0.,0.,.3]); ar=np.array([1.,2.7,1.])
            np.savez(folder/'frames_000.npz',tic=np.array([200000]),positions=pos[None],phi=phi[None],aspect_ratio=ar[None],side=10.,cell_area=np.pi)
            dt=np.dtype([('step','i8'),('sweep_rank','i4'),('cell_id','i4'),('event_type','i4'),('position_before','f8',(3,)),('position_after','f8',(3,)),('phi_before','f8'),('phi_after','f8'),('ar_before','f8'),('ar_after','f8')])
            ev=np.zeros(1,dtype=dt);ev['step']=200001;ev['sweep_rank']=1;ev['cell_id']=0;ev['event_type']=1
            ev['position_before'][0]=pos[0];ev['position_after'][0]=pos[0]+[0.,np.sqrt(2.7)-1,0.]
            ev['phi_before']=0;ev['phi_after']=np.pi/2;ev['ar_before']=1.;ev['ar_after']=2.7
            ex=SimpleNamespace(step=200001,sweep_rank=1,cell_id=0,nearest_E=1,distance_E=1.,winner_cos_observed=0.,rho=.94,birth_alignment='Oblique')
            before,after,side,r0=reconstruct(SimpleNamespace(path=root),ex,ev,(10.,np.pi))
            self.assertEqual(after[2][0],2.7);self.assertEqual(before[2][0],1.)
            figure,ax=plt.subplots();draw_case(ax,before,after,side,r0,ex);figure.canvas.draw();plt.close(figure)
            self.assertIn('90.0',ax.get_title())
            ex.winner_cos_observed=1.
            with self.assertRaises(AssertionError):reconstruct(SimpleNamespace(path=root),ex,ev,(10.,np.pi))


if __name__ == '__main__':
    unittest.main()
