import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.active_propagation import displacement_path, sample_births, measure_birth

DTYPE=[('step','i8'),('event_type','i4'),('sweep_rank','i4'),('cell_id','i4'),('position_before','f8',(3,)),('position_after','f8',(3,)),('phi_before','f8'),('phi_after','f8'),('ar_before','f8'),('ar_after','f8')]


def test_periodic_displacement_excludes_birth_jump():
    np.testing.assert_allclose(displacement_path([19.8,0],np.array([[.1,0],[.4,0],[.2,0]]),20),[[.3,0],[.6,0],[.4,0]])
    assert displacement_path([0.,0.],np.empty((0,2)),20).shape==(0,2)


def test_cohort_censoring_and_sampling():
    ev=np.zeros(4,dtype=DTYPE);ev['step']=[1,1001,1002,1];ev['event_type']=[1,1,1,3]
    sampled,n=sample_births(ev,2000,100,42)
    assert n==2 and sampled['step'].tolist()==[1,1001]
    assert len(sample_births(ev,2000,1,42)[0])==1


def test_birth_rank_first_episode_and_frozen_position():
    # The focal moves after birth, contracts at k=3 and reactivates at k=4.
    # Neighbor 2 activates later in the very same sweep, then contracts.
    ev=np.array([(1,1,0,0,[.2,0,0],[.8,0,0],0,0,1,2.7),
                 (1,1,2,2,[2,0,0],[2.6,0,0],0,0,1,2.7),
                 (2,3,2,2,[2.6,0,0],[2.6,0,0],0,0,2.7,1),
                 (3,3,0,0,[1.2,0,0],[1.2,0,0],0,0,2.7,1),
                 (4,1,0,0,[1.2,0,0],[1.8,0,0],0,0,1,2.7)],dtype=DTYPE)
    pos=np.tile(np.array([[.2,0,0],[19.8,0,0],[2.,0,0],[9.,0,0]])[None],(1001,1,1))
    pos[1,0,0]=1.;pos[2:,0,0]=1.2;pos[4:,0,0]=1.8;pos[1:,2,0]=2.6
    ar=np.ones((1001,4));ar[1:3,0]=2.7;ar[4:,0]=2.7;ar[1,2]=2.7
    phi=np.zeros_like(ar)
    class EO:
        RANGE=3.3;SHIFT=.64
        @staticmethod
        def trial(dr,a,b,phi):
            # A stub that responds to focal translation; not a physics test.
            return (float(np.sum(np.abs(dr[:,0])))/100,0,0,0)
    obs,meta=measure_birth(ev[0],dict(positions=pos,phi=phi,aspect_ratio=ar),ev,0,1000,(20,np.pi),EO)
    d=pd.DataFrame(obs);rear=d[d.neighbor_id==1].set_index('lag_steps');front=d[d.neighbor_id==2].set_index('lag_steps')
    assert meta['n_neighbors']==2 and meta['focal_death_lag']==3
    assert rear.loc[0,'sector']=='rear' and rear.loc[1,'focal_alive']
    assert np.isclose(rear.loc[1,'advance'],.2)
    assert np.isclose(rear.loc[1,'relative_advance'],.2)
    assert rear.loc[1,'q']!=rear.loc[1,'q_frozen']
    assert not rear.loc[10,'focal_alive'] and np.isnan(rear.loc[10,'q_frozen'])
    assert np.isfinite(rear.loc[10,'q']) and np.isnan(rear.loc[10,'advance'])
    assert front.loc[0,'at_risk'] and not front.loc[1,'at_risk'] and not front.loc[10,'at_risk']
    assert front.loc[1,'neighbor_birth_lag']==1 and np.isnan(front.loc[10,'q'])
    assert np.isclose(front.loc[1,'neighbor_birth_cos'],1)
