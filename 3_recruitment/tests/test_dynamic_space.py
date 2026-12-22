"""Synthetic chronology, periodicity, sampling and opportunity accounting."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.dynamic_space import select_anchors, sweep_states, measure_anchor, relative


def test_matching():
    rows=pd.DataFrame(dict(step=[200010,200011,200012,200013,209999],cell_id=[1,2,3,4,5],
        sweep_rank=[1,2,3,4,5],q=[.01,.012,0,.011,.01],f_E_4=[.5]*5,n_neighbors_4=[8]*5,
        f_E_global=[.5]*5,distance_E=[2.]*5,nearest_polar_size=[1]*5,success=[True,False,False,True,True]))
    anchors=select_anchors(rows,210000,10,42)
    assert len([x for x in anchors if x['group']=='instant'])==3
    matched=[x for x in anchors if x['group']=='matched']
    assert len(matched)==2 and {x['arm'] for x in matched}=={'birth','control'}
    assert [x for x in matched if x['arm']=='control'][0]['cell_id']==2
    assert select_anchors(rows,210000,10,42)==anchors
    assert select_anchors(rows.iloc[:0],210000,10,42)==[]


def test_exact_focal_and_other_event():
    dtype=[('step','i8'),('event_type','i4'),('sweep_rank','i4'),('cell_id','i4'),('position_before','f8',(3,)),
           ('position_after','f8',(3,)),('phi_before','f8'),('phi_after','f8'),('ar_before','f8'),('ar_after','f8')]
    pos=np.array([[.2,0,0],[19.8,0,0],[2.,0,0],[8.,0,0]])
    phi=np.zeros(4);ar=np.ones(4)
    events=np.array([(11,1,0,0,[.2,0,0],[.8,0,0],0,0,1,2.7),
                     (11,1,2,2,[2.,0,0],[2.6,0,0],0,0,1,2.7)],dtype=dtype)
    before,after,sweep,_=sweep_states(pos,phi,ar,events,0)
    assert before[2].tolist()==[1,1,1,1] and after[2].tolist()==[2.7,1,1,1]
    assert sweep[2].tolist()==[2.7,1,2.7,1]
    np.testing.assert_allclose(relative(pos[1,:2],pos[0,:2],20),[-.4,0])
    class EO:
        RANGE=3.3;SHIFT=.64
        @staticmethod
        def trial(dr,a,b,phi):return (.01+.01*np.count_nonzero(a>1),0,0,0)
    anchor=dict(step=11,cell_id=0,sweep_rank=0,q=.01,group='instant',arm='birth',pair=-1)
    frames=dict(positions=pos[None],phi=phi[None],aspect_ratio=ar[None])
    obs,meta=measure_anchor(anchor,frames,events,(20,np.pi),10,11,EO)
    t=pd.DataFrame(obs)
    assert meta['n_neighbors']==2
    assert t.loc[t.phase=='after_focal','at_risk'].all()
    assert t.loc[(t.phase=='after_sweep')&(t.neighbor_id==2),'first_birth'].item()
    assert np.isnan(t.loc[(t.phase=='after_sweep')&(t.neighbor_id==2),'q'].item())
    assert t.loc[(t.phase=='before')&(t.neighbor_id==1),'sector'].item()=='rear'
    assert np.isclose(t.loc[(t.phase=='after_focal')&(t.neighbor_id==1),'q'].item(),.02)
    assert np.all(ar==1)
