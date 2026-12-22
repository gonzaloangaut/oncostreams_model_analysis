from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from src.request_alignment import at_triggers


def test_request_uses_pre_force_not_post_integration():
    # Three E cells with an opposed focal before integration; later angles differ.
    pos=np.array([[1.,1.,0.],[2.,1.,0.],[3.,1.,0.]])
    frames=dict(positions=np.stack([pos,pos]),phi=np.array([[np.pi,0.,0.],[0.,0.,0.]]),aspect_ratio=np.full((2,3),2.7))
    ev=np.empty(0,dtype=[('step','i8')])
    req=np.array([(11,12,0,True),(-1,11,1,False)],dtype=[('force_step','i8'),('step','i8'),('cell_id','i4'),('accepted','?')])
    mech=dict(requests=req,force_step=np.array([11]),is_round=np.zeros((1,3),bool),shrinking_flag=np.array([[True,False,False]]))
    r=at_triggers(frames,ev,mech,10,(20.,np.pi))
    assert len(r)==1 and r.force_step.iloc[0]==11
    assert np.isclose(r.local_alignment.iloc[0],-1)
    assert np.isclose(r.local_excess.iloc[0],0.)  # only focal has a defined reference
    assert r.local_count_support.iloc[0]==1  # other two have cancelling reference vectors


def test_request_replays_deformation_before_force():
    pos=np.array([[1.,1.,0.],[2.,1.,0.],[3.,1.,0.]])
    frames=dict(positions=np.stack([pos,pos]),phi=np.zeros((2,3)),aspect_ratio=np.array([[2.7,2.7,1.],[2.7,2.7,2.7]]))
    ev=np.zeros(1,dtype=[('step','i8'),('cell_id','i4'),('position_before','f8',(3,)),('position_after','f8',(3,)),('phi_before','f8'),('phi_after','f8'),('ar_before','f8'),('ar_after','f8')])
    ev['step']=11;ev['cell_id']=2;ev['position_before']=ev['position_after']=pos[2];ev['ar_before']=1.;ev['ar_after']=2.7
    req=np.array([(11,12,0,True)],dtype=[('force_step','i8'),('step','i8'),('cell_id','i4'),('accepted','?')])
    mech=dict(requests=req,force_step=np.array([11]),is_round=np.zeros((1,3),bool),shrinking_flag=np.array([[True,False,False]]))
    r=at_triggers(frames,ev,mech,10,(20.,np.pi))
    assert r.n_E.iloc[0]==3 and r.n_neighbors_E.iloc[0]==2
    assert np.isclose(r.local_excess.iloc[0],0.)
