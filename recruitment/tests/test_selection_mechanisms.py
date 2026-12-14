import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.selection_mechanisms import removal_null, local_alignment, removal_events, mechanical_windows, competing_episodes
from test_dynamic_selection import DTYPE


def test_exact_null_and_periodic_local():
    d=np.array([[1.,0],[1,0],[-1,0]])
    r=removal_null(d,2)
    np.testing.assert_allclose([r['delta_real'],r['delta_null'],r['delta_excess'],r['global_excess']], [2/3,0,2/3,-4/3],atol=1e-14)
    # Explicit enumeration, including the zero-order state and singleton convention.
    for d in [d,np.array([[1.,0],[-1,0]]),np.array([[1.,0],[0,1],[-1,0],[0,-1]])]:
        null=np.mean([np.linalg.norm(np.delete(d,i,axis=0).mean(axis=0))-np.linalg.norm(d.mean(axis=0)) for i in range(len(d))])
        np.testing.assert_allclose(removal_null(d,0)['delta_null'],null)
    assert np.isnan(removal_null(d[:1],0)['delta_null'])
    counts,align,proj=local_alignment(np.array([[.1,1],[9.9,1],[5,5]]),np.array([[1.,0],[-1,0],[0,1]]),10,1)
    np.testing.assert_array_equal(counts,[1,1,0]);np.testing.assert_allclose(align[:2],-1);assert np.isnan(align[2])


def test_event_order_and_null():
    pos=np.array([[1.,1,0],[2,1,0],[3,1,0]])
    frames=dict(positions=pos[None],phi=np.array([[0,0,np.pi]]),aspect_ratio=np.array([[2.7,1,2.7]]))
    events=np.array([(11,1,1,0,pos[1],pos[1],0,0,1,2.7),(11,3,2,1,pos[2],pos[2],np.pi,0,2.7,1)],dtype=DTYPE)
    r=removal_events(frames,events,10,(20,np.pi));assert r['ne'].iloc[0]==3
    np.testing.assert_allclose(r.delta_excess.iloc[0],2/3)


def test_windows_stop_at_first_death():
    l=pd.DataFrame(dict(rho=[.94,.94],seed=[1,1],step=[11,11],cell_id=[0,1],birth_step=[11,-1],age=[0,np.nan],polar_size=[1,30],contracts_next_window=[True,False]))
    round_=np.array([[False,False],[False,False],[True,False],[False,False]])
    u=np.array([[-.2,-.5],[-1.2,-.7],[0,-.9],[-2.,-.4]])
    mech=dict(is_round=round_,intrinsic_speed=np.ones_like(u),mechanical_velocity_parallel=u,shrinking_flag=(u<=-1)&~round_)
    w=mechanical_windows(l,mech,10,4)
    np.testing.assert_array_equal(w.n_steps,[2,4]);np.testing.assert_array_equal(w.n_request,[1,0]);np.testing.assert_allclose(w.B_mean,[.7,.625]);np.testing.assert_allclose(w.B_max,[1.2,.9]);np.testing.assert_allclose(w.B_sd.iloc[0],.5)


def test_competing_events_include_short_episodes_and_censoring():
    events=np.array([(k,t,i,0,[0,0,0],[0,0,0],0,0,1,2.7) for k,t,i in [(11,1,0),(12,1,1),(13,3,1),(14,1,2),(15,1,1),(18,3,0),(23,1,3)]],dtype=DTYPE)
    l=pd.DataFrame(dict(cell_id=[0,0,1,2],birth_step=[11,11,15,14],step=[11,15,15,19],polar_size=[1,6,1,1]))
    e=competing_episodes(events,l,10,24,4).set_index(['cell_id','birth_step'])
    assert e.loc[(0,11),'outcome_6']=='join' and e.loc[(0,11),'outcome_21']=='death'
    assert e.loc[(1,12),'outcome_6']=='death' and np.isnan(e.loc[(1,12),'first_landmark'])
    assert e.loc[(1,15),'outcome_6']=='censored' and e.loc[(2,14),'followup_steps']==5
    assert (3,23) not in e.index
