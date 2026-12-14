import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.dynamic_selection import order_budget, episode_limits, episode_at, landmarks

DTYPE=[('step','i8'),('event_type','i4'),('cell_id','i4'),('sweep_rank','i4'),
       ('position_before','f8',(3,)),('position_after','f8',(3,)),('phi_before','f8'),
       ('phi_after','f8'),('ar_before','f8'),('ar_after','f8')]


def test_budget_selection_and_rotation():
    # A forward and an opposed E initially cancel. Remove the opposed E,
    # then rotate the survivor. The removal increases both magnitudes.
    frames=dict(aspect_ratio=np.array([[2.7,2.7,1],[2.7,1,1],[2.7,1,2.7]]),
                phi=np.array([[0,np.pi,0],[np.pi/2,0,0],[np.pi/2,0,np.pi/2]]))
    rows=np.array([(11,3,1,0,[0,0,0],[0,0,0],np.pi,0,2.7,1),
                   (12,1,2,0,[0,0,0],[0,0,0],0,np.pi/2,1,2.7)],dtype=DTYPE)
    b=order_budget(frames,rows,10,1)
    np.testing.assert_allclose(b.death_E,[1,0],atol=1e-15)
    np.testing.assert_allclose(b.birth_N,[0,1/3],atol=1e-15)
    np.testing.assert_allclose(b.rotation_E,0,atol=1e-15)
    np.testing.assert_allclose(b.rotation_x,[-1/3,0],atol=1e-15)
    np.testing.assert_allclose(b.rotation_y,[1/3,0],atol=1e-15)
    np.testing.assert_allclose(b.birth_E,[0,0],atol=1e-15)


def test_episode_clock_and_landmark():
    # Cell 0 is born at step 11 and contracts at 13; never merge with its
    # subsequent episode. At the first pre-integration landmark it is at risk.
    rows=np.array([(11,1,0,0,[1,1,0],[1.6,1,0],0,0,1,2.7),
                   (13,3,0,0,[1.7,1,0],[1.7,1,0],0,0,2.7,1)],dtype=DTYPE)
    frames=dict(positions=np.array([[[1,1,0],[3,1,0]],[[1.65,1,0],[3.01,1,0]],
                                    [[1.7,1,0],[3.02,1,0]],[[1.7,1,0],[3.03,1,0]]]),
                phi=np.zeros((4,2)),aspect_ratio=np.array([[1,2.7],[2.7,2.7],[2.7,2.7],[1,2.7]]))
    mech=dict(is_round=frames['aspect_ratio'][1:]==1,intrinsic_speed=np.ones((3,2)),
              mechanical_velocity_parallel=np.array([[-1.1,0],[0,0],[0,0]]),
              shrinking_flag=np.array([[True,False],[False,False],[False,False]]))
    class CC:
        @staticmethod
        def Configuration(*args):return args
        @staticmethod
        def rebuild_clusters(cfg):
            from types import SimpleNamespace
            ids=np.flatnonzero(cfg[-1]);return {('elongated','polar',1.):SimpleNamespace(members=ids,labels=np.zeros(len(ids),int),sizes=np.array([len(ids)]))}
    result=landmarks(frames,rows,mech,(20,np.pi),10,13,2,CC)
    assert len(result)==2
    x=result.set_index('cell_id')
    assert x.loc[0,'birth_step']==11 and x.loc[0,'age']==0
    assert x.loc[1,'birth_step']==-1 and np.isnan(x.loc[1,'age'])
    assert x.loc[0,'request_next'] and x.loc[0,'contracts_next_window']
    assert not x.loc[1,'contracts_next_window']
    np.testing.assert_allclose(x.relative_speed,4.,atol=1e-10)
    assert episode_at(0,11,*episode_limits(rows,2))==(11,13)
