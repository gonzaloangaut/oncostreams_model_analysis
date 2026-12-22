import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.propagation_events import measure_pairs,scores
from test_active_propagation import DTYPE

class EO:
    RANGE=3.3;SHIFT=.64;XI=np.exp(-1.)
    @staticmethod
    def geometry(theta,dr,a,b,phi):
        ex=np.repeat((np.sum(dr*dr,axis=1)/4)[:,None],len(theta),axis=1)
        return ex,ex-1
    @classmethod
    def trial(cls,dr,a,b,phi,reference=np.nan):
        return (float(np.all(np.sum(dr*dr,axis=1)>4))*.01,0,0,0)

def test_actual_birth_translation_and_same_sweep():
    ev=np.array([(1,1,0,0,[2,0,0],[2.6,0,0],0,0,1,2.7),
                 (2,1,1,1,[1,0,0],[1.6,0,0],0,0,1,2.7)],dtype=DTYPE)
    p=np.array([[[2,0,0],[1,0,0]],[[4,0,0],[1,0,0]],[[4,0,0],[1.6,0,0]]],float)
    f=np.zeros((3,2));a=np.array([[1,1],[2.7,1],[2.7,2.7]])
    n=pd.DataFrame([dict(step=1,cell_id=0,neighbor_id=1,lag_steps=0,neighbor_birth_lag=2,sector='rear')])
    d=measure_pairs(dict(positions=p,phi=f,aspect_ratio=a),ev,None,n,0,(20,np.pi),EO).iloc[0]
    assert d.same_episode and d.q_real>0 and d.q_frozen==0
    assert d.score_real<EO.XI<d.score_frozen
    assert np.isclose(d.advance,1.4) and np.isclose(d.relative_advance,1.4)
    assert np.isclose(d.delay,.01)

def test_contraction_prevents_following_reactivated_focal():
    ev=np.array([(1,1,0,0,[2,0,0],[2.6,0,0],0,0,1,2.7),
                 (2,3,0,0,[4,0,0],[4,0,0],0,0,2.7,1),
                 (2,1,1,1,[1,0,0],[1.6,0,0],0,0,1,2.7)],dtype=DTYPE)
    p=np.array([[[2,0,0],[1,0,0]],[[4,0,0],[1,0,0]],[[4,0,0],[1.6,0,0]]],float)
    f=np.zeros((3,2));a=np.array([[1,1],[2.7,1],[1,2.7]])
    n=pd.DataFrame([dict(step=1,cell_id=0,neighbor_id=1,lag_steps=0,neighbor_birth_lag=2,sector='rear')])
    d=measure_pairs(dict(positions=p,phi=f,aspect_ratio=a),ev,None,n,0,(20,np.pi),EO).iloc[0]
    assert not d.same_episode and np.isnan(d.q_frozen) and d.q_real>0
