"""Small tests of sampling weights and sweep chronology (no raw data needed)."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.local_geometry import sample_calls, pre_call_states
from src.recruitment import N


def test_case_control_sampling():
    ar=np.ones((4,N));ar[:,1]=2.7
    birth=np.array([(11,2),(13,5)],dtype=[('step','i8'),('cell_id','i4')])
    table,nfail=sample_calls(ar,birth,10,100,17)
    assert nfail==3*(N-1)-2
    assert table.success.sum()==2 and len(table)==102
    assert np.isclose(table.weight.sum(),3*(N-1))
    assert not table.duplicated(['offset','cell_id']).any()
    assert not (table.cell_id==1).any()
    assert table.equals(sample_calls(ar,birth,10,100,17)[0])


def test_pre_call_states():
    pos=np.zeros((N,3));phi=np.zeros(N);ar=np.ones(N)
    dtype=[('sweep_rank','i4'),('cell_id','i4'),('position_before','f8',(3,)),
           ('position_after','f8',(3,)),('phi_before','f8'),('phi_after','f8'),
           ('ar_before','f8'),('ar_after','f8')]
    ev=np.array([(3,7,[0,0,0],[1,0,0],0,0,1,2.7),
                 (8,9,[0,0,0],[0,1,0],0,1,1,2.7)],dtype=dtype)
    seen=[]
    for p,f,a,n in pre_call_states(pos,phi,ar,ev,[0,3,4,8,9]):
        seen.append((n,a[7],a[9],p[7,0],f[9]))
    assert seen==[(0,1,1,0,0),(0,1,1,0,0),(1,2.7,1,1,0),
                  (1,2.7,1,1,0),(2,2.7,2.7,1,1)]
    assert np.all(ar==1) and np.all(pos==0)
