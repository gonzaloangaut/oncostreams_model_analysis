"""Exact pre-call geometry for the binary-shape microscopic protocol.

Case-control sampling: all successful R calls, uniform failure sample per
parent. The analysis RNG is independent of the simulation.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from .recruitment import N, DT, is_round, read_arrays


def sample_calls(ar, births, start, controls, seed):
    """Return (step offset, cell, outcome, inverse inclusion probability).

    A cell is visited once per sweep, so its phenotype at entry is exactly
    frame k-1. Remove successful calls from the failure sampling frame.
    """
    risk = is_round(ar[:-1])
    k = births['step'].astype(np.int64)-start-1
    i = births['cell_id'].astype(np.int64)
    assert np.all(risk[k,i])
    assert len(np.unique(k*N+i)) == len(k)
    risk[k,i] = False
    failures = np.flatnonzero(risk)
    n = min(controls,len(failures))
    if len(failures) and n == 0:
        raise ValueError('Need positive control sample')
    chosen = np.random.default_rng(seed).choice(failures, size=n, replace=False)
    keys = np.r_[k*N+i,chosen]
    weights = np.r_[np.ones(len(k)),np.full(n,len(failures)/n if n else 1.)]
    success = np.arange(len(keys)) < len(k)
    return pd.DataFrame(dict(offset=keys//N,cell_id=keys%N,success=success,
                             weight=weights)),len(failures)


def apply_event(pos, phi, ar, event):
    i = int(event['cell_id'])
    np.testing.assert_array_equal(pos[i],event['position_before'])
    assert phi[i] == event['phi_before'] and ar[i] == event['ar_before']
    pos[i] = event['position_after']
    phi[i] = event['phi_after']
    ar[i] = event['ar_after']


def pre_call_states(pos, phi, ar, events, ranks):
    """Yield mutable exact states immediately before each requested rank.

    Consumers must use the state before advancing the generator. All events
    at the queried rank are excluded until the next requested rank.
    """
    pos,phi,ar = pos.copy(),phi.copy(),ar.copy()
    cursor = 0
    for rank in ranks:
        while cursor < len(events) and events[cursor]['sweep_rank'] < rank:
            apply_event(pos,phi,ar,events[cursor]); cursor += 1
        yield pos,phi,ar,cursor


def geometry_modules():
    # Reuse validated Gaussian graph and angular opportunity implementations.
    repo = Path(__file__).resolve().parents[2]
    for numbered, legacy in (('2_long_time_dynamics', 'long_time_dynamics'),
                             ('1_state_diagram', 'state_diagram')):
        path = repo / numbered / 'src'
        if not path.is_dir():
            path = repo / legacy / 'src'
        if not path.is_dir():
            raise FileNotFoundError(f'Missing shared analysis sources: {path}')
        if str(path) not in sys.path: sys.path.insert(0,str(path))
    import elongation_opportunities as eo
    import cluster_comparison as cc
    return eo,cc


class LocalState:
    def __init__(self,pos,phi,ar,side,r0,eo,cc):
        self.xy = np.mod(pos[:,:2],side)
        self.phi,self.ar = phi,ar
        self.side,self.r0,self.eo = side,r0,eo
        self.E = np.flatnonzero(~is_round(ar))
        self.tree = cKDTree(self.xy,boxsize=side)
        self.etree = cKDTree(self.xy[self.E],boxsize=side) if len(self.E) else None
        self.sizes = np.zeros(N,int)
        self.cluster_order = np.full(N,np.nan)
        if len(self.E):
            cfg=cc.Configuration(side,self.xy,r0*np.sqrt(ar),r0/np.sqrt(ar),phi,~is_round(ar))
            comp=cc.rebuild_clusters(cfg)['elongated','polar',1.0]
            self.sizes[comp.members]=comp.sizes[comp.labels]
            x=np.bincount(comp.labels,weights=np.cos(phi[comp.members]))
            y=np.bincount(comp.labels,weights=np.sin(phi[comp.members]))
            self.cluster_order[comp.members]=(np.hypot(x,y)/comp.sizes)[comp.labels]

    def describe(self,i,birth=None):
        eo,r0,side=self.eo,self.r0,self.side
        assert is_round(self.ar[i])
        # Local composition radii and conservative trial-neighbor cutoff.
        neighbors=np.asarray(self.tree.query_ball_point(self.xy[i],6*r0),dtype=int)
        neighbors=neighbors[neighbors!=i]
        dr=self.xy[i]-self.xy[neighbors]
        dr-=side*np.rint(dr/side);dr/=r0
        d=np.linalg.norm(dr,axis=1)
        e=~is_round(self.ar[neighbors])
        out={}
        for radius in (3,4,6):
            mask=d<=radius
            n=int(mask.sum());ne=int((mask&e).sum())
            out.update({f'n_neighbors_{radius}':n,f'n_E_{radius}':ne,
                        f'f_E_{radius}':ne/n if n else np.nan})
        if self.etree is None:
            near=-1;distance=np.inf;ref=np.nan;longitudinal=np.nan
        else:
            distance,j=self.etree.query(self.xy[i]);near=int(self.E[j]);distance/=r0
            ref=float(self.phi[near]);delta=self.xy[i]-self.xy[near]
            delta-=side*np.rint(delta/side)
            longitudinal=float(delta@np.array([np.cos(ref),np.sin(ref)])/r0)
        mask=d<=eo.RANGE+eo.SHIFT+1e-8
        ns=neighbors[mask];dr=dr[mask];ar=self.ar[ns]
        # Nearest elongated body axis is a reference, not measured velocity.
        q,p5,cos_expected,aligned_expected=eo.trial(dr,np.sqrt(ar),1/np.sqrt(ar),self.phi[ns],ref)
        out.update(q=q,p5=p5,f_E_global=len(self.E)/N,nearest_E=near,distance_E=distance,
                   longitudinal=longitudinal,nearest_polar_size=int(self.sizes[near]) if near>=0 else 0,
                   nearest_polar_order=float(self.cluster_order[near]) if near>=0 else np.nan,
                   winner_cos_expected=cos_expected,winner_aligned_expected=aligned_expected,
                   winner_cos_observed=np.nan,winner_overlap_reconstructed=np.nan)
        if birth is not None:
            theta=float(birth['phi_after'])
            ex,_=eo.geometry(np.array([theta]),dr,np.sqrt(ar),1/np.sqrt(ar),self.phi[ns])
            score=float(np.exp(-ex.min())) if len(ns) else 0.
            if score>eo.XI+1e-9 or q<=0:
                raise AssertionError(f'Observed elongation not admissible: {score=}, {q=}, {i=}')
            out['winner_overlap_reconstructed']=score
            out['winner_cos_observed']=float(np.cos(theta-ref)) if near>=0 else np.nan
        return out


def process_run(run,controls=5000,sampling_seed=20261214):
    root,start,end=run['path'],int(run['start']),int(run['end'])
    frames,geom=read_arrays(root,'binary_pos_ar','frames',('tic','positions','phi','aspect_ratio'),start,end,False)
    events,g=read_arrays(root,'binary_deformation_events','events',('events',),start,end)
    assert g==geom
    sweeps,g=read_arrays(root,'binary_deformation_sweeps','sweeps',('sweep_step','elongation_enabled','order'),start,end)
    assert g==geom and np.all(sweeps['elongation_enabled'])
    np.testing.assert_array_equal(frames['tic'],np.arange(start,end+1))
    np.testing.assert_array_equal(sweeps['sweep_step'],np.arange(start+1,end+1))
    pos,phi,ar=(frames[x] for x in ('positions','phi','aspect_ratio'))
    assert pos.dtype==phi.dtype==ar.dtype==np.float64
    rows=events['events'];births=rows[rows['event_type']==1]
    sample,nfail=sample_calls(ar,births,start,controls,[sampling_seed,int(round(run['rho']*100)),int(run['seed'])])
    inverse=np.argsort(sweeps['order'],axis=1)
    sample['rank']=inverse[sample.offset.to_numpy(),sample.cell_id.to_numpy()]
    del inverse
    sample=sample.sort_values(['offset','rank'])
    steps=rows['step'];side,area=geom;r0=np.sqrt(area/np.pi)
    eo,cc=geometry_modules()
    assert side>12*r0 and eo.RANGE+eo.SHIFT<6
    out=[]
    for k,group in sample.groupby('offset',sort=True):
        step=start+int(k)+1
        lo,hi=np.searchsorted(steps,[step,step+1]);ev=rows[lo:hi]
        by_rank={int(x['sweep_rank']):x for x in ev if x['event_type']==1}
        states=pre_call_states(pos[k],phi[k],ar[k],ev,group['rank'])
        state=None;last=-1
        for call,(p,f,a,cursor) in zip(group.itertuples(index=False),states):
            if state is None or cursor!=last:
                state=LocalState(p,f,a,side,r0,eo,cc);last=cursor
            i=int(call.cell_id);birth=by_rank.get(int(call.rank))
            assert bool(call.success)==(birth is not None)
            if birth is not None: assert int(birth['cell_id'])==i
            out.append(dict(rho=float(run['rho']),seed=int(run['seed']),step=step,
                            t=(step-1-start)*DT,cell_id=i,sweep_rank=int(call.rank),
                            success=bool(call.success),weight=float(call.weight),
                            **state.describe(i,birth)))
    table=pd.DataFrame(out)
    assert int(table.success.sum())==len(births)
    assert np.isclose(table.weight.sum(),len(births)+nfail,rtol=1e-12)
    return table,dict(n_success=len(births),n_failures=nfail,n_controls=int((~table.success).sum()))
