"""Prospective birth cohorts and a frozen-position geometric diagnostic.

Time origin: focal visit at step k, physical time (k-1)*DT. All subsequent
frames are post-integration. Never follow a reactivated focal as the old episode.
"""
import numpy as np
import pandas as pd
from .recruitment import DT, is_round, read_arrays
from .local_geometry import geometry_modules
from .dynamic_space import relative, sweep_states, opportunity

LAGS = (1, 10, 50, 100, 200, 500, 1000)
RADIUS = 4.


def sample_births(rows, end, n, seed):
    eligible = rows[(rows['event_type']==1)&(rows['step']-1+max(LAGS)<=end)]
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(len(eligible), min(n,len(eligible)), replace=False))
    return eligible[idx], len(eligible)


def displacement_path(x0, frames, side):
    """Unwrapped displacement from post-birth center, not pre-birth center."""
    points = np.concatenate([np.asarray(x0)[None],frames],axis=0)
    return np.cumsum(relative(points[1:],points[:-1],side),axis=0)


def measure_birth(event, frames, rows, start, end, geom, eo):
    k,i,rank = (int(event[x]) for x in ('step','cell_id','sweep_rank'))
    off=k-1-start; side,area=geom; r0=np.sqrt(area/np.pi)
    pos,phi,ar=(frames[x] for x in ('positions','phi','aspect_ratio'))
    lo,hi=np.searchsorted(rows['step'],[k,k+1])
    before,after,_,focal=sweep_states(pos[off],phi[off],ar[off],rows[lo:hi],rank)
    assert len(focal)==1 and focal[0]['event_type']==1 and focal[0]['cell_id']==i
    p,f,a=before; p1,f1,a1=after
    e=np.array([np.cos(f1[i]),np.sin(f1[i])])
    dr=relative(p[:,:2],p[i,:2],side)/r0
    dist=np.linalg.norm(dr,axis=1)
    ids=np.flatnonzero(is_round(a)&(dist<=RADIUS)&(np.arange(len(a))!=i))
    sectors=np.where(dr[ids]@e > .5*dist[ids],'front',np.where(dr[ids]@e < -.5*dist[ids],'rear','side'))
    # First later birth per neighbor, including within the anchor sweep.
    later=rows[((rows['step']>k)|((rows['step']==k)&(rows['sweep_rank']>rank))) & (rows['step']<=k-1+max(LAGS))]
    first={}
    for v in later[later['event_type']==1]:first.setdefault(int(v['cell_id']),v)
    deaths=later[(later['event_type']==3)&(later['cell_id']==i)]
    death=int(deaths['step'][0]) if len(deaths) else end+1
    n_alive=min(max(LAGS),death-k)
    path=displacement_path(p1[i,:2],pos[off+1:off+n_alive+1,i,:2],side)/r0
    q0=np.array([opportunity(j,*before,side,r0,eo) for j in ids])
    q1=np.array([opportunity(j,*after,side,r0,eo) for j in ids])
    near=(dist<=RADIUS)&(np.arange(len(a))!=i)
    meta=dict(step=k,cell_id=i,sweep_rank=rank,n_neighbors=len(ids),
              initial_f_E=float((~is_round(a)).mean()),
              local_f_E=float((~is_round(a[near])).mean()) if near.any() else np.nan,
              focal_death_lag=death-k+1 if death<=k-1+max(LAGS) else np.nan)
    records=[]
    for lag in (0,*LAGS):
        alive=lag<=n_alive
        if lag==0:
            pp,ff,aa=after; d=np.zeros(2)
        else:
            pp,ff,aa=pos[off+lag],phi[off+lag],ar[off+lag]
            d=path[lag-1] if alive else np.full(2,np.nan)
        if alive:assert not is_round(aa[i])
        # Diagnostic only: place the still-active focal back at its post-birth
        # center, leaving every other cell and the focal's current angle fixed.
        frozen=pp.copy() if alive and lag else None
        if frozen is not None:frozen[i,:2]=p1[i,:2]
        for idx,j in enumerate(ids):
            birth=first.get(int(j)); birth_lag=int(birth['step'])-k+1 if birth is not None else np.nan
            at_risk=not np.isfinite(birth_lag) or birth_lag>lag
            assert not at_risk or is_round(aa[j])
            q=opportunity(j,pp,ff,aa,side,r0,eo) if at_risk and lag else (q1[idx] if at_risk else np.nan)
            qf=(opportunity(j,frozen,ff,aa,side,r0,eo) if lag else q1[idx]) if at_risk and alive else np.nan
            # For a still-round neighbor, integration is its only displacement.
            # Unwrap its path so periodic crossings do not bias separation.
            if alive and at_risk:
                dj=displacement_path(p1[j,:2],pos[off+1:off+lag+1,j,:2],side)[-1]/r0 if lag else np.zeros(2)
                rel_long=float((d-dj)@e)
            else:rel_long=np.nan
            records.append(dict(step=k,cell_id=i,neighbor_id=int(j),lag_steps=lag,
                sector=sectors[idx],initial_distance=dist[j],q_before=q0[idx],q_after=q1[idx],
                q=q,q_frozen=qf,at_risk=at_risk,focal_alive=alive,
                advance=float(d@e),displacement=float(np.linalg.norm(d)),relative_advance=rel_long,
                neighbor_birth_lag=birth_lag,neighbor_birth_cos=float(np.cos(birth['phi_after']-f1[i])) if birth is not None else np.nan))
    return records,meta


OBS=['step','cell_id','neighbor_id','lag_steps','sector','initial_distance','q_before','q_after','q','q_frozen','at_risk','focal_alive','advance','displacement','relative_advance','neighbor_birth_lag','neighbor_birth_cos']
ANCH=['step','cell_id','sweep_rank','n_neighbors','initial_f_E','local_f_E','focal_death_lag']


def process_run(run,n=100,seed=20261216):
    start,end=int(run['start']),int(run['end']); root=run['path']
    frames,geom=read_arrays(root,'binary_pos_ar','frames',('tic','positions','phi','aspect_ratio'),start,end,False)
    ev,g=read_arrays(root,'binary_deformation_events','events',('events',),start,end)
    assert g==geom
    np.testing.assert_array_equal(frames['tic'],np.arange(start,end+1))
    assert all(frames[c].dtype==np.float64 for c in ('positions','phi','aspect_ratio'))
    rows=ev['events']; eo,_=geometry_modules()
    events,n_eligible=sample_births(rows,end,n,[seed,int(round(run['rho']*100)),int(run['seed'])])
    obs=[];anchors=[]
    for event in events:
        records,meta=measure_birth(event,frames,rows,start,end,geom,eo)
        obs.extend(records);anchors.append(meta)
    identity=dict(rho=float(run['rho']),seed=int(run['seed']))
    a=pd.DataFrame(anchors,columns=ANCH).assign(**identity)
    t=pd.DataFrame(obs,columns=OBS).assign(**identity)
    assert len(t)==a.n_neighbors.sum()*(len(LAGS)+1)
    return t,a,n_eligible
