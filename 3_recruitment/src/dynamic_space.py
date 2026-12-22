"""Event-triggered local geometry: exact sweep states and observed follow-up.

Instantaneous effects use a fixed cohort of pre-call round neighbours.
Matched feasible failures are exploratory controls, not randomized treatment.
"""
import numpy as np
import pandas as pd
from .recruitment import DT, is_round, read_arrays
from .local_geometry import apply_event, geometry_modules

LAGS = (1, 10, 50, 100, 200, 500, 1000)  # integration steps
RADIUS = 4.0


def select_anchors(calls, end, n, seed, n_instant=100):
    """Random births for instant effect; separate, no-replacement matched pairs.

    Full follow-up required only for the paired cohort. Match feasible failures
    to births within parent, with fixed calipers, then standardized distance.
    """
    rng = np.random.default_rng(seed)
    births = calls[calls.success].sort_values(['step','cell_id'])
    cols = ['step','cell_id','sweep_rank','q','f_E_4','n_neighbors_4',
            'f_E_global','distance_E','nearest_polar_size']
    instant = births.iloc[rng.choice(len(births),min(n_instant,len(births)),replace=False)]
    out = [dict(row._asdict(), group='instant', arm='birth', pair=-1)
           for row in instant[cols].itertuples(index=False)]
    eligible = calls[(calls.step-1+max(LAGS)<=end)&(calls.q>0)].copy()
    eligible = eligible[np.isfinite(eligible[cols].to_numpy()).all(axis=1)]
    cases = eligible[eligible.success].sort_values(['step','cell_id']).reset_index(drop=True)
    controls = eligible[~eligible.success].sort_values(['step','cell_id']).reset_index(drop=True)
    used = np.zeros(len(cases),bool)
    # Match in time, focal feasible angular width, composition, crowding,
    # global activity and distance to nearest E. Cluster size is recorded,
    # not matched, so its remaining imbalance is visible.
    scales = np.array([2500.,np.log(4.),.25,4.,.15,1.5])
    def features(x):
        return np.column_stack([x.step,np.log(x.q),x.f_E_4,x.n_neighbors_4,
                                x.f_E_global,x.distance_E])
    x,y = features(cases),features(controls)
    pair=0
    for j in rng.permutation(len(controls)):
        delta=(x-y[j])/scales
        valid=(~used)&(np.abs(delta)<=1).all(axis=1)&(cases.cell_id.to_numpy()!=controls.cell_id.iloc[j])
        if not valid.any(): continue
        score=np.where(valid,np.sum(delta**2,axis=1),np.inf)
        i=int(np.argmin(score)); used[i]=True
        for arm,row in [('birth',cases.iloc[i]),('control',controls.iloc[j])]:
            out.append(dict(row[cols].to_dict(),group='matched',arm=arm,pair=pair,
                            match_distance=float(np.sqrt(score[i]))))
        pair+=1
        if pair>=n:break
    return out


def relative(pos,center,side):
    dr=pos-center
    return dr-side*np.rint(dr/side)


def opportunity(i,pos,phi,ar,side,r0,eo):
    """Exact angular measure (same solver as notebook 02); no winner quadrature."""
    assert is_round(ar[i])
    dr=relative(pos[i,:2],pos[:,:2],side)/r0
    mask=(np.sum(dr*dr,axis=1)<=(eo.RANGE+eo.SHIFT+1e-8)**2)
    mask[i]=False
    a=np.sqrt(ar[mask])
    return eo.trial(dr[mask],a,1/a,phi[mask])[0]


def sweep_states(pos,phi,ar,events,rank):
    """Exact state at rank entry, after focal visit, and end of sweep."""
    state=[pos.copy(),phi.copy(),ar.copy()]
    for event in events[events['sweep_rank']<rank]:apply_event(*state,event)
    before=tuple(x.copy() for x in state)
    focal=events[events['sweep_rank']==rank]
    for event in focal:apply_event(*state,event)
    after=tuple(x.copy() for x in state)
    for event in events[events['sweep_rank']>rank]:apply_event(*state,event)
    return before,after,tuple(state),focal


def measure_anchor(anchor,frames,rows,geom,start,end,eo):
    step,i,rank=(int(anchor[k]) for k in ('step','cell_id','sweep_rank'))
    k=step-1-start;side,area=geom;r0=np.sqrt(area/np.pi)
    pos,phi,ar=(frames[x] for x in ('positions','phi','aspect_ratio'))
    lo,hi=np.searchsorted(rows['step'],[step,step+1])
    before,after,sweep,focal=sweep_states(pos[k],phi[k],ar[k],rows[lo:hi],rank)
    p,f,a=before;assert is_round(a[i])
    birth=anchor['arm']=='birth'
    assert (len(focal)==1 and focal['event_type'][0]==1 and focal['cell_id'][0]==i) if birth else len(focal)==0
    delta=relative(p[:,:2],p[i,:2],side)/r0
    distance=np.linalg.norm(delta,axis=1)
    cohort=np.flatnonzero(is_round(a)&(distance<=RADIUS)&(np.arange(len(a))!=i))
    qf=opportunity(i,*before,side,r0,eo)
    assert np.isclose(qf,anchor['q'],atol=1e-10,rtol=1e-7), (qf,anchor['q'])
    # Fix the neighbour cohort and its sectors at time zero. Use the focal
    # birth direction only for births, never assign an artificial control angle.
    angle=float(focal['phi_after'][0]) if birth else np.nan
    longitudinal=delta[cohort]@np.array([np.cos(angle),np.sin(angle)])
    sector=np.where(longitudinal>distance[cohort]*.5,'front',np.where(longitudinal<-distance[cohort]*.5,'rear','side')) if birth else np.full(len(cohort),'undefined')
    # First activation after the anchor's visit (rank matters at the same step).
    later=rows[(rows['event_type']==1)&((rows['step']>step)|((rows['step']==step)&(rows['sweep_rank']>rank)))]
    first=np.full(len(a),end+1,dtype=np.int64)
    np.minimum.at(first,later['cell_id'],later['step'])
    phases=[('before',0,before,step-1),('after_focal',0,after,step-1),('after_sweep',0,sweep,step)]
    if anchor['group']=='matched':
        phases += [('frame',lag,(pos[k+lag],phi[k+lag],ar[k+lag]),step-1+lag) for lag in LAGS]
    records=[]
    for phase,lag,(pp,ff,aa),last_step in phases:
        at_risk=first[cohort]>last_step
        if phase in ('before','after_focal'):at_risk=np.ones(len(cohort),bool)
        assert np.all(is_round(aa[cohort[at_risk]]))
        q=np.full(len(cohort),np.nan)
        for j in np.flatnonzero(at_risk):q[j]=opportunity(int(cohort[j]),pp,ff,aa,side,r0,eo)
        # No NaN -> zero imputation for q itself. The separate joint endpoint
        # below counts available round neighbours in the original cohort.
        focal_shift=relative(pp[i,:2],p[i,:2],side)/r0
        rel_now=relative(pp[cohort,:2],pp[i,:2],side)/r0
        rel_change=relative(rel_now,delta[cohort],side/r0)
        for j,c in enumerate(cohort):
            records.append(dict(group=anchor['group'],arm=anchor['arm'],pair=int(anchor['pair']),
                step=step,cell_id=i,sweep_rank=rank,neighbor_id=int(c),phase=phase,lag_steps=lag,
                q=float(q[j]),at_risk=bool(at_risk[j]),first_birth=not bool(at_risk[j]),
                initial_distance=float(distance[c]),sector=str(sector[j]),
                focal_displacement=float(np.linalg.norm(focal_shift)),
                relative_displacement=float(np.linalg.norm(rel_change[j]))))
    return records,dict(anchor,n_neighbors=len(cohort))


def process_run(run,calls,n=24,seed=20261215,n_instant=100):
    start,end=int(run['start']),int(run['end']);root=run['path']
    frames,geom=read_arrays(root,'binary_pos_ar','frames',('tic','positions','phi','aspect_ratio'),start,end,False)
    events,g=read_arrays(root,'binary_deformation_events','events',('events',),start,end)
    assert geom==g
    np.testing.assert_array_equal(frames['tic'],np.arange(start,end+1))
    assert all(frames[c].dtype==np.float64 for c in ('positions','phi','aspect_ratio'))
    eo,_=geometry_modules()
    anchors=select_anchors(calls,end,n,[seed,int(round(run['rho']*100)),int(run['seed'])],n_instant)
    results=[];meta=[]
    for anchor in anchors:
        rec,summary=measure_anchor(anchor,frames,events['events'],geom,start,end,eo)
        results.extend(rec);meta.append(summary)
    identity=dict(rho=float(run['rho']),seed=int(run['seed']))
    # Explicit empty schemas for the extinct parent without births or pairs.
    columns=['group','arm','pair','step','cell_id','sweep_rank','neighbor_id','phase','lag_steps','q','at_risk','first_birth','initial_distance','sector','focal_displacement','relative_displacement']
    observations=pd.DataFrame(results,columns=columns).assign(**identity)
    metadata=pd.DataFrame(meta,columns=['step','cell_id','sweep_rank','q','f_E_4','n_neighbors_4','f_E_global','distance_E','nearest_polar_size','group','arm','pair','match_distance','n_neighbors']).assign(**identity)
    return observations,metadata
