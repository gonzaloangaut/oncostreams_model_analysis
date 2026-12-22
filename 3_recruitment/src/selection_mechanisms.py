"""Event-exact removal nulls, local alignment, and prospective episode diagnostics.

No simulator changes. Cluster membership is measured at the existing landmarks;
mechanical exposure is observed at every integration step until the first death.
"""
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from .recruitment import DT, is_round, read_arrays
from .dynamic_selection import unit, episode_limits
from .local_geometry import apply_event


def removal_null(directions, focal):
    """Exact uniform removal null at fixed pre-event configuration (E count >=2)."""
    n = len(directions)
    if n < 2:
        return dict(P_E=np.nan, delta_real=np.nan, delta_null=np.nan,
                    delta_excess=np.nan, global_alignment=np.nan, global_excess=np.nan)
    total = directions.sum(axis=0)
    norm = np.linalg.norm(total)
    p = norm/n
    changes = np.linalg.norm(total-directions, axis=1)/(n-1)-p
    alignment = directions[focal]@total/norm if norm > 1e-12 else np.nan
    return dict(P_E=p, delta_real=changes[focal], delta_null=changes.mean(),
                delta_excess=changes[focal]-changes.mean(),
                global_alignment=alignment, global_excess=alignment-p)


def local_alignment(xy, directions, side, radius):
    """Leave-one-out polar alignment to E neighbors within a periodic disk."""
    n = len(xy)
    pairs = cKDTree(np.mod(xy,side),boxsize=side).query_pairs(radius,output_type='ndarray')
    sums = np.zeros((n,2)); counts = np.zeros(n,dtype=int)
    i,j = pairs.T
    np.add.at(sums,i,directions[j]); np.add.at(sums,j,directions[i])
    np.add.at(counts,i,1); np.add.at(counts,j,1)
    norm = np.linalg.norm(sums,axis=1)
    dot = np.sum(directions*sums,axis=1)
    alignment = np.divide(dot,norm,out=np.full(n,np.nan),where=norm>1e-12)
    # Projection onto the mean neighbor vector also includes local order strength.
    projection = np.divide(dot,counts,out=np.full(n,np.nan),where=counts>0)
    return counts,alignment,projection


def removal_events(frames, events, start, geom):
    """Compare each accepted death to every currently E cell, before that visit.

    The local null is uniform over cells with a defined local alignment in the
    same state; a second null matches the exact number of E neighbors when
    available (includes focal). Neither null models mechanical eligibility.
    """
    side,area=geom; r0=np.sqrt(area/np.pi); records=[]
    for k in np.unique(events['step'][events['event_type']==3]):
        off=int(k)-start-1
        pos,phi,ar=(frames[name][off].copy() for name in ('positions','phi','aspect_ratio'))
        lo,hi=np.searchsorted(events['step'],[k,k+1])
        for e in events[lo:hi]:
            if e['event_type']==3:
                ids=np.flatnonzero(~is_round(ar)); cell=int(e['cell_id'])
                f=int(np.searchsorted(ids,cell)); assert ids[f]==cell
                directions=unit(phi[ids]); row=removal_null(directions,f)
                counts,align,proj=local_alignment(pos[ids,:2],directions,side,4*r0)
                valid=np.isfinite(align); matched=valid&(counts==counts[f])
                mean=lambda a: float(np.mean(a)) if len(a) else np.nan
                row.update(step=int(k),cell_id=cell,ne=len(ids),
                           n_neighbors_E=int(counts[f]),
                           local_alignment=align[f],local_projection=proj[f],
                           local_null=mean(align[valid]),
                           local_excess=align[f]-mean(align[valid]),
                           local_count_null=mean(align[matched]),
                           local_count_excess=align[f]-mean(align[matched]),
                           local_count_support=int(matched.sum()),
                           local_defined_fraction=valid.mean(),
                           null_isolated_fraction=(counts==0).mean())
                records.append(row)
            apply_event(pos,phi,ar,e)
    columns=['P_E','delta_real','delta_null','delta_excess','global_alignment','global_excess',
             'step','cell_id','ne','n_neighbors_E','local_alignment','local_projection','local_null',
             'local_excess','local_count_null','local_count_excess','local_count_support',
             'local_defined_fraction','null_isolated_fraction']
    return pd.DataFrame(records,columns=columns)


def mechanical_windows(landmarks, mech, start, stride):
    """Follow current E episode for <= stride force evaluations.

    Stop at its first R state; never include a later reactivation. A request at
    the last E evaluation (including the last step of a window) counts. Initial
    membership is held as a predictor, not assumed constant in the window.
    """
    out=[]; names=['rho','seed','step','cell_id','birth_step','age','polar_size','contracts_next_window']
    for k,g in landmarks.groupby('step',sort=True):
        off=int(k)-start-1; ids=g.cell_id.to_numpy(dtype=int)
        sl=slice(off,off+stride)
        active=np.logical_and.accumulate(~mech['is_round'][sl][:,ids],axis=0)
        n=active.sum(axis=0); assert np.all(n>0)
        v=mech['intrinsic_speed'][sl][:,ids]; u=mech['mechanical_velocity_parallel'][sl][:,ids]
        assert np.all(v[active]>0)
        B=np.divide(-u,v,out=np.zeros_like(u),where=active)
        flags=mech['shrinking_flag'][sl][:,ids]&active
        np.testing.assert_array_equal(flags,(v+u<=0)&active)
        mean=B.sum(axis=0)/n
        sd=np.sqrt(np.maximum(0,((B-mean)**2*active).sum(axis=0)/n))
        maximum=np.max(np.where(active,B,-np.inf),axis=0)
        h=g[names].copy(); h['n_steps']=n;h['B_mean']=mean;h['B_sd']=sd;h['B_max']=maximum
        for t,suffix in [(0.8,'08'),(0.9,'09')]:
            h['n_ge_'+suffix]=((B>=t)&active).sum(axis=0)
        h['n_request']=flags.sum(axis=0);h['any_request']=flags.any(axis=0)
        # Death in the last boundary step is not an R sample inside the window.
        assert np.all(g.contracts_next_window.to_numpy(dtype=bool)[n<stride])
        out.append(h)
    return pd.concat(out,ignore_index=True) if out else pd.DataFrame(columns=names+['n_steps','B_mean','B_sd','B_max','n_ge_08','n_ge_09','n_request','any_request'])


def competing_episodes(events, landmarks, start, end, stride, thresholds=(6,21)):
    """First *observed* component membership vs accepted death, from every birth.

    Follow-up ends at the last scheduled landmark, even if the E set is empty.
    Short episodes between landmarks are retained as deaths before detection.
    Joining and leaving between landmarks are unobserved; event times are
    detection times, not exact joining times. A member at its first landmark
    may have been a member at birth. No conditioning on eventual survival.
    """
    last=start+1+((end-stride-(start+1))//stride)*stride
    n=int(max(events['cell_id'].max(initial=0),landmarks.cell_id.max() if len(landmarks) else 0))+1
    _,deaths=episode_limits(events,n)
    birth=events[(events['event_type']==1)&(events['step']<=last)]
    table=pd.DataFrame(dict(cell_id=birth['cell_id'],birth_step=birth['step']))
    stop=[]
    for i,k in zip(table.cell_id,table.birth_step):
        d=deaths[i]; p=np.searchsorted(d,k,side='right')
        stop.append(int(d[p]) if p<len(d) and d[p]<=last else -1)
    table['death_step']=np.array(stop,dtype=np.int64)
    table['followup_steps']=last-table.birth_step
    assert not table.duplicated(['cell_id','birth_step']).any()
    obs=landmarks[(landmarks.birth_step>=0)&(landmarks.step<=last)]
    first=obs.groupby(['cell_id','birth_step']).step.min()
    table=table.join(first.rename('first_landmark'),on=['cell_id','birth_step'])
    for threshold in thresholds:
        join=obs[obs.polar_size>=threshold].groupby(['cell_id','birth_step']).step.min()
        table=table.join(join.rename(f'join_{threshold}'),on=['cell_id','birth_step'])
        j=table[f'join_{threshold}']; d=table.death_step
        assert not ((j.notna())&(d>=0)&(j>=d)).any()
        table[f'outcome_{threshold}']=np.select([j.notna(),d>=0],['join','death'],default='censored')
        table[f'time_{threshold}']=np.where(j.notna(),j-table.birth_step,np.where(d>=0,d-table.birth_step,table.followup_steps))*DT
    return table


def process_run(run, landmarks, stride):
    root,start,end=run['path'],int(run['start']),int(run['end'])
    frames,geom=read_arrays(root,'binary_pos_ar','frames',('tic','positions','phi','aspect_ratio'),start,end,False)
    ev,g=read_arrays(root,'binary_deformation_events','events',('events',),start,end);assert g==geom
    mech,g=read_arrays(root,'binary_mechanical_par','mechanics',('force_step','intrinsic_speed','mechanical_velocity_parallel','shrinking_flag','is_round'),start,end);assert g==geom
    np.testing.assert_array_equal(frames['tic'],np.arange(start,end+1))
    np.testing.assert_array_equal(mech['force_step'],np.arange(start+1,end+1))
    events=ev['events']; assert np.all(np.isin(events['event_type'],[1,3,4]))
    identity=dict(rho=float(run['rho']),seed=int(run['seed']))
    r=removal_events(frames,events,start,geom).assign(**identity)
    w=mechanical_windows(landmarks,mech,start,stride)
    e=competing_episodes(events,landmarks,start,end,stride).assign(**identity)
    assert len(r)==(events['event_type']==3).sum()
    assert len(w)==len(landmarks)
    return r,w,e
