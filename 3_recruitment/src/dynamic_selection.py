"""Exact polar-order budget and prospective, time-dependent activity landmarks.

All event updates occur in sweep order. Mechanics and cluster geometry are
aligned at the end of the sweep, before integration, not at the saved frame.
"""
import numpy as np
import pandas as pd
from .recruitment import DT, is_round, read_arrays
from .local_geometry import apply_event, geometry_modules


def unit(phi):
    return np.stack((np.cos(phi), np.sin(phi)), axis=-1)


def magnitudes(v, ne, n):
    norm = np.linalg.norm(v)
    return np.array([norm/n, norm/ne if ne else 0.])


def order_budget(frames, rows, start, stride=100):
    """Discrete telescoping changes in |P_N| and |P_E|, plus vector fluxes.

    P_E=0 when E is empty (explicit convention). The norm increments from
    births/deaths are evaluated sequentially; the rotation term is the change
    during integration at fixed phenotype. This is accounting, not causality.
    """
    ar, phi = frames['aspect_ratio'], frames['phi']
    active = ~is_round(ar)
    n = ar.shape[1]
    counts = active.sum(axis=1)
    # Chunk the reduction; avoid retaining a second full trajectory in memory.
    vectors = np.concatenate([(unit(phi[j:j+256])*active[j:j+256,:,None]).sum(axis=1)
                              for j in range(0,len(ar),256)])
    boundaries = np.searchsorted(rows['step'], start+np.arange(1,len(ar)+1))
    out = []
    for lo in range(0,len(ar)-1,stride):
        hi = min(lo+stride,len(ar)-1)
        terms = np.zeros((3,2)); flux = np.zeros((3,2)); n_events = [0,0]
        empty = bool(np.any(counts[lo:hi+1]==0))
        for k in range(lo,hi):
            v = vectors[k].copy(); ne = int(counts[k]); previous = magnitudes(v,ne,n)
            for e in rows[boundaries[k]:boundaries[k+1]]:
                typ = int(e['event_type'])
                if typ == 4: continue
                if typ == 1:
                    change = unit(e['phi_after']); ne += 1; typ = 0
                elif typ == 3:
                    change = -unit(e['phi_before']); ne -= 1; typ = 1
                else: raise ValueError('Expected binary-shape protocol')
                v += change; flux[typ] += change/n; n_events[typ] += 1
                empty |= (ne == 0)
                current = magnitudes(v,ne,n)
                terms[typ] += current-previous; previous = current
            assert ne == counts[k+1]
            # Independently reconstruct the fixed-E rotation increment.
            before_phi = phi[k].copy()
            for e in rows[boundaries[k]:boundaries[k+1]]:
                before_phi[int(e['cell_id'])] = e['phi_after']
            rotated = (unit(phi[k+1,active[k+1]])-unit(before_phi[active[k+1]])).sum(axis=0)
            np.testing.assert_allclose(v+rotated,vectors[k+1],atol=1e-9,rtol=1e-10)
            flux[2] += rotated/n
            terms[2] += magnitudes(vectors[k+1],ne,n)-previous
        initial = magnitudes(vectors[lo],counts[lo],n)
        final = magnitudes(vectors[hi],counts[hi],n)
        np.testing.assert_allclose(terms.sum(axis=0),final-initial,atol=1e-10,rtol=1e-9)
        np.testing.assert_allclose(flux.sum(axis=0),(vectors[hi]-vectors[lo])/n,atol=1e-10,rtol=1e-9)
        row = dict(t_start=lo*DT,t_end=hi*DT,ne_start=int(counts[lo]),ne_end=int(counts[hi]),
                   births=n_events[0],deaths=n_events[1],empty_boundary=empty)
        for j,name in enumerate(('N','E')):
            row.update({f'P_{name}_start':initial[j],f'P_{name}_end':final[j]})
            for i,term in enumerate(('birth','death','rotation')): row[f'{term}_{name}']=terms[i,j]
        for i,term in enumerate(('birth','death','rotation')):
            row[f'{term}_x'],row[f'{term}_y']=flux[i]
        out.append(row)
    return pd.DataFrame(out)


def episode_limits(rows, n):
    births = [np.sort(rows['step'][(rows['cell_id']==i)&(rows['event_type']==1)]) for i in range(n)]
    deaths = [np.sort(rows['step'][(rows['cell_id']==i)&(rows['event_type']==3)]) for i in range(n)]
    return births,deaths


def episode_at(cell, step, births, deaths):
    """For a currently elongated cell, return last birth and next accepted death.

    -1 marks an episode already active at the initial checkpoint or a
    right-censored death. Future information is used only for the outcome.
    """
    b,d = births[cell],deaths[cell]
    j,k = np.searchsorted(b,step,side='right'),np.searchsorted(d,step,side='right')
    return (int(b[j-1]) if j else -1,int(d[k]) if k<len(d) else -1)


def landmarks(frames, rows, mechanics, geom, start, end, stride, cc):
    """Sample nonoverlapping prospective risk windows for current E cells.

    Step k geometry is reconstructed before force evaluation. The immediate
    request is the flag generated at k, consumed at k+1; the future outcome
    is first accepted contraction through k+stride, even if the cell reactivates.
    """
    side,area=geom; r0=np.sqrt(area/np.pi)
    pos,phi,ar=(frames[x] for x in ('positions','phi','aspect_ratio'))
    n=ar.shape[1]; births,deaths=episode_limits(rows,n)
    records=[]
    for k in range(start+1,end-stride+1,stride):
        off=k-start-1
        pp,ff,aa=pos[off].copy(),phi[off].copy(),ar[off].copy()
        lo,hi=np.searchsorted(rows['step'],[k,k+1])
        for event in rows[lo:hi]:apply_event(pp,ff,aa,event)
        active=~is_round(aa); ids=np.flatnonzero(active)
        np.testing.assert_array_equal(active,~mechanics['is_round'][off])
        if not len(ids):continue
        cfg=cc.Configuration(side,np.mod(pp[:,:2],side),r0*np.sqrt(aa),r0/np.sqrt(aa),ff,active)
        comp=cc.rebuild_clusters(cfg)['elongated','polar',1.0]
        np.testing.assert_array_equal(comp.members,ids)
        labels=comp.labels;sizes=comp.sizes[labels]
        direction=unit(ff[ids])
        total=np.column_stack([np.bincount(labels,weights=direction[:,j]) for j in (0,1)])
        other=total[labels]-direction
        other_norm=np.linalg.norm(other,axis=1)
        align=np.divide(np.sum(direction*other,axis=1),other_norm,out=np.full(len(ids),np.nan),where=(sizes>1)&(other_norm>1e-12))
        # Actual integrated velocity excludes the instantaneous shape shift.
        dx=pos[off+1,ids,:2]-pp[ids,:2]; dx-=side*np.rint(dx/side)
        vel=dx/DT
        sum_vel=np.column_stack([np.bincount(labels,weights=vel[:,j]) for j in (0,1)])
        other_vel=np.divide(sum_vel[labels]-vel,(sizes-1)[:,None],out=np.full_like(vel,np.nan),where=(sizes>1)[:,None])
        rel_vel=np.linalg.norm(vel-other_vel,axis=1)
        speed=mechanics['intrinsic_speed'][off,ids]; u=mechanics['mechanical_velocity_parallel'][off,ids]
        assert np.all(speed>0)
        B=-u/speed
        request=mechanics['shrinking_flag'][off,ids]
        np.testing.assert_array_equal(request,speed+u<=0)
        for j,i in enumerate(ids):
            b,d=episode_at(i,k,births,deaths)
            records.append(dict(step=k,cell_id=int(i),birth_step=b,age=(k-b)*DT if b>=0 else np.nan,
                f_E=len(ids)/n,polar_size=int(sizes[j]),alignment_others=align[j],
                polar_order=np.linalg.norm(total[labels[j]])/sizes[j],relative_speed=rel_vel[j],
                intrinsic_speed=speed[j],mechanical_parallel=u[j],B=B[j],request_next=bool(request[j]),
                contracts_next_window=bool(d>=0 and d<=k+stride)))
    columns=['step','cell_id','birth_step','age','f_E','polar_size','alignment_others','polar_order','relative_speed','intrinsic_speed','mechanical_parallel','B','request_next','contracts_next_window']
    return pd.DataFrame(records,columns=columns)


def process_run(run,stride=100):
    root,start,end=run['path'],int(run['start']),int(run['end'])
    frames,geom=read_arrays(root,'binary_pos_ar','frames',('tic','positions','phi','aspect_ratio'),start,end,False)
    ev,g=read_arrays(root,'binary_deformation_events','events',('events',),start,end)
    assert g==geom
    mech,g=read_arrays(root,'binary_mechanical_par','mechanics',('force_step','intrinsic_speed','mechanical_velocity_parallel','shrinking_flag','is_round'),start,end)
    assert g==geom
    np.testing.assert_array_equal(frames['tic'],np.arange(start,end+1))
    np.testing.assert_array_equal(mech['force_step'],np.arange(start+1,end+1))
    assert all(frames[c].dtype==np.float64 for c in ('positions','phi','aspect_ratio'))
    _,cc=geometry_modules()
    b=order_budget(frames,ev['events'],start,stride)
    l=landmarks(frames,ev['events'],mech,geom,start,end,stride,cc)
    identity=dict(rho=float(run['rho']),seed=int(run['seed']))
    return b.assign(**identity),l.assign(**identity)
