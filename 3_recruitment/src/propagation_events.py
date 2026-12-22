"""Exact pre-birth geometry of subsequent births in the existing focal cohorts."""
import numpy as np
import pandas as pd
from .recruitment import read_arrays,is_round
from .local_geometry import geometry_modules,pre_call_states
from .dynamic_space import relative,opportunity,sweep_states
from .active_propagation import displacement_path

COLS=['step','cell_id','neighbor_id','target_step','target_rank','sector','delay','advance','relative_advance','birth_cos','current_cos','other_local_cos','other_local_order','n_other_E','q_real','q_frozen','score_real','score_frozen','focal_score_real','focal_score_frozen','focal_distance','frozen_distance','same_episode','frozen_collision','winner_cos_real','winner_cos_frozen']


def event_key(e):
    return int(e['step']),int(e['sweep_rank'])


def scores(i, p, f, a, theta, side,r0,eo):
    """Maximum overlap of the actual trial angle and individual overlaps."""
    dr=relative(p[i,:2],p[:,:2],side)/r0
    mask=(np.sum(dr*dr,axis=1)<=(eo.RANGE+eo.SHIFT+1e-8)**2)
    mask[i]=False
    out=np.zeros(len(a))
    if mask.any():
        aa=np.sqrt(a[mask]); ex,_=eo.geometry([theta],dr[mask],aa,1/aa,f[mask])
        out[mask]=np.exp(-ex[:,0])
    return out


def winner(i,p,f,a,reference,side,r0,eo):
    dr=relative(p[i,:2],p[:,:2],side)/r0
    mask=np.sum(dr*dr,axis=1)<=(eo.RANGE+eo.SHIFT+1e-8)**2
    mask[i]=False
    aa=np.sqrt(a[mask])
    return eo.trial(dr[mask],aa,1/aa,f[mask],reference)[2]


def measure_pairs(frames,events,anchors,neighbors,start,geom,eo):
    side,area=geom;r0=np.sqrt(area/np.pi)
    p,f,a=(frames[x] for x in ('positions','phi','aspect_ratio'))
    births=events[events['event_type']==1]
    lookup={(int(e['step']),int(e['cell_id'])):e for e in births}
    contractions={}
    for e in events[events['event_type']==3]:contractions.setdefault(int(e['cell_id']),[]).append(event_key(e))
    pairs=neighbors[(neighbors.lag_steps==0)&neighbors.neighbor_birth_lag.notna()]
    targets={}
    for row in pairs.itertuples(index=False):
        k,i,j=int(row.step),int(row.cell_id),int(row.neighbor_id)
        source=lookup[k,i];target=lookup[k+int(row.neighbor_birth_lag)-1,j]
        assert event_key(source)<event_key(target)
        # Validate the source cohort's first later birth, and never use a reactivated focal.
        deaths=contractions.get(i,[])
        alive=not any(event_key(source)<x<event_key(target) for x in deaths)
        targets.setdefault(int(target['step']),{}).setdefault(int(target['sweep_rank']),[]).append((row,source,target,alive))
    result=[]
    for step,groups in sorted(targets.items()):
        lo,hi=np.searchsorted(events['step'],[step,step+1]);off=step-1-start
        for rank,(pp,ff,aa,_) in zip(sorted(groups),pre_call_states(p[off],f[off],a[off],events[lo:hi],sorted(groups))):
            # Multiple sampled focals may point to this exact target. Keep links; report multiplicity.
            row0,_,target,_=groups[rank][0];j=int(target['cell_id']);theta=float(target['phi_after'])
            np.testing.assert_array_equal(pp[j],target['position_before']);assert is_round(aa[j])
            sr=scores(j,pp,ff,aa,theta,side,r0,eo);q=opportunity(j,pp,ff,aa,side,r0,eo)
            assert sr.max()<=eo.XI+1e-9 and q>0,(step,j,sr.max(),q)
            for row,source,target,alive in groups[rank]:
                i=int(source['cell_id']);k=int(source['step']);angle=float(source['phi_after']);e=np.array([np.cos(angle),np.sin(angle)])
                dr=relative(pp[:,:2],pp[j,:2],side)/r0;dist=np.linalg.norm(dr,axis=1)
                mask=(dist<=4)&(~is_round(aa));mask[[i,j]]=False
                pol=np.array([np.cos(ff[mask]).sum(),np.sin(ff[mask]).sum()]);norm=np.linalg.norm(pol)
                local=float(pol@np.array([np.cos(theta),np.sin(theta)])/norm) if norm>1e-12 else np.nan
                rec=dict(step=k,cell_id=i,neighbor_id=j,target_step=step,target_rank=rank,sector=row.sector,delay=(step-k)*.01,birth_cos=float(np.cos(theta-angle)),q_real=q,score_real=sr.max(),same_episode=alive,n_other_E=int(mask.sum()),other_local_cos=local,other_local_order=norm/mask.sum() if mask.any() else np.nan)
                if alive:
                    assert not is_round(aa[i]); frozen=pp.copy();frozen[i]=source['position_after']
                    sf=scores(j,frozen,ff,aa,theta,side,r0,eo);qf=opportunity(j,frozen,ff,aa,side,r0,eo)
                    # Check focal placement itself for artificial overlap with other cells (current shape).
                    # Use Gaussian exponent for two current ellipses, without a trial shift.
                    delta=relative(frozen[i,:2],frozen[:,:2],side)/r0
                    dj=aa+1/aa; w=aa-1/aa; ds=dj[i]+dj
                    beta=ds**2-(w[i]-w)**2-4*w[i]*w*np.cos(ff[i]-ff)**2
                    mx=(w[i]*np.cos(2*ff[i])+w*np.cos(2*ff))/ds
                    my=(w[i]*np.sin(2*ff[i])+w*np.sin(2*ff))/ds
                    ex=ds/beta*((1-mx)*delta[:,0]**2+(1+mx)*delta[:,1]**2-2*my*delta[:,0]*delta[:,1])
                    overlap=np.exp(-ex);overlap[i]=0
                    path=displacement_path(source['position_after'][:2],p[k-start:off+1,i,:2],side)
                    shift=(path[-1] if len(path) else np.zeros(2))+relative(pp[i,:2],p[off,i,:2] if step>k else source['position_after'][:2],side)
                    # Target remains round since the source visit, so no deformation jumps.
                    before,after,_,_=sweep_states(p[k-start-1],f[k-start-1],a[k-start-1],events[events['step']==k],int(source['sweep_rank']))
                    pathj=displacement_path(after[0][j,:2],p[k-start:off+1,j,:2],side)
                    dj_move=(pathj[-1] if len(pathj) else np.zeros(2))+relative(pp[j,:2],p[off,j,:2] if step>k else after[0][j,:2],side)
                    rec.update(advance=float(shift@e/r0),relative_advance=float((shift-dj_move)@e/r0),current_cos=float(np.cos(theta-ff[i])),q_frozen=qf,score_frozen=sf.max(),focal_score_real=sr[i],focal_score_frozen=sf[i],focal_distance=dist[i],frozen_distance=np.linalg.norm(relative(frozen[i,:2],pp[j,:2],side))/r0,frozen_collision=float(overlap.max()),winner_cos_real=winner(j,pp,ff,aa,angle,side,r0,eo),winner_cos_frozen=winner(j,frozen,ff,aa,angle,side,r0,eo))
                result.append(rec)
    return pd.DataFrame(result,columns=COLS)


def process_run(run,anchors,neighbors):
    start,end=int(run['start']),int(run['end']);root=run['path']
    frames,geom=read_arrays(root,'binary_pos_ar','frames',('tic','positions','phi','aspect_ratio'),start,end,False)
    ev,g=read_arrays(root,'binary_deformation_events','events',('events',),start,end);assert g==geom
    np.testing.assert_array_equal(frames['tic'],np.arange(start,end+1))
    eo,_=geometry_modules()
    return measure_pairs(frames,ev['events'],anchors,neighbors,start,geom,eo).assign(rho=float(run['rho']),seed=int(run['seed']))


def render_example(run,row):
    """Actual trajectory snapshots, in a fixed periodic window around source birth."""
    import matplotlib.pyplot as plt
    from matplotlib.collections import PatchCollection
    from matplotlib.patches import Ellipse
    start,end=int(run['start']),int(run['end']);root=run['path']
    frames,geom=read_arrays(root,'binary_pos_ar','frames',('tic','positions','phi','aspect_ratio'),start,end,False)
    ev,g=read_arrays(root,'binary_deformation_events','events',('events',),start,end);assert g==geom
    p,f,a=(frames[x] for x in ('positions','phi','aspect_ratio'));events=ev['events'];side,area=geom;r0=np.sqrt(area/np.pi)
    k,i,j,t,rank=map(int,[row.step,row.cell_id,row.neighbor_id,row.target_step,row.target_rank])
    src=events[(events['step']==k)&(events['cell_id']==i)&(events['event_type']==1)][0]
    before,after,_,_=sweep_states(p[k-start-1],f[k-start-1],a[k-start-1],events[events['step']==k],int(src['sweep_rank']))
    b2,a2,_,_=sweep_states(p[t-start-1],f[t-start-1],a[t-start-1],events[events['step']==t],rank)
    mid=(k+t-1)//2;midstate=(p[mid-start],f[mid-start],a[mid-start])
    states=[before,after,midstate,b2,a2];titles=['Before focal birth','After focal birth',f't = {(mid-k+1)*.01:.2f}',f'Before neighbor birth\nt = {(t-k)*.01:.2f}','After neighbor birth']
    center=before[0][i,:2];half=max(5.,np.max(np.abs(relative(b2[0][[i,j],:2],center,side)/r0))+2.5)
    fig,axes=plt.subplots(1,5,figsize=(15,3.2),layout='constrained')
    for ax,(xy,phi,ar),title in zip(axes,states,titles):
        xy=relative(xy[:,:2],center,side)/r0;patches=[];colors=[];edges=[]
        for z in np.flatnonzero((np.abs(xy)<=half+2).all(axis=1)):
            patches.append(Ellipse(xy[z],2*np.sqrt(ar[z]),2/np.sqrt(ar[z]),angle=np.rad2deg(phi[z])))
            colors.append('tab:orange' if z==i else 'tab:blue' if z==j else '.82' if is_round(ar[z]) else '.52');edges.append('k' if z in (i,j) else '.65')
        ax.add_collection(PatchCollection(patches,facecolors=colors,edgecolors=edges,linewidths=.5))
        for z in (i,j):
            if not is_round(ar[z]):ax.arrow(*xy[z],.9*np.cos(phi[z]),.9*np.sin(phi[z]),width=.05,color='k',length_includes_head=True)
        ax.set(xlim=(-half,half),ylim=(-half,half),aspect='equal',title=title,xticks=[],yticks=[])
    fig.suptitle(f'ρ={run["rho"]:.2f} — focal (orange), subsequent birth (blue); fixed spatial window')
    return fig
