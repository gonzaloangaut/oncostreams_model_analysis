#!/usr/bin/env python3
"""Additional read-only reduction of the paired pilot. Requires NumPy and SciPy.
Geometry/force kernel mirrors the archived simulator; validate against force logs.
"""
import argparse, json, os, shutil, tempfile
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from process_activity_pilot import START, END, N, DT, W, ARMS, blocks, need, write_csv


def mi(x,L): return x-L*np.rint(x/L)

def geometry(pos,phi,ar,L,area):
    """Same overlap cutoff, kRep, bExp, lambda_core and polar angle as campaign."""
    n=len(ar); E=ar>1.00001; r0=np.sqrt(area/np.pi)
    ij=cKDTree(np.mod(pos[:,:2],L),boxsize=L).query_pairs(2*r0*np.sqrt(2.7)+1e-10,output_type='ndarray')
    i,j=ij.T; d=r0*r0*(ar+1/ar); a=(ar*ar-1)/(ar*ar+1); w=d*a
    ds=d[i]+d[j]; delta=phi[i]-phi[j]; cd=np.cos(delta)
    det=ds**2-(w[i]-w[j])**2-4*w[i]*w[j]*cd**2
    mx=(w[i]*np.cos(2*phi[i])+w[j]*np.cos(2*phi[j]))/ds
    my=(w[i]*np.sin(2*phi[i])+w[j]*np.sin(2*phi[j]))/ds
    x,y=mi(pos[i,:2]-pos[j,:2],L).T
    cx=(1-mx)*x-my*y; cy=(1+mx)*y-my*x
    xi=np.exp(-ds/det*(x*cx+y*cy)); keep=xi>np.exp(-1.)
    i,j,cd,ds,det,cx,cy,xi=[z[keep] for z in (i,j,cd,ds,det,cx,cy,xi)]
    # Repulsive force vector on i; opposite on j. Longitudinal mobility is eigenvalue mP.
    power=xi**3; amp=1+np.minimum(power,np.nextafter(1.,0.))/(1-np.minimum(power,np.nextafter(1.,0.)))
    k=2*2.5*3*power*ds/det*amp; fx=k*cx; fy=k*cy
    mp=np.zeros(n); q=ar[E]; mp[E]=(3*q/4)/(r0*np.sqrt(q))*(q/(1-q*q)+(2*q*q-1)/(q*q-1)**1.5*np.log(q+np.sqrt(q*q-1)))
    bi=-mp[i]*(fx*np.cos(phi[i])+fy*np.sin(phi[i])); bj=mp[j]*(fx*np.cos(phi[j])+fy*np.sin(phi[j]))
    # v_ref=1 for AR=2.7. Round cells have undefined B, not used in reductions.
    br=np.zeros(n); be=np.zeros(n); nr=np.zeros(n,dtype=int); ne=np.zeros(n,dtype=int)
    for u,v,b in ((i,j,bi),(j,i,bj)):
        np.add.at(br,u,b*(~E[v])); np.add.at(be,u,b*E[v]); np.add.at(nr,u,~E[v]); np.add.at(ne,u,E[v])
    def components(mask):
        u,v=i[mask],j[mask]; mat=coo_matrix((np.ones(len(u),dtype=np.int8),(u,v)),shape=(n,n)).tocsr()
        _,lab=connected_components(mat,directed=False); sizes=np.bincount(lab)[lab]; sizes[~E]=0
        return lab,sizes
    ee=E[i]&E[j]; lp,sp=components(ee&(cd>=np.cos(np.pi/4))); _,sn=components(ee&(np.abs(cd)>=np.cos(np.pi/4))); _,ss=components(ee)
    return E,br,be,nr,ne,lp,sp,sn,ss

def mean(x): return float(np.mean(x)) if len(x) else float('nan')
def ratio(a,b): return float(a/b) if b else float('nan')
def tag_for(r): return dict(rho=float(r['rho']),seed=int(r['seed']),arm=r['arm'],alpha=float(r['alpha']),beta=float(r['beta']))

def process(r):
    root=Path(r['data_dir']); tag=tag_for(r); alpha,beta=tag['alpha'],tag['beta']; nt=END-START+1; nw=(nt-1)//W
    pos=np.empty((nt,N,2)); phi=np.empty((nt,N)); ar=np.empty((nt,N)); L=area=None
    for a,b,z in blocks(root,'binary_pos_ar',False):
        sl=slice(a-START,b-START+1); pos[sl]=z['positions'][:,:,:2]; phi[sl]=z['phi']; ar[sl]=z['aspect_ratio']; L=float(z['side']); area=float(z['cell_area'])
    E=ar>1.00001; pop=E.sum(1)
    need(pop[0]==r['n_elongated'] and pop[-1]==r['n_elongated_final'],'Population mismatch')
    events={}; deaths=np.zeros((nt,N),dtype=bool); births=np.zeros(nt,int); de=np.zeros(nt,int)
    for a,b,z in blocks(root,'binary_deformation_events'):
        ev=z['events']; ev=ev[np.lexsort((ev['event_order'],ev['sweep_rank'],ev['step']))]
        for step in np.unique(ev['step']):
            k=int(step)-START; v=ev[ev['step']==step]; events[k]=v
            dead=v[v['event_type']==3]; deaths[k,dead['cell_id']]=True; de[k]=len(dead); births[k]=np.sum(v['event_type']==1)
    np.testing.assert_array_equal(pop,pop[0]+np.cumsum(births-de))
    # True integration displacement, excluding accepted deformation center shifts.
    dp=mi(pos[1:]-pos[:-1],L)
    for k,ev in events.items():
        for z in ev:
            if z['event_type'] in (1,2,3): dp[k-1,int(z['cell_id'])]-=mi(z['position_after'][:2]-z['position_before'][:2],L)
    speed=np.linalg.norm(dp,axis=2)/DT; ve=E[1:]; v=dp/DT
    # Sum of actual integration velocities over all cells / E cells. Never use alpha*v0 as denominator.
    # Recorded flags at force step k trigger requests in sweep k+1.
    # Retain per-step aggregate for early quench, plus per-window histogram and requests.
    bins=np.r_[-np.inf,np.arange(-2.,2.0001,.05),np.inf]
    hist=np.zeros((nw,len(bins)-1),int); mech=np.zeros((nt,6),int); rq=np.zeros((nt,3),int); maxerr=0.; maxvelerr=0.
    checksteps={1,2,5,10,20,50,100,500,1000,2000,5000,10000}
    for a,b,z in blocks(root,'binary_mechanical_par'):
        k=z['force_step']-START; ref=z['reference_speed'] if 'reference_speed' in z else z['intrinsic_speed']; u=z['mechanical_velocity_parallel']; em=~z['is_round']; flag=z['shrinking_flag']
        np.testing.assert_array_equal(em,E[k]); need(np.allclose(ref[em],1.,atol=1e-12),'Unexpected E reference speed')
        B=np.divide(-u,ref,out=np.zeros_like(u),where=em); np.testing.assert_array_equal(flag,em&(beta*ref+u<=0))
        for j,mask in enumerate((em,em&(B>=.5),em&(B>=1),em&(B>=beta),em&(B>=alpha),flag)):
            mech[k,j]=mask.sum(1)
        for win in np.unique((k-1)//W):
            use=(k-1)//W==win; hist[win]+=np.histogram(B[use][em[use]],bins=bins)[0]
        q=z['requests']; ix=q['step']-START; np.add.at(rq[:,0],ix,1); np.add.at(rq[:,1],ix,q['accepted'].astype(int)); np.add.at(rq[:,2],ix,(~q['accepted']).astype(int))
        for row,kk in enumerate(k):
            if kk not in checksteps: continue
            # Rebuild exact post-sweep, pre-integration state from prior snapshot and event log.
            p0=pos[kk-1].copy(); ph0=phi[kk-1].copy(); ar0=ar[kk-1].copy()
            for ev in events.get(int(kk),[]):
                c=int(ev['cell_id']); p0[c]=ev['position_after'][:2]; ph0[c]=ev['phi_after']; ar0[c]=ev['ar_after']
            ee,br,be,*_=geometry(p0,ph0,ar0,L,area); np.testing.assert_array_equal(ee,em[row]); calc=br+be
            if ee.any():
                err=np.max(np.abs(calc[ee]-B[row,ee])); maxerr=max(maxerr,float(err)); np.testing.assert_allclose(calc[ee],B[row,ee],rtol=2e-8,atol=2e-8,err_msg=f'Force reconstruction {tag} step {kk}')
                projected=np.sum(v[kk-1,ee]*np.column_stack((np.cos(ph0[ee]),np.sin(ph0[ee]))),axis=1)
                expected=alpha-B[row,ee]; maxvelerr=max(maxvelerr,float(np.max(np.abs(projected-expected)))); np.testing.assert_allclose(projected,expected,rtol=2e-7,atol=2e-7,err_msg='Displacement minus deformation shift')
    np.testing.assert_array_equal(rq[:,1],de)
    # Initial snapshot geometry (NOT the previous cached force/flag). Per-cell first contraction.
    e0,br,be,nr,ne,lab,sp,sn,ss=geometry(pos[0],phi[0],ar[0],L,area)
    initial_lab=lab.copy(); initial_size=sp.copy(); initial_big=e0&(initial_size>=6)
    first=np.where(deaths.any(0),np.argmax(deaths,axis=0)*DT,np.nan)
    init=[dict(tag,cell_id=int(i),x=float(pos[0,i,0]),y=float(pos[0,i,1]),phi=float(phi[0,i]),side=L,cell_area=area,B=float(br[i]+be[i]),B_R=float(br[i]),B_E=float(be[i]),n_R=int(nr[i]),n_E_neighbors=int(ne[i]),polar_size=int(sp[i]),spatial_size=int(ss[i]),first_contraction=float(first[i])) for i in np.flatnonzero(e0)]
    early=[dict(tag,step=k,t=k*DT,n_E=int(pop[k]),births=int(births[k]),deaths=int(de[k]),requests=int(rq[k,0]),accepted=int(rq[k,1]),rejected=int(rq[k,2]),mechanical_E=int(mech[k,0]),B_ge_05=int(mech[k,1]),B_ge_1=int(mech[k,2]),B_ge_beta=int(mech[k,3]),nonpositive=int(mech[k,4]),initial_E_contracted=int(np.sum(e0&np.isfinite(first)&(first<=k*DT)))) for k in range(1,501)]
    hrows=[]; motion=[]; collective=[]; groups=[]
    for win in range(nw):
        sl=slice(win*W,(win+1)*W); e=ve[sl]; vv=v[sl]; spd=speed[sl]; es=e.sum(); rs=e.size-es; vsum=(vv*e[:,:,None]).sum(axis=1); mag=(spd*e).sum(axis=1)
        motion.append(dict(tag,t_start=win*W*DT,t_end=(win+1)*W*DT,E_samples=int(es),R_samples=int(rs),speed_E=ratio((spd*e).sum(),es),speed_R=ratio((spd*~e).sum(),rs),speed_all=mean(spd.ravel()),coherence_E=ratio(np.linalg.norm(vsum,axis=1).sum(),mag.sum()),transport_E=ratio(np.linalg.norm(vsum,axis=1).sum(),e.size),requests=int(rq[win*W+1:(win+1)*W+1,0].sum())))
        for j,c in enumerate(hist[win]): hrows.append(dict(tag,t_start=win*W*DT,lo=float(bins[j]),hi=float(bins[j+1]),count=int(c)))
    for k in sorted(set(range(0,nt,W))|{1,2,5,10,20,50}):
        e,br,be,nr,ne,lab,sp,sn,ss=geometry(pos[k],phi[k],ar[k],L,area); ids=np.flatnonzero(e); n=len(ids); B=br+be
        psize=sp[ids]; cids=lab[ids]; vals=np.unique(cids); nextk=min(k+W,nt-1); outcome=deaths[k+1:nextk+1].any(0) if k<nt-1 else None
        if k>0:
            vel=v[k-1]; sc=speed[k-1]; normsum=0.; abs_sum=0.; cluster_cells=0; cluster_vsum=0.
            for cl in vals:
                u=ids[cids==cl]
                if len(u)<6: continue
                cluster_cells+=len(u); normsum+=np.linalg.norm(vel[u].sum(0)); abs_sum+=sc[u].sum(); cluster_vsum+=np.linalg.norm(vel[u].sum(0))
            coh=ratio(normsum,abs_sum); cv=ratio(cluster_vsum,cluster_cells)
        else: coh=cv=float('nan')
        still=e0&e&(~np.isfinite(first)|(first>k*DT)); retained=0
        for cl in np.unique(initial_lab[initial_big]):
            members=still&(initial_lab==cl); counts=np.unique(lab[members],return_counts=True)[1]
            if len(counts): retained+=counts.max()
        collective.append(dict(tag,t=k*DT,n_E=n,initial_episode_fraction=ratio(still.sum(),e0.sum()),initial_cluster_retention_6=ratio(retained,initial_big.sum()),P_E=mean(np.array([abs(np.exp(1j*phi[k,ids]).mean())])) if n else np.nan,S_E=abs(np.exp(2j*phi[k,ids]).mean()) if n else np.nan,polar_max=int(psize.max()) if n else 0,nematic_max=int(sn[ids].max()) if n else 0,spatial_max=int(ss[ids].max()) if n else 0,polar_weighted_size=mean(psize),fraction_in_6=mean(psize>=6),fraction_in_21=mean(psize>=21),n_polar_components=len(vals),cluster_coherence_6=coh,cluster_speed_6=cv))
        for label,sz in [('1',sp==1),('2-5',(sp>=2)&(sp<=5)),('6-20',(sp>=6)&(sp<=20)),('>20',sp>20)]:
            for contact in ('all','no_round_contact','round_contact'):
                mask=e&sz
                if contact=='no_round_contact': mask &= nr==0
                if contact=='round_contact': mask &= nr>0
                c=int(mask.sum())
                if not c: continue
                groups.append(dict(tag,t=k*DT,size_group=label,contact=contact,n=c,B_sum=float(B[mask].sum()),BR_sum=float(br[mask].sum()),BE_sum=float(be[mask].sum()),B_ge_05=int(np.sum(B[mask]>=.5)),B_ge_1=int(np.sum(B[mask]>=1)),B_mid=int(np.sum((B[mask]>=.5)&(B[mask]<1))),next_contracted=int(outcome[mask].sum()) if outcome is not None else -1,followup=(nextk-k)*DT))
    print('validated',tag,'max B error',maxerr,'max velocity error',maxvelerr,flush=True)
    return init,early,hrows,motion,collective,groups,dict(tag,max_B_error=maxerr,max_velocity_error=maxvelerr,force_landmarks=len(checksteps))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--job',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--workers',type=int,default=12);a=p.parse_args()
    d=json.loads((a.job/'run_completed.json').read_text()); runs=d['runs'];need(len(runs)==80 and d['all_final_populations_match'] and d['archived_control_validation_passed'],'Invalid campaign')
    out=a.out.resolve(); need(not out.exists(),f'Refusing overwrite {out}'); out.parent.mkdir(parents=True,exist_ok=True); tmp=Path(tempfile.mkdtemp(prefix=out.name+'.partial.',dir=out.parent)); names=['initial_cells','early_steps','B_histograms','motion_windows','collective','cluster_mechanics','validation']; acc=[[] for _ in names]
    # Write per-run shards to avoid accumulating histogram rows in RAM and preserve partial work.
    import csv
    files=[(tmp/(name+'.csv')).open('w',newline='') for name in names]; writers=[None]*len(names); totals=[0]*len(names)
    try:
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            for result in pool.map(process,runs):
                for i,rows in enumerate(result):
                    if isinstance(rows,dict): rows=[rows]
                    if not rows: continue
                    if writers[i] is None:
                        writers[i]=csv.DictWriter(files[i],fieldnames=list(rows[0])); writers[i].writeheader()
                    writers[i].writerows(rows); files[i].flush(); totals[i]+=len(rows)
    finally:
        for f in files: f.close()
    (tmp/'_SUCCESS.json').write_text(json.dumps(dict(source=str(a.job),n_runs=len(runs),counts=dict(zip(names,totals)),N=N,dt=DT,cluster_overlap=float(np.exp(-1)),polar_angle_deg=45,force_validation='reconstructed post-sweep geometry vs logged B at 12 force landmarks per run'),indent=2)+'\n'); tmp.rename(out); print('SUCCESS',out,flush=True)
if __name__=='__main__': main()
