#!/usr/bin/env python3
"""Read-only reduction of existing paired pilot: early mechanical response and transport.
Uses the previously validated force/cluster geometry. No new simulations.
"""
import argparse,csv,json,os,tempfile
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.spatial import cKDTree
from process_activity_pilot import START,END,N,DT,W,ARMS,blocks,need
from process_mechanical_collective import geometry,mi,tag_for

EARLY=500
LANDMARKS=np.array([0,1,2,5,10,20,50,100,150,200,300,400,500])
LAGS=(1,5,10,20)

def ratio(a,b): return float(a/b) if b else np.nan

def contacts(pos,phi,ar,L,area):
    # Same overlap expression and cutoff as geometry(); keep all phenotype pairs.
    r0=np.sqrt(area/np.pi)
    i,j=cKDTree(np.mod(pos[:,:2],L),boxsize=L).query_pairs(2*r0*np.sqrt(2.7)+1e-10,output_type='ndarray').T
    d=r0*r0*(ar+1/ar); w=d*(ar*ar-1)/(ar*ar+1); ds=d[i]+d[j]
    det=ds**2-(w[i]-w[j])**2-4*w[i]*w[j]*np.cos(phi[i]-phi[j])**2
    mx=(w[i]*np.cos(2*phi[i])+w[j]*np.cos(2*phi[j]))/ds
    my=(w[i]*np.sin(2*phi[i])+w[j]*np.sin(2*phi[j]))/ds
    x,y=mi(pos[i,:2]-pos[j,:2],L).T
    xi=np.exp(-ds/det*((1-mx)*x*x-2*my*x*y+(1+mx)*y*y))
    keep=xi>np.exp(-1.);return i[keep],j[keep]

def motion_rows(tag,net,path,E,change):
    # Arrays at integer times. Disjoint windows separately for each lag.
    rows=[]
    for lag in LAGS:
        for a in range(0,len(E)-lag,lag):
            b=a+lag; d=net[b]-net[a]; D=np.linalg.norm(d,axis=1); ell=path[b]-path[a]
            need(np.all(D<=ell+1e-8),'Net displacement exceeds path')
            same=change[b]==change[a]
            for name,mask in [('E_start',E[a]),('R_start',~E[a]),('E_persistent',E[a]&same),('R_persistent',~E[a]&same)]:
                n=int(mask.sum()); l=ell[mask]; q=D[mask]; mobile=l>1e-10
                rows.append(dict(tag,t_start=a,t_end=b,lag=lag,cohort=name,n=n,n_mobile=int(mobile.sum()),sum_net=float(q.sum()),sum_net2=float((q*q).sum()),sum_path=float(l.sum()),sum_eta=float((q[mobile]/l[mobile]).sum())))
    return rows

def process(task):
    r,out,visual=task;root=Path(r['data_dir']);tag=tag_for(r);beta=tag['beta'];nt=END-START+1
    # Events first; preserve sweep order and all accepted center shifts.
    events={};change=np.zeros((nt,N),np.uint8);death=np.zeros((nt,N),bool);birth=np.zeros(nt,int);de=np.zeros(nt,int)
    for a,b,z in blocks(root,'binary_deformation_events'):
        ev=z['events'];ev=ev[np.lexsort((ev['event_order'],ev['sweep_rank'],ev['step']))]
        for step in np.unique(ev['step']):
            k=int(step)-START; vv=ev[ev['step']==step];events[k]=vv
            d=vv[vv['event_type']==3];u=vv[vv['event_type']==1]
            death[k,d['cell_id']]=True;change[k,d['cell_id']]=1;change[k,u['cell_id']]=1;birth[k]=len(u);de[k]=len(d)
    # Only early microscopic configurations and integer-time cumulative integration displacements are retained.
    ep=np.empty((EARLY+1,N,2));eph=np.empty((EARLY+1,N));ear=np.empty((EARLY+1,N));pop=np.empty(nt,int)
    nw=(nt-1)//W;net=np.zeros((nw+1,N,2));path=np.zeros((nw+1,N));E=np.zeros((nw+1,N),bool);cum=np.zeros((N,2));dist=np.zeros(N);prev=None
    for a,b,z in blocks(root,'binary_pos_ar',False):
        p=z['positions'][:,:,:2];ph=z['phi'];ar=z['aspect_ratio'];L=float(z['side']);area=float(z['cell_area']);ks=z['tic']-START
        take=ks<=EARLY;ep[ks[take]]=p[take];eph[ks[take]]=ph[take];ear[ks[take]]=ar[take];pop[ks]=(ar>1.00001).sum(1)
        for row,k in enumerate(ks):
            if prev is not None:
                dp=mi(p[row]-prev,L)
                for ev in events.get(int(k),()):
                    if ev['event_type'] in (1,2,3):dp[int(ev['cell_id'])]-=mi(ev['position_after'][:2]-ev['position_before'][:2],L)
                cum+=dp;dist+=np.linalg.norm(dp,axis=1)
            prev=p[row].copy()
            if k%W==0:net[k//W]=cum;path[k//W]=dist;E[k//W]=ar[row]>1.00001
    np.testing.assert_array_equal(pop,pop[0]+np.cumsum(birth-de));need(pop[0]==r['n_elongated'] and pop[-1]==r['n_elongated_final'],'Manifest population mismatch')
    changes=np.cumsum(change,axis=0,dtype=np.int32)[::W];del change
    motion=motion_rows(tag,net,path,E,changes)
    # Force logs are evaluated after sweep k, and may trigger requests in sweep k+1.
    B=np.full((EARLY+1,N),np.nan);req=np.full(N,-1,int);initial=ear[0]>1.00001
    e0,br0,be0,nr0,ne0,lab0,sp0,*_=geometry(ep[0],eph[0],ear[0],L,area);np.testing.assert_array_equal(e0,initial);B[0,e0]=(br0+be0)[e0]
    for a,b,z in blocks(root,'binary_mechanical_par'):
        if a>START+EARLY:break
        k=z['force_step']-START;take=k<=EARLY;kk=k[take];em=~z['is_round'][take];ref=(z['reference_speed'] if 'reference_speed' in z else z['intrinsic_speed'])[take];u=z['mechanical_velocity_parallel'][take]
        np.testing.assert_array_equal(em,ear[kk]>1.00001);need(np.allclose(ref[em],1.),'Unexpected reference speed')
        B[kk]=np.divide(-u,ref,out=np.full_like(u,np.nan),where=em)
        q=z['requests'];q=q[(q['step']<=START+EARLY)]
        for row in q:
            i=int(row['cell_id']);kq=int(row['step'])-START
            if req[i]<0 or kq<req[i]:req[i]=kq
    np.testing.assert_array_equal(np.isfinite(B),ear>1.00001)
    first=np.where(death[:EARLY+1].any(0),np.argmax(death[:EARLY+1],axis=0),EARLY+1)
    kgrid=np.arange(EARLY+1)[:,None];alive=initial[None,:]&(kgrid<first[None,:]);cross=(B>=beta)&alive
    fc=np.where(cross.any(0),np.argmax(cross,axis=0),-1)
    initial_rows=[]
    for i in np.flatnonzero(initial):
        initial_rows.append(dict(tag,cell_id=int(i),B0=float(B[0,i]),BR0=float(br0[i]),BE0=float(be0[i]),round_contact=int(nr0[i]>0),size0=int(sp0[i]),first_cross_step=int(fc[i]),first_request_step=int(req[i]),first_contraction_step=int(first[i]) if first[i]<=EARLY else -1))
    # Follow the initial cohort. Conditional B quantiles only among original episodes still alive.
    early=[];visual_rows=[]
    for k in LANDMARKS:
        e,br,be,nr,ne,lab,sp,*_=geometry(ep[k],eph[k],ear[k],L,area)
        if visual:visual_rows.append((ep[k],eph[k],ear[k],br,be,sp,nr))
        for label,mask in [('below_half',initial&(B[0]<.5)),('between',initial&(B[0]>=.5)&(B[0]<1)),('above_one',initial&(B[0]>=1))]:
            at=mask&alive[k];vv=B[k,at];need(np.isfinite(vv).all(),'Nonfinite surviving B')
            early.append(dict(tag,step=int(k),t=k*DT,cohort=label,n_initial=int(mask.sum()),n_alive=int(at.sum()),n_crossed=int((mask&(fc>=0)&(fc<=k)).sum()),n_contracted=int((mask&(first<=k)).sum()),B_mean=float(vv.mean()) if len(vv) else np.nan,B_median=float(np.median(vv)) if len(vv) else np.nan,B_q90=float(np.quantile(vv,.9)) if len(vv) else np.nan))
    # Lagged neighbor loss: prior contact at a, neighbor contracts in (a,m], focal survives
    # and remains below threshold at m; outcome = first recorded crossing in (m,b] before first contraction.
    # Use exact parent/time/size/contact/B strata in the notebook; not a causal experiment.
    lagged=[]
    if beta==.5:
        for a in range(0,EARLY-20+1,10):
            mid=a+10;b=a+20
            e,br,be,nr,ne,lab,sp,*_=geometry(ep[a],eph[a],ear[a],L,area)
            i,j=contacts(ep[a],eph[a],ear[a],L,area)
            # Check adjacency against independently computed neighbor counts.
            degree=np.bincount(np.r_[i,j],minlength=N);np.testing.assert_array_equal(degree,nr+ne)
            lost=death[a+1:mid+1].any(0)&e;nl=np.zeros(N,int);np.add.at(nl,i,lost[j]);np.add.at(nl,j,lost[i]);
            eligible=initial&alive[mid]&(B[mid]<beta)&((fc<0)|(fc>mid))&(ne>0)
            outcome=(fc>mid)&(fc<=b); contracted=(first>mid)&(first<=b)
            # B at midpoint (after exposure), plus B at a as descriptive sensitivity.
            for size,sm in [('2-5',(sp>=2)&(sp<=5)),('6-20',(sp>=6)&(sp<=20)),('>20',sp>20),('1',sp==1)]:
                for contact in (0,1):
                    for bi,(lo,hi) in enumerate([(-np.inf,0),(0,.25),(.25,.5)]):
                        for exposure in (0,1):
                            mask=eligible&sm&((nr>0)==contact)&(B[mid]>=lo)&(B[mid]<hi)&((nl>0)==exposure)
                            if mask.any():lagged.append(dict(tag,step=a,size_group=size,round_contact=contact,B_bin=bi,neighbor_loss=exposure,n=int(mask.sum()),crossed=int(outcome[mask].sum()),contracted=int(contracted[mask].sum())))
    if visual:
        pp,ph,aa,br,be,sp,nr=map(np.asarray,zip(*visual_rows));fname=f'rho_{tag["rho"]:.2f}_seed_{tag["seed"]}_{tag["arm"]}.npz'
        np.savez_compressed(out/'visual'/fname,steps=LANDMARKS,positions=pp,phi=ph,ar=aa,BR=br,BE=be,polar_size=sp,round_neighbors=nr,B0=B[0],initial_E=initial,first_contraction=first,side=L,cell_area=area)
    print('validated',tag,flush=True)
    return initial_rows,early,lagged,motion

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--job',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--workers',type=int,default=12);a=p.parse_args()
    d=json.loads((a.job/'run_completed.json').read_text());runs=d['runs'];need(len(runs)==80 and d['all_final_populations_match'] and d['archived_control_validation_passed'] and d['completed_step']==END,'Invalid campaign')
    parents={(float(r['rho']),int(r['seed'])) for r in runs};need(len(parents)==16,'Expected 16 parents')
    for par in parents:need({r['arm'] for r in runs if (float(r['rho']),int(r['seed']))==par}==set(ARMS),'Missing arm')
    # Fixed selection from initial population, no outcome selection.
    chosen={(rho,int(max((r for r in runs if r['rho']==rho and r['arm']=='control'),key=lambda r:(r['n_elongated'],r['seed']))['seed'])) for rho in sorted({r['rho'] for r in runs})}
    out=a.out.resolve();need(not out.exists(),f'Refusing overwrite {out}');out.parent.mkdir(parents=True,exist_ok=True);tmp=Path(tempfile.mkdtemp(prefix=out.name+'.partial.',dir=out.parent));(tmp/'visual').mkdir()
    names=['initial_crossings','early_cohorts','lagged_neighbor_loss','transport_lags'];files=[(tmp/(n+'.csv')).open('w',newline='') for n in names];writers=[None]*len(names);counts=[0]*len(names)
    try:
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            for result in pool.map(process,[(r,tmp,(r['rho'],r['seed']) in chosen and r['arm'] in ('control','half_threshold','coupled_half')) for r in runs]):
                for j,rows in enumerate(result):
                    if not rows:continue
                    if writers[j] is None:writers[j]=csv.DictWriter(files[j],fieldnames=list(rows[0]));writers[j].writeheader()
                    writers[j].writerows(rows);files[j].flush();counts[j]+=len(rows)
    finally:
        for f in files:f.close()
    need(len(list((tmp/'visual').glob('*.npz')))==6,'Missing visual cases')
    (tmp/'_SUCCESS.json').write_text(json.dumps(dict(source=str(a.job),n_runs=len(runs),N=N,dt=DT,early_steps=EARLY,lags=LAGS,counts=dict(zip(names,counts)),visual_parents=sorted(chosen)),indent=2)+'\n');tmp.rename(out);print('SUCCESS',out,flush=True)
if __name__=='__main__':main()
