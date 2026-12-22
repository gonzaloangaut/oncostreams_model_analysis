#!/usr/bin/env python3
"""Validate and reduce job 450387. Requires only NumPy. No simulator imports."""
import argparse, csv, hashlib, json, os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
START, END, N, DT, W = 200000, 210000, 1000, .01, 100
ARMS = {'control':(1.,1.), 'half_motion':(.5,1.), 'no_motion':(0.,1.), 'half_threshold':(1.,.5), 'coupled_half':(.5,.5)}
COUNTS = ('round_sweep_visits','elliptical_sweep_visits','round_elongation_attempts','round_elongation_proposals','round_elongation_valid_proposals','round_elongation_successes','elliptical_elongation_attempts','elliptical_elongation_proposals','elliptical_elongation_valid_proposals','elliptical_elongation_successes','contraction_requests','contraction_events','contraction_overlap_rejections')
EVENTS = ('unused','round_elongation','elliptical_elongation','contraction_accepted','contraction_rejected')

def need(ok,msg):
    if not ok: raise ValueError(msg)

def blocks(root, stream, interval=True):
    paths=sorted((root/stream).rglob('*.npz'))
    need(bool(paths),f'Missing {stream}: {root}')
    prev=START if interval else START-1
    for p in paths:
        with np.load(p,allow_pickle=False) as z:
            np.testing.assert_array_equal(z['cell_id'],np.arange(N),err_msg=str(p))
            need(float(z['delta_t'])==DT,f'Wrong dt: {p}')
            if interval:
                a,b=int(z['tic_start']),int(z['tic_end'])
            else:
                steps=z['tic'];a,b=int(steps[0]),int(steps[-1]);np.testing.assert_array_equal(steps,np.arange(a,b+1))
            need(a==prev+1 and a<=b<=END,f'Gap/overlap: {p}')
            prev=b
            yield a,b,z
    need(prev==END,f'Truncated {stream}: {root}')

def process(task):
    r,out,visual=task; root=Path(r['data_dir']); out=Path(out)
    rho,seed,arm=float(r['rho']),int(r['seed']),r['arm']; alpha,beta=ARMS[arm]
    need((r['alpha'],r['beta'])==(alpha,beta), 'Wrong arm parameters')
    tag=dict(rho=rho,seed=seed,arm=arm,alpha=alpha,beta=beta)
    nw=(END-START)//W; nt=END-START+1
    pop=np.empty(nt,dtype=int); pol=np.full(nt,np.nan); nem=pol.copy(); pn=np.empty(nt)
    vpos=[];vphi=[];var=[];vstep=[]; initial_hash=None
    for a,b,z in blocks(root,'binary_pos_ar',False):
        sl=slice(a-START,b-START+1); ar=z['aspect_ratio']; ph=z['phi']; pos=z['positions']; e=~np.isclose(ar,1.,rtol=0,atol=1e-8)
        need(np.isfinite(ar).all() and np.isfinite(ph).all() and np.isfinite(pos).all(),'Invalid frames')
        need(np.all(np.isclose(ar,1.,rtol=0,atol=1e-8)|np.isclose(ar,2.7,rtol=0,atol=1e-8)),'Unexpected phenotype AR')
        pop[sl]=n=e.sum(axis=1)
        z1=np.abs((e*np.exp(1j*ph)).sum(axis=1));z2=np.abs((e*np.exp(2j*ph)).sum(axis=1))
        pol[sl]=np.divide(z1,n,out=np.full(len(n),np.nan),where=n>0); nem[sl]=np.divide(z2,n,out=np.full(len(n),np.nan),where=n>0);pn[sl]=z1/N
        if a==START:
            h=hashlib.sha256()
            for x in (pos[0],ph[0],ar[0],z['side'],z['cell_area']): h.update(np.asarray(x,dtype='<f8').tobytes())
            initial_hash=h.hexdigest();side=float(z['side']);area=float(z['cell_area'])
        if visual:
            keep=(z['tic']-START)%W==0
            vstep.extend(z['tic'][keep]);vpos.extend(pos[keep]);vphi.extend(ph[keep]);var.extend(ar[keep])
    need(pop[0]==r['n_elongated'] and pop[-1]==r['n_elongated_final'],'Population disagrees with report')
    # Accepted events occur in sweep k, before integration k. Snapshot k is after that sweep.
    birth=np.zeros(nt,dtype=int);death=birth.copy(); counts=np.zeros((nw,len(COUNTS)),dtype=np.int64)
    evcounts=np.zeros((nw,5),dtype=np.int64); per_event=np.zeros((N,5),dtype=np.int64);per_count=np.zeros((N,len(COUNTS)),dtype=np.int64)
    for a,b,z in blocks(root,'binary_deformation_events'):
        need(tuple(z['event_type_names'])==EVENTS,'Unexpected event labels'); ev=z['events'];s=ev['step']-START;typ=ev['event_type'].astype(int)
        need(np.all((s>=a-START)&(s<=b-START)) and np.all((typ>=1)&(typ<=4)),'Bad event block')
        np.add.at(evcounts,((s-1)//W,typ),1);np.add.at(per_event,(ev['cell_id'],typ),1)
        before=np.isclose(ev['ar_before'],1.,rtol=0,atol=1e-8);after=np.isclose(ev['ar_after'],1.,rtol=0,atol=1e-8)
        need(np.array_equal(before&~after,typ==1) and np.array_equal(~before&after,typ==3),'Event morphology/type mismatch')
        np.add.at(birth,s[typ==1],1);np.add.at(death,s[typ==3],1)
    np.testing.assert_array_equal(pop,pop[0]+np.cumsum(birth-death),err_msg='Event population balance per integration step')
    for a,b,z in blocks(root,'binary_deformation_counts'):
        need(tuple(z['count_names'])==COUNTS,'Unexpected count labels'); c=z['counts'].astype(np.int64)
        need((a-START-1)%W==0 and b-a+1==W,'Unexpected count cadence');counts[(a-START-1)//W]=c.sum(axis=0);per_count+=c
    for k,j in [(1,5),(2,9),(3,11),(4,12)]:
        np.testing.assert_array_equal(evcounts[:,k],counts[:,j]);np.testing.assert_array_equal(per_event[:,k],per_count[:,j])
    np.testing.assert_array_equal(counts[:,10],counts[:,11]+counts[:,12])
    # Phenotype exposure at the beginning of each deformation sweep.
    es=pop[:-1].reshape(nw,W).sum(axis=1);rs=N*W-es
    np.testing.assert_array_equal(counts[:,0],rs);np.testing.assert_array_equal(counts[:,1],es)
    for a,b,z in blocks(root,'binary_deformation_sweeps'):
        np.testing.assert_array_equal(z['sweep_step'],np.arange(a,b+1));need(np.all(z['elongation_enabled']),'Sleeping elongation sweeps')
    # Force-step samples are not contraction requests: requests are evaluated in next sweep.
    mech=np.zeros((nw,7),dtype=np.int64); req=np.zeros((nw,2),dtype=np.int64)
    for a,b,z in blocks(root,'binary_mechanical_par'):
        f=z['force_step'];np.testing.assert_array_equal(f,np.arange(a,b+1));schema=int(z['schema_version']);need(schema==int(r['mechanical_schema']),'Wrong mechanical schema')
        ref=z['reference_speed'] if schema==2 else z['intrinsic_speed'];u=z['mechanical_velocity_parallel'];e=~z['is_round']; flag=z['shrinking_flag']
        if schema==2:
            need((float(z['alpha']),float(z['beta']))==(alpha,beta),'Wrong intervention scales');np.testing.assert_array_equal(z['active_speed'],alpha*ref);np.testing.assert_array_equal(z['threshold_speed'],beta*ref)
        np.testing.assert_array_equal(flag,e&(beta*ref+u<=0))
        valid=e&(ref>0)&np.isfinite(ref)&np.isfinite(u);B=np.divide(-u,ref,out=np.zeros_like(u),where=valid)
        ix=(f-START-1)//W
        vals=[e,valid,flag,valid&(B>=.5),valid&(B>=.9),valid&(B>=1),valid&(alpha*ref+u<=0)]
        for j,v in enumerate(vals): np.add.at(mech[:,j],ix,v.sum(axis=1))
        q=z['requests'];si=q['step']-START-1
        need(np.all((si>=0)&(si<END-START)),'Request outside segment')
        np.add.at(req[:,0],si//W,1);np.add.at(req[:,1],si//W,q['accepted'].astype(int))
    np.testing.assert_array_equal(req[:,0],counts[:,10]);np.testing.assert_array_equal(req[:,1],counts[:,11])
    rows=[]
    for i in range(nw):
        a=i*W;b=a+W
        row=dict(tag, t_start=a*DT,t_end=b*DT,n_E_start=int(pop[a]),n_E_end=int(pop[b]),f_E_mean=float(pop[a:b].mean()/N),P_E_start=float(pol[a]),P_N_start=float(pn[a]),S_E_start=float(nem[a]),exposure_R=float(rs[i]*DT),exposure_E=float(es[i]*DT),births=int(birth[a+1:b+1].sum()),deaths=int(death[a+1:b+1].sum()))
        row.update({k:int(v) for k,v in zip(COUNTS,counts[i])});row.update({k:int(v) for k,v in zip(('mechanical_E_samples','B_valid_samples','shrinking_flags','B_ge_05','B_ge_09','B_ge_1','nonpositive_longitudinal_samples'),mech[i])});rows.append(row)
    snaps=[dict(tag,t=i*DT,n_E=int(pop[i]),f_E=float(pop[i]/N),P_E=float(pol[i]),P_N=float(pn[i]),S_E=float(nem[i])) for i in range(0,nt,W)]
    visfile=None
    if visual:
        visfile=f'visual/rho_{rho:.2f}_seed_{seed}_{arm}.npz';np.savez_compressed(out/visfile,tic=np.asarray(vstep),positions=np.asarray(vpos),phi=np.asarray(vphi),aspect_ratio=np.asarray(var),side=side,cell_area=area,delta_t=DT,cell_id=np.arange(N))
    zeros=np.flatnonzero(pop==0);summary=dict(tag,n_initial=int(pop[0]),n_final=int(pop[-1]),births=int(birth.sum()),deaths=int(death.sum()),first_zero_time=float(zeros[0]*DT) if len(zeros) else None,zero_at_end=bool(pop[-1]==0),reactivated=bool(len(zeros) and np.any(pop[zeros[0]:]>0)),initial_geometry_sha256=initial_hash,visual_file=visfile)
    return summary,rows,snaps

def write_csv(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--job',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--workers',type=int,default=8);args=p.parse_args()
    d=json.loads((args.job/'run_completed.json').read_text()); runs=d['runs'];need(d['all_final_populations_match'] and d['archived_control_validation_passed'] and d['completed_step']==END,'Invalid campaign');need(len(runs)==80,'Expected 80 branches')
    parents={}
    for r in runs: parents.setdefault((r['rho'],r['seed']),[]).append(r)
    need(len(parents)==16 and all(len(v)==5 and {r['arm'] for r in v}==set(ARMS) and len({r['n_elongated'] for r in v})==1 for v in parents.values()),'Missing/mismatched pairs')
    selected=set()
    for rho in sorted({k[0] for k in parents}):
        k=sorted((k for k in parents if k[0]==rho),key=lambda k:(parents[k][0]['n_elongated'],k[1]));need(len(k)==8,'Expected eight parents per density');selected.update([k[0],k[-1]])
    out=args.out.resolve();out.mkdir(parents=True,exist_ok=False);(out/'visual').mkdir()
    summaries=[];rows=[];snaps=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for s,w,f in pool.map(process,[(r,out,(r['rho'],r['seed']) in selected) for r in runs]):
            summaries.append(s);rows.extend(w);snaps.extend(f);print('validated',s['rho'],s['seed'],s['arm'],flush=True)
    for k in parents: need(len({s['initial_geometry_sha256'] for s in summaries if (s['rho'],s['seed'])==k})==1,f'Initial geometry differs: {k}')
    write_csv(out/'runs.csv',summaries);write_csv(out/'windows.csv',rows);write_csv(out/'snapshots.csv',snaps)
    (out/'_SUCCESS.json').write_text(json.dumps(dict(source=str(args.job),n_runs=len(summaries),n_windows=len(rows),n_snapshots=len(snaps),N=N,dt=DT,start_step=START,end_step=END,window_steps=W,visual_parents=sorted(selected)),indent=2)+'\n')
    print('SUCCESS',out,flush=True)
if __name__=='__main__':main()
