#!/usr/bin/env python3
"""Extract step-resolved post-zero episodes from validated event streams; no resimulation."""
import argparse, csv, json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np

START, END, DT, N = 200000, 210000, .01, 1000
ARMS = ('half_threshold','coupled_half')

def trace(run):
    root=Path(run['data_dir']); births=np.zeros(END-START+1,dtype=int); deaths=births.copy()
    prev=START
    for p in sorted((root/'binary_deformation_events').rglob('*.npz')):
        with np.load(p,allow_pickle=False) as z:
            a,b=int(z['tic_start']),int(z['tic_end'])
            assert a==prev+1 and a<=b<=END and float(z['delta_t'])==DT, p
            assert tuple(z['event_type_names'])==('unused','round_elongation','elliptical_elongation','contraction_accepted','contraction_rejected'),p
            e=z['events']; k=e['step']-START; typ=e['event_type']
            assert np.all((k>=a-START)&(k<=b-START)),p
            np.add.at(births,k[typ==1],1); np.add.at(deaths,k[typ==3],1)
            prev=b
    assert prev==END,root
    pop=int(run['n_elongated'])+np.cumsum(births-deaths)
    assert np.all((pop>=0)&(pop<=N)) and pop[-1]==run['n_elongated_final'],root
    zeros=np.flatnonzero(pop==0); starts=np.flatnonzero((pop[:-1]==0)&(pop[1:]>0))+1
    episodes=[]
    tag=dict(rho=run['rho'],seed=run['seed'],arm=run['arm'])
    for st in starts:
        j=np.searchsorted(zeros,st); en=int(zeros[j]) if j<len(zeros) else len(pop)
        peak=int(st+np.argmax(pop[st:en])); prev_active=np.flatnonzero(pop[:st]>0)
        zero_start=int(prev_active[-1]+1) if len(prev_active) else 0
        episodes.append(dict(tag,start_step=int(START+st),end_step=int(START+en) if en<len(pop) else None,
            t_start=st*DT,t_end=en*DT if en<len(pop) else None,duration_observed=(min(en,len(pop)-1)-st)*DT,
            censored=bool(en==len(pop)),zero_gap=(st-zero_start)*DT,peak_n=int(pop[peak]),peak_step=START+peak,
            births=int(births[st:en].sum()),deaths=int(deaths[st:en].sum())))
    summary=dict(tag,first_zero_time=float(zeros[0]*DT) if len(zeros) else None,
                 last_active_time=float(np.flatnonzero(pop>0)[-1]*DT) if np.any(pop>0) else None,
                 n_episodes=len(episodes),births=int(births.sum()),deaths=int(deaths.sum()))
    return run,pop,summary,episodes

def frames(run,pop,ep,out):
    st=ep['start_step']; en=ep['end_step']; peak=ep['peak_step']; last=END if en is None else en-1
    wanted=sorted(set([st-1,st,peak,last]+([en] if en is not None else [])))
    found={};root=Path(run['data_dir'])
    for p in sorted((root/'binary_pos_ar').rglob('*.npz')):
        with np.load(p,allow_pickle=False) as z:
            t=z['tic']; hits=[k for k in wanted if t[0]<=k<=t[-1]]
            if not hits:continue
            ar=z['aspect_ratio'];pos=z['positions'];phi=z['phi'];side=float(z['side']);area=float(z['cell_area'])
            for k in hits:
                i=int(np.searchsorted(t,k));assert t[i]==k
                assert (~np.isclose(ar[i],1,rtol=0,atol=1e-8)).sum()==pop[k-START]
                found[k]=(pos[i].copy(),phi[i].copy(),ar[i].copy())
        if len(found)==len(wanted):break
    assert set(found)==set(wanted),(root,wanted,found.keys())
    fn=f"rho_{run['rho']:.2f}_seed_{run['seed']}_{run['arm']}.npz"
    np.savez_compressed(out/fn,tic=np.array(wanted),positions=np.stack([found[k][0] for k in wanted]),phi=np.stack([found[k][1] for k in wanted]),aspect_ratio=np.stack([found[k][2] for k in wanted]),side=side,cell_area=area,delta_t=DT,cell_id=np.arange(N),population=pop,trace_step=np.arange(START,END+1))
    return dict(ep,visual_file=fn)

def write(path,rows):
    if not rows:raise ValueError(f'No rows: {path}')
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--job',type=Path,required=True);p.add_argument('--processed',type=Path,required=True);p.add_argument('--workers',type=int,default=16);a=p.parse_args()
    d=json.loads((a.job/'run_completed.json').read_text()); assert d['all_final_populations_match'] and d['completed_step']==END
    runs=[r for r in d['runs'] if r['arm'] in ARMS];assert len(runs)==32
    with (a.processed/'runs.csv').open() as f: archived={(float(r['rho']),int(r['seed']),r['arm']):r for r in csv.DictReader(f)}
    out=a.processed/'reactivations';out.mkdir(exist_ok=False)
    results=[]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for run,pop,s,eps in pool.map(trace,runs):
            old=archived[(run['rho'],run['seed'],run['arm'])]
            assert (s['n_episodes']>0)==(old['reactivated'].lower()=='true')
            assert s['births']==int(old['births']) and s['deaths']==int(old['deaths'])
            assert (s['first_zero_time'] is None and not old['first_zero_time']) or np.isclose(s['first_zero_time'],float(old['first_zero_time']))
            results.append((run,pop,s,eps));print('validated',s,flush=True)
    episodes=[ep for _,_,_,eps in results for ep in eps];write(out/'episodes.csv',episodes);write(out/'runs.csv',[x[2] for x in results])
    # Select longest observed positive episode per density/arm; tie-break by peak, then earlier onset, then seed.
    chosen=[]
    for rho in sorted({r['rho'] for r in runs}):
        for arm in ARMS:
            candidates=[(run,pop,ep) for run,pop,_,eps in results for ep in eps if run['rho']==rho and run['arm']==arm]
            if candidates:
                run,pop,ep=max(candidates,key=lambda x:(x[2]['duration_observed'],x[2]['peak_n'],-x[2]['start_step'],-x[0]['seed']))
                chosen.append(frames(run,pop,ep,out))
    write(out/'examples.csv',chosen)
    (out/'_SUCCESS.json').write_text(json.dumps(dict(n_runs=len(results),n_episodes=len(episodes),n_examples=len(chosen),selection='longest observed episode per density and arm; peak, earlier onset, lower seed tie-breaks'),indent=2)+'\n')
    print('SUCCESS',out,flush=True)
if __name__=='__main__':main()
