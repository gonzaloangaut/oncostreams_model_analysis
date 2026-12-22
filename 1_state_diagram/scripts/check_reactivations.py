#!/usr/bin/env python3
"""One-off, non-destructive audit of zeros in sampled morphological activity.

For each >0 -> 0...0 -> >0 sequence in the 20-unit order snapshots,
inspect the deformation event counters (50-unit intervals). An event interval
is attributed to a zero spell only when it lies FULLY between the first and
last sampled zero time points. Otherwise the interval is ambiguous and NOT
counted.  This conservatively avoids pretending that events can be resolved
at finer time resolution than the data provide.

A positive count inside such an interval proves that brief activity was missed
by the snapshots. Zero counts do NOT establish uninterrupted inactivity:
partial event intervals and mechanical movement remain unresolved.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.state_diagram import load, RUN


def audit(order: pd.DataFrame, events: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    order=order.sort_values(RUN+['time']).copy()
    events=events.copy()
    for df in (order,events):
        df['rho']=df['rho'].round(6)
        df['kappa']=df['kappa'].round(6)
    grouped_events={key:g for key,g in events.groupby(RUN,sort=False)}
    rows=[]
    never=[]
    for key,g in order.groupby(RUN,sort=False):
        t=g['time'].to_numpy(dtype=float)
        f=g['fraction_elongated'].to_numpy(dtype=float)
        positive=np.flatnonzero(f>0)
        e=grouped_events.get(key)
        if e is None:
            raise ValueError(f'No deformation events found for run {key}')
        if not len(positive):
            never.append(dict(zip(RUN,key),n_successful_elongations=int(e.round_elongation_successes.sum())))
            continue
        first=int(positive[0])
        for i in range(first+1,len(f)):
            if not (f[i]>0 and f[i-1]==0):
                continue
            z=i-1
            while z>first and f[z-1]==0:
                z-=1
            mask=(e.time_start>=t[z]-1e-8)&(e.time_end<=t[i-1]+1e-8)
            inside=e.loc[mask]
            rows.append(dict(zip(RUN,key),
                             t_first_zero=float(t[z]),
                             t_last_zero=float(t[i-1]),
                             t_return=float(t[i]),
                             n_zero_snapshots=int(i-z),
                             first_return_N_E=int(round(1000*f[i])),
                             n_full_event_intervals=int(len(inside)),
                             successes_fully_inside=int(inside.round_elongation_successes.sum()),
                             contractions_fully_inside=int(inside.contraction_to_round_events.sum()),
                             attempts_fully_inside=int(inside.round_elongation_attempts.sum())))
    return pd.DataFrame(rows),pd.DataFrame(never)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--top',type=int,default=10)
    args=parser.parse_args()
    order=load('order_parameters',columns=RUN+['time','fraction_elongated'])
    events=load('deformation',columns=RUN+['time_start','time_end',
                    'round_elongation_attempts','round_elongation_successes','contraction_to_round_events'])
    spells,never=audit(order,events)
    if spells.empty:
        print('No sampled reactivation episodes detected.');return
    nr=spells[RUN].drop_duplicates().shape[0]
    print(f'Sampled zero-to-positive episodes: {len(spells)}, in {nr} distinct runs')
    print('Runs with no positive sampled snapshot:',len(never),
          '(with >=1 recorded successful elongation:',int((never.n_successful_elongations>0).sum()),')')
    print('Points with sampled returns (distinct runs):')
    print(spells.groupby(RUN,as_index=False).size()[['rho','kappa','seed']].groupby(['rho','kappa']).size()
          .sort_values(ascending=False).to_string())
    print('\nLongest observed zero spells and event counts FULLY inside them:')
    cols=['rho','kappa','seed','t_first_zero','t_last_zero','t_return',
          'n_zero_snapshots','first_return_N_E','n_full_event_intervals',
          'successes_fully_inside','contractions_fully_inside','attempts_fully_inside']
    print(spells.sort_values(['n_zero_snapshots','t_first_zero'],ascending=[False,True])[cols]
          .head(args.top).to_string(index=False))
    print('\nInterpretation: successes_fully_inside>0 PROVES that at least one'
          ' elongation occurred between sampled zeros. A zero count does NOT'
          ' prove uninterrupted inactivity: partial 50-unit event windows'
          ' and movement of round cells are unresolved.')
    out=Path(__file__).resolve().parents[1]/'processed'/'derived'
    out.mkdir(parents=True,exist_ok=True)
    spells.to_csv(out/'sampled_zero_spells_audit.csv',index=False)
    print('Saved:',out/'sampled_zero_spells_audit.csv')

if __name__=='__main__':main()
