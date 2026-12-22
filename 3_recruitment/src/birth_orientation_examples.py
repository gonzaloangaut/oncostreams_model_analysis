"""Illustrative, exact pre-/post-call geometry for real observed births.

Selections are descriptive examples, not additional statistical samples.
Only the optional raw trajectories are read; processed analyses are untouched.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.patches import Ellipse, Circle
from matplotlib.lines import Line2D
from .recruitment import block_paths, discover_runs, read_arrays, is_round
from .dynamic_space import relative, sweep_states

LABELS = ('Aligned', 'Oblique', 'Opposed')
TARGET = dict(zip(LABELS, (22.5, 90., 157.5)))
COLORS = {'birth': '#7B3294', 'reference': '#2166AC'}


def select_examples(births, runs):
    """Prefer one density and parent; choose an illustrative mid-bin angle."""
    assert not runs.duplicated(['rho', 'seed']).any(), 'Select one raw job'
    raw_runs = runs[['rho', 'seed', 'start', 'end']].rename(
        columns={'start': 'raw_start', 'end': 'raw_end'}
    )

    eligible = births.merge(
        raw_runs,
        on=['rho', 'seed'],
        validate='many_to_one'
    )

    eligible = eligible[
        (eligible.step > eligible.raw_start) &
        (eligible.step <= eligible.raw_end) &
        (eligible.distance_E <= 4) &
        eligible.winner_cos_observed.notna()
    ].copy()
    eligible['angle_deg'] = np.degrees(np.arccos(eligible.winner_cos_observed.clip(-1, 1)))
    if eligible.empty:
        return eligible
    full = (eligible.groupby('rho', observed=True).birth_alignment.nunique() == 3)
    if full.any():
        eligible = eligible[eligible.rho.eq(full[full].index.min())]
        parents = eligible.groupby('seed', observed=True).birth_alignment.nunique()
        if (parents == 3).any():
            eligible = eligible[eligible.seed.eq(parents[parents == 3].index.min())]
    selected = []
    for label in LABELS:
        h = eligible[eligible.birth_alignment == label].copy()
        if h.empty:
            continue
        h['distance_from_mid_angle'] = abs(h.angle_deg - TARGET[label])
        selected.append(h.sort_values(['distance_from_mid_angle','rho','seed','step','cell_id']).iloc[[0]])
    return pd.concat(selected, ignore_index=True) if selected else eligible.iloc[:0]


def read_frame(run, tic):
    for path in block_paths(run.path, 'binary_pos_ar', 'frames'):
        with np.load(path, allow_pickle=False) as z:
            idx = np.flatnonzero(z['tic'] == tic)
            if len(idx):
                assert len(idx) == 1
                return tuple(z[k][idx[0]].copy() for k in ('positions','phi','aspect_ratio')), (float(z['side']),float(z['cell_area']))
    raise ValueError(f'Missing raw frame {tic} in {run.path}')


def reconstruct(run, ex, events, geometry):
    step, rank, i, j = (int(getattr(ex,k)) for k in ('step','sweep_rank','cell_id','nearest_E'))
    frame, geom = read_frame(run, step-1)
    assert geom == geometry and 0 <= j < len(frame[2]) and i != j
    ev = events[events['step'] == step]
    before, after, _, focal = sweep_states(*frame, ev, rank)
    assert len(focal) == 1 and int(focal['event_type'][0]) == 1 and int(focal['cell_id'][0]) == i
    assert is_round(before[2][i]) and not is_round(after[2][i]) and not is_round(before[2][j])
    side, area = geom
    r0 = np.sqrt(area / np.pi)
    dist = np.linalg.norm(relative(before[0][:,:2], before[0][i,:2], side), axis=1)/r0
    refs = ~is_round(before[2]); refs[i] = False
    np.testing.assert_allclose(dist[j], dist[refs].min(), atol=1e-8, rtol=1e-8)
    np.testing.assert_allclose(dist[j], ex.distance_E, atol=1e-8, rtol=1e-8)
    cosine = np.cos(after[1][i] - before[1][j])
    np.testing.assert_allclose(cosine, ex.winner_cos_observed, atol=1e-9, rtol=1e-8)
    return before, after, side, r0


def draw_case(ax, before, after, side, r0, ex):
    i,j = int(ex.cell_id),int(ex.nearest_E)
    pos,phi,ar = after
    xy = relative(pos[:,:2], before[0][i,:2], side)/r0
    limit = 5.8
    for k in np.flatnonzero(np.max(abs(xy),axis=1) < limit+2):
        color = COLORS['birth'] if k==i else COLORS['reference'] if k==j else ('.84' if is_round(ar[k]) else '.65')
        ax.add_patch(Ellipse(xy[k],2*np.sqrt(ar[k]),2/np.sqrt(ar[k]),angle=np.degrees(phi[k]),
                     facecolor=color,edgecolor='.20' if k in (i,j) else '.5',lw=1.1 if k in (i,j) else .35,zorder=3 if k in (i,j) else 1))
    # The center shift is drawn relative to the pre-call focal center.
    ax.add_patch(Circle((0,0),1,fill=False,ls='--',lw=1.1,edgecolor='black',zorder=5))
    for k in (i,j):
        direction=np.array([np.cos(phi[k]),np.sin(phi[k])]);start=xy[k]-0.10*direction
        ax.annotate('',xy=xy[k]+1.40*direction,xytext=start,
                    arrowprops=dict(arrowstyle='-|>',color='white',lw=2),zorder=6)
    angle=float(np.degrees(np.arccos(np.clip(ex.winner_cos_observed,-1,1))))
    ax.set(xlim=(-limit,limit),ylim=(-limit,limit),aspect='equal',xticks=[],yticks=[],
           title=f'{ex.birth_alignment} | Δφ={angle:.1f}°\nρ={ex.rho:.2f}')
    for spine in ax.spines.values(): spine.set_visible(True);spine.set_color('.65')


def render_examples(births, raw_root):
    """Return a figure and exact selected rows, or (None, empty) if unavailable."""
    try:
        runs=discover_runs(Path(raw_root).expanduser())
    except FileNotFoundError:
        print('Original raw files unavailable: skipping orientation examples only.')
        return None, pd.DataFrame()
    # The analysis describes the original 100-unit continuations, not pilots.
    runs=runs[(runs.start==200000)&(runs.end==210000)].copy()
    chosen=select_examples(births,runs)
    if chosen.empty:
        print('No selected birth examples with matching raw trajectory.')
        return None,chosen
    lookup={(float(row.rho),int(row.seed)):row for row in runs.itertuples(index=False)}
    cache={}
    fig,axes=plt.subplots(1,len(chosen),figsize=(3.4*len(chosen),4),squeeze=False)
    for ax,ex in zip(axes[0],chosen.itertuples(index=False)):
        key=(float(ex.rho),int(ex.seed));run=lookup[key]
        if key not in cache:
            ev,g=read_arrays(run.path,'binary_deformation_events','events',('events',),run.start,run.end)
            cache[key]=(ev['events'],g)
        before,after,side,r0=reconstruct(run,ex,*cache[key])
        draw_case(ax,before,after,side,r0,ex)
        print(f'{ex.birth_alignment}: rho={ex.rho:.2f}, seed={ex.seed}, step={ex.step}, rank={ex.sweep_rank}, cell={ex.cell_id}, reference={ex.nearest_E}, angle={ex.angle_deg:.2f}°')
    handles=[Line2D([],[],marker='o',ls='',color=COLORS['birth'],label='Newly elongated'),
             Line2D([],[],marker='o',ls='',color=COLORS['reference'],label='Nearest E before birth'),
             Line2D([],[],ls='--',color='black',label='Original round cell')]
    fig.legend(handles=handles,loc='lower center',ncol=3,frameon=False,fontsize=8)
    fig.tight_layout(rect=(0,.10,1,1))
    return fig,chosen
