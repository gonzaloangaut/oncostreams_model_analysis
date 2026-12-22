"""Shared definitions for the state-diagram notebooks.

Conventions: rho/kappa are *requested* simulation parameters; order_2 is
normalized by all N cells; polar clusters use elongated/polar/range=1.0.
Time averaging precedes ensemble averaging. Conditional quantities are
calculated per *snapshot*, excluding undefined denominators, then averaged.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

RHOS = (0.60, 0.75, 0.80, 0.85, 0.88, 0.90, 0.92, 0.94, 0.96, 0.98, 1.00)
KAPPAS = (0.75, 1.50, 2.00, 2.25, 2.50, 2.75, 3.00, 4.00)
WINDOW = (1500.0, 2000.0)
T_FINAL = 2000.0
N = 1000
SEEDS_PER_POINT = 64
POINT = ['rho', 'kappa']
RUN = POINT + ['seed']

V1_POINTS = {(r,k) for r in (0.60,0.75,0.85,0.90,0.98)
             for k in (0.75,1.50,2.50,4.00)}
V2_POINTS = ({(r,k) for r in (0.75,0.85,0.90,0.98)
              for k in (2.00,2.25,2.75,3.00)}
             | {(r,2.50) for r in (0.80,0.88,0.92,0.94,0.96,1.00)})
ALL_POINTS = {(r,k) for r in RHOS for k in KAPPAS}
V3_POINTS = ALL_POINTS - V1_POINTS - V2_POINTS
CAMPAIGN_POINTS = {'v1': V1_POINTS, 'v2': V2_POINTS, 'v3': V3_POINTS}
assert [len(V1_POINTS),len(V2_POINTS),len(V3_POINTS)] == [20,22,46]
assert len(ALL_POINTS)==88 and not (V1_POINTS&V2_POINTS)

DATASETS = {
 'order_parameters':'order_parameters/order_parameters.parquet',
 'motion':'motion/motion.parquet',
 'clusters':'clusters/cluster_time_series.parquet',
 'deformation':'deformation/deformation.parquet',
 'overlap':'overlap/overlap.parquet',
}
REQUIRED = {'order_parameters','motion','clusters'}


def root_dir():
    here = Path.cwd().resolve()
    for parent in (here, *here.parents):
        if (parent / '.analysis-root').exists():
            return parent
        for child in ('1_state_diagram','state_diagram_rebuild','state_diagram'):
            p=parent/child
            if (p / '.analysis-root').exists():
                return p
    raise FileNotFoundError('Cannot locate rebuilt state diagram: run inside the folder containing .analysis-root')


def load(name, *, columns=None, root=None):
    root=Path(root or root_dir())
    path=root/'processed'/'combined'/f'{name}.parquet'
    if not path.is_file():
        raise FileNotFoundError(f'{path} missing. Run scripts/build_combined.py first.')
    return pd.read_parquet(path,columns=columns)


def save_figure(fig, filename, root=None, *, dpi=300):
    """Export figures with consistent backgrounds and tight boundaries."""
    p = Path(root or root_dir()) / 'figures' / filename
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p, dpi=dpi, bbox_inches='tight',
                facecolor='white', edgecolor='white')
    print('Saved:', p)


def graph(data,phenotype,alignment,range_factor=1.):
    sub=data.loc[data['phenotype'].eq(phenotype)
                  & data['alignment'].eq(alignment)
                  & np.isclose(data['range_factor'],range_factor,atol=1e-8)].copy()
    if sub.empty:
        raise ValueError(f'Graph not available: {(phenotype,alignment,range_factor)}')
    if sub.duplicated(RUN+['time']).any():
        raise ValueError(f'Duplicate graph snapshots: {(phenotype,alignment,range_factor)}')
    return sub


def late_per_run(data,cols):
    x=data.loc[data['time'].between(*WINDOW)]
    if x.empty:
        raise ValueError('No late-time snapshots')
    return x.groupby(RUN,as_index=False)[cols].mean()


def final_outcomes(order):
    last=order.loc[np.isclose(order['time'],T_FINAL),RUN+['fraction_elongated']].copy()
    if last.duplicated(RUN).any():
        raise ValueError('Duplicate final snapshot')
    last['active_T'] = last['fraction_elongated'] > 0
    return last


def run_summary(order,motion,clusters):
    """Return per-realization late means and per-point means / variances.

    S1/N_E and P among E are evaluated snapshot-wise, conditional on N_E>0,
    *before* the time averages. At A(T)=0, activity is not inferred for t>2000.
    """
    op=order.copy()
    op['P_among_E']=op['polar_2'].div(op['fraction_elongated'].where(op['fraction_elongated']>0))
    cl=graph(clusters,'elongated','polar',1.)
    cl['S1_over_NE']=cl['S1_over_N'].div(cl['fraction_phenotype'].where(cl['fraction_phenotype']>0))
    a=late_per_run(op,['fraction_elongated','polar_2','nematic_2','P_among_E'])
    b=late_per_run(motion,['velocity_polarization','mean_instantaneous_speed'])
    c=late_per_run(cl,['S1_over_N','S1_over_NE'])
    runs=a.merge(b,on=RUN,validate='one_to_one').merge(c,on=RUN,validate='one_to_one')
    if len(runs)!=5632 or not runs.groupby(POINT).size().eq(64).all():
        raise ValueError('Incomplete late-time data after joining order, motion and clusters')
    final=final_outcomes(order)
    occ=final.groupby(POINT,as_index=False).agg(A_T=('active_T','mean'),n_active_T=('active_T','sum'),mean_fE_T=('fraction_elongated','mean'))
    cond=final[final['active_T']].groupby(POINT,as_index=False)['fraction_elongated'].mean().rename(columns={'fraction_elongated':'mean_fE_active_T'})
    occ=occ.merge(cond,on=POINT,how='left',validate='one_to_one')
    metrics=['fraction_elongated','polar_2','nematic_2','velocity_polarization','mean_instantaneous_speed','S1_over_N','S1_over_NE','P_among_E']
    means=runs.groupby(POINT,as_index=False)[metrics].mean().merge(occ,on=POINT,validate='one_to_one')
    variances=(runs.groupby(POINT,as_index=False)[['fraction_elongated','polar_2','S1_over_N']]
                .var(ddof=1).rename(columns={'fraction_elongated':'var_fE','polar_2':'var_P2','S1_over_N':'var_S1_over_N'}))
    means=means.merge(variances,on=POINT,validate='one_to_one')
    means['n_defined_S1_NE']=runs.groupby(POINT)['S1_over_NE'].count().to_numpy()
    return runs,means,final


def tile_maps(table,items,filename,*,title=None,cols=2,annotate=True):
    """Plot only measured points; axes are categorical, with no interpolation."""
    nrows=int(np.ceil(len(items)/cols))
    fig,axes=plt.subplots(nrows,cols,figsize=(6.5*cols,4.75*nrows),squeeze=False,constrained_layout=True)
    for ax,spec in zip(axes.flat,items):
        metric,label,vmax=spec
        z=(table.pivot(index='kappa',columns='rho',values=metric)
           .reindex(index=KAPPAS,columns=RHOS).to_numpy(float))
        cmap=plt.get_cmap('viridis').copy();cmap.set_bad('#eeeeee')
        finite=z[np.isfinite(z)]
        vhi=vmax if vmax is not None else max(float(np.max(finite)),1.e-12)
        im=ax.imshow(np.ma.masked_invalid(z),origin='lower',aspect='auto',interpolation='none',cmap=cmap,vmin=0,vmax=vhi)
        ax.set(title=label,xlabel=r'Density $\rho$',ylabel=r'Interaction $\widetilde\kappa$')
        ax.set_xticks(range(len(RHOS)),[f'{v:.2f}' for v in RHOS],rotation=45)
        ax.set_yticks(range(len(KAPPAS)),[f'{v:.2f}' for v in KAPPAS])
        ax.set_xticks(np.arange(-0.5,len(RHOS),1),minor=True)
        ax.set_yticks(np.arange(-0.5,len(KAPPAS),1),minor=True)
        ax.grid(which='minor',color='white',lw=.7)
        ax.tick_params(which='minor',bottom=False,left=False)
        if annotate:
            for i in range(len(KAPPAS)):
                for j in range(len(RHOS)):
                    if np.isfinite(z[i,j]):
                        # Do not label nonzero activity as 0.00 merely due to rounding.
                        val=float(z[i,j])
                        dec = 3 if vmax is None else 2
                        threshold=10**(-dec)
                        if np.isclose(val,0,atol=1e-12): lab='0'
                        elif val<threshold: lab=f'<{threshold:g}'
                        else: lab=f'{val:.{dec}f}'
                        ax.text(j,i,lab,va='center',ha='center',fontsize=7,
                                color='white' if z[i,j] < vhi*0.48 else 'black')
        fig.colorbar(im,ax=ax,shrink=.85,pad=.015)
    for ax in list(axes.flat)[len(items):]:ax.axis('off')
    if title:fig.suptitle(title,fontsize=15)
    save_figure(fig,filename)
    plt.show()


def wilson_interval(p,n=64,z=1.96):
    p=np.asarray(p,float)
    a=1+z*z/n
    midpoint=(p+z*z/(2*n))/a
    radius=(z/a)*np.sqrt(p*(1-p)/n+z*z/(4*n*n))
    return np.clip(midpoint-radius,0,1),np.clip(midpoint+radius,0,1)


def run_summary_global(order: pd.DataFrame, motion: pd.DataFrame):
    """Global (non-cluster) state diagram, using the validated V1--V3 protocol.

    Time means are computed per realization over WINDOW first, then averaged
    across 64 realizations at each parameter point. P_among_E is the mean of
    snapshot-wise P2/fE, defined only where fE > 0. A(T) is occupancy at the
    final sampled time, not a demonstrated absorbing-state survival function.

    This function is independent of the cluster dataset; run_summary() is kept
    for older notebooks/scripts that still require the cluster observables.
    """
    required_order = set(RUN + ['time', 'fraction_elongated', 'polar_2', 'nematic_2'])
    required_motion = set(RUN + ['time', 'velocity_polarization', 'mean_instantaneous_speed'])
    if missing := required_order.difference(order.columns):
        raise KeyError(f'Missing order parameter columns: {sorted(missing)}')
    if missing := required_motion.difference(motion.columns):
        raise KeyError(f'Missing motion columns: {sorted(missing)}')
    if order.duplicated(RUN + ['time']).any() or motion.duplicated(RUN + ['time']).any():
        raise ValueError('Duplicate run/time records in global input datasets')

    op = order.copy()
    op['P_among_E'] = op['polar_2'].div(
        op['fraction_elongated'].where(op['fraction_elongated'] > 0)
    )
    a = late_per_run(op, ['fraction_elongated', 'polar_2', 'nematic_2', 'P_among_E'])
    b = late_per_run(motion, ['velocity_polarization', 'mean_instantaneous_speed'])
    runs = a.merge(b, on=RUN, validate='one_to_one')
    if len(runs) != len(ALL_POINTS)*SEEDS_PER_POINT or not runs.groupby(POINT).size().eq(SEEDS_PER_POINT).all():
        raise ValueError('Incomplete global late-time run set')

    final = final_outcomes(order)
    if len(final) != len(runs) or final.duplicated(RUN).any():
        raise ValueError('Incomplete final-time occupancy records')
    occ = final.groupby(POINT, as_index=False).agg(
        A_T=('active_T', 'mean'),
        n_active_T=('active_T', 'sum'),
        mean_fE_T=('fraction_elongated', 'mean'),
    )
    defined = final.loc[final.active_T].groupby(POINT, as_index=False)['fraction_elongated'].mean()
    defined = defined.rename(columns={'fraction_elongated':'mean_fE_active_T'})
    occ = occ.merge(defined, on=POINT, how='left', validate='one_to_one')

    metrics = ['fraction_elongated', 'polar_2', 'nematic_2', 'P_among_E',
               'velocity_polarization', 'mean_instantaneous_speed']
    point = runs.groupby(POINT, as_index=False)[metrics].mean()
    var = (runs.groupby(POINT, as_index=False)[['fraction_elongated','polar_2']]
           .var(ddof=1).rename(columns={'fraction_elongated':'var_fE',
                                        'polar_2':'var_P2'}))
    point = point.merge(occ, on=POINT, validate='one_to_one').merge(
        var, on=POINT, validate='one_to_one'
    )
    counts = runs.groupby(POINT)['P_among_E'].count().rename('n_defined_P_among_E')
    point = point.merge(counts.reset_index(), on=POINT, validate='one_to_one')
    if len(point) != len(ALL_POINTS):
        raise ValueError('Incomplete global state diagram')
    return runs, point, final
