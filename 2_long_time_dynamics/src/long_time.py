"""Shared conventions for the four extended state-diagram points."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

RHOS = (.94, .96, .98, 1.)
KAPPA, N, DT, T0, T_FINAL, N_RUNS = 2.5, 1000, .01, 2000, 10000, 64
RUN = ['rho', 'kappa', 'seed']
KEY = RUN + ['time']
OP = ['fraction_elongated', 'polar_2', 'nematic_2']
COLORS = dict(zip(RHOS, plt.get_cmap('tab10').colors[:4]))
DATASETS = {
    'order_parameters': 'order_parameters/order_parameters.parquet',
    'motion': 'motion/motion.parquet',
    'deformation': 'deformation/deformation.parquet',
    'overlap': 'overlap/overlap.parquet',
    'clusters': 'clusters/cluster_time_series.parquet',
    'local_order': 'local_order/local_order_summary.parquet',
}

def root_dir():
    for p in (Path.cwd(), *Path.cwd().parents):
        for candidate in (p, p/'2_long_time_dynamics', p/'long_time_dynamics'):
            if (candidate/'.longtime-root').is_file():
                return candidate.resolve()
    raise FileNotFoundError('Run inside 2_long_time_dynamics or the repository root.')

def load(name, columns=None):
    path = root_dir()/'processed'/DATASETS[name]
    if not path.is_file():
        raise FileNotFoundError(f'Extract the CCAD archive into processed/: {path}')
    return pd.read_parquet(path, columns=columns)

def setup_style():
    plt.rcParams.update({'font.family':'sans-serif','font.size':10,'axes.titlesize':11,
        'axes.labelsize':10,'xtick.labelsize':9,'ytick.labelsize':9,'legend.fontsize':9,
        'figure.titlesize':13,'savefig.facecolor':'white','savefig.edgecolor':'white',
        'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'ps.fonttype':42})

def save_figure(fig, filename):
    path = root_dir()/'figures'/filename
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='white')
    print('Saved:', path)

def time_axis(ax, *, boundary=True):
    if boundary:
        ax.axvline(T0, color='0.5', ls='--', lw=.9, zorder=0)
    ax.set(xlim=(0,T_FINAL), xlabel='Time $t$')
    ax.grid(alpha=.17)

def validate_order(df):
    assert df[KEY+OP].notna().all().all(), 'Missing order values'
    assert not df.duplicated(KEY).any(), 'Duplicate order snapshots'
    assert set(df.rho.unique()) == set(RHOS) and df.kappa.eq(KAPPA).all()
    assert df.groupby('rho').seed.nunique().eq(N_RUNS).all()
    times = np.arange(0,T_FINAL+1,20)
    for _, g in df.groupby(RUN):
        assert np.array_equal(np.sort(g.time.to_numpy()), times), 'Wrong time grid'
    f = df.fraction_elongated.to_numpy()
    assert np.all((f>=0)&(f<=1)) and np.allclose(N*f,np.rint(N*f),atol=1e-7,rtol=0)
    for col in OP[1:]:
        x=df[col].to_numpy()
        assert np.all((x>=-1e-8)&(x<=f+1e-8)), f'Invalid {col}'
    assert df.loc[df.time.eq(0),'fraction_elongated'].eq(0).all()

def wilson(k, n):
    k=np.asarray(k,dtype=float); n=np.asarray(n,dtype=float)
    p=k/n; z=1.96; den=1+z*z/n
    mid=(p+z*z/(2*n))/den
    rad=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return np.clip(mid-rad,0,1),np.clip(mid+rad,0,1)

def activity_series(order):
    x=order.assign(active=order.fraction_elongated.gt(0),
                   active_f=order.fraction_elongated.where(order.fraction_elongated.gt(0)))
    s=x.groupby(['rho','time'],as_index=False).agg(n_active=('active','sum'),
        n_runs=('active','size'), mean_fE=('fraction_elongated','mean'),
        mean_fE_active=('active_f','mean'), median=('fraction_elongated','median'),
        q25=('fraction_elongated',lambda v:v.quantile(.25)),
        q75=('fraction_elongated',lambda v:v.quantile(.75)))
    s['A']=s.n_active/s.n_runs
    s['A_lo'],s['A_hi']=wilson(s.n_active,s.n_runs)
    assert np.allclose(s.mean_fE,s.A*s.mean_fE_active.fillna(0))
    return s

def event_audit(order):
    """One row/run; all transition times refer to saved snapshots."""
    records=[]
    for (rho,kappa,seed),g in order.sort_values('time').groupby(RUN):
        t=g.time.to_numpy(); a=g.fraction_elongated.to_numpy()>0
        positive=np.flatnonzero(a); onset=positive[0] if len(positive) else None
        falls=np.flatnonzero(a[:-1]&~a[1:])+1
        rises=np.flatnonzero(~a[:-1]&a[1:])+1
        returns=rises[rises>onset] if onset is not None else np.array([],int)
        landmark=np.flatnonzero(t==T0)[0]
        later_zero=np.flatnonzero((t>T0)&~a) if a[landmark] else np.array([],int)
        records.append(dict(rho=rho,kappa=kappa,seed=seed,
            first_active=t[onset] if onset is not None else np.nan,
            first_zero=t[falls[0]] if len(falls) else np.nan,
            first_reactivation=t[returns[0]] if len(returns) else np.nan,
            n_zero_returns=len(falls),n_reactivations=len(returns),
            active_2000=bool(a[landmark]),active_10000=bool(a[-1]),
            first_zero_after_2000=t[later_zero[0]] if len(later_zero) else np.nan))
    return pd.DataFrame(records)


EVENT_COLUMNS = ['round_elongation_attempts', 'round_elongation_successes',
                 'contraction_to_round_events']

def load_events():
    """Return validated counts with logical bins (left, right].

    The first interval may start at tic 0; subsequent ones store the first
    included tic (previous end + 1). Use the logical 50-unit interval
    for exposure and comparisons with snapshots, not end - stored start.
    """
    x = load('deformation', RUN + ['time_start', 'time_end'] + EVENT_COLUMNS).copy()
    x['right'] = x.time_end.round(7)
    x['left'] = x.right - 50
    assert not x.duplicated(RUN + ['right']).any()
    assert x[EVENT_COLUMNS].notna().all().all()
    assert x[EVENT_COLUMNS].ge(0).all().all()
    assert np.allclose(x[EVENT_COLUMNS], np.rint(x[EVENT_COLUMNS]), rtol=0, atol=0)
    assert x[EVENT_COLUMNS[1]].le(x[EVENT_COLUMNS[0]]).all()
    for _, g in x.groupby(RUN):
        assert np.array_equal(np.sort(g.right), np.arange(50, T_FINAL+1, 50))
    assert len(x) == len(RHOS)*N_RUNS*(int(T_FINAL)//50)
    assert set(x.rho.unique()) == set(RHOS) and x.kappa.eq(KAPPA).all()
    assert x.groupby('rho').seed.nunique().eq(N_RUNS).all()
    valid = (np.isclose(x.time_start, x.left, rtol=0, atol=1e-7) |
             np.isclose(x.time_start, x.left+DT, rtol=0, atol=1e-7))
    assert valid.all(), x.loc[~valid, RUN+['time_start','time_end']].head()
    return x
