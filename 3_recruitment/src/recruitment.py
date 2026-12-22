"""Read and validate the full-resolution recruitment data, one parent at a time.

No simulator import or checkpoint deserialization is needed.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd

N = 1000
DT = 0.01
START = 200000
EVENT_NAMES = {1: 'round_elongation', 2: 'elliptical_elongation',
               3: 'contraction_accepted', 4: 'contraction_rejected'}
COUNT_NAMES = ('round_sweep_visits', 'elliptical_sweep_visits',
               'round_elongation_attempts', 'round_elongation_proposals',
               'round_elongation_valid_proposals', 'round_elongation_successes',
               'elliptical_elongation_attempts', 'elliptical_elongation_proposals',
               'elliptical_elongation_valid_proposals', 'elliptical_elongation_successes',
               'contraction_requests', 'contraction_events', 'contraction_overlap_rejections')


def discover_runs(root):
    """Find completed technical and extended microscopic runs from their metadata."""
    root = Path(root).expanduser().resolve(strict=True)
    runs = []
    for folder in sorted(root.rglob('microscopic')):
        if not folder.is_dir():
            continue
        parent = folder.parent
        if (parent/'run_report.json').is_file():
            report = json.loads((parent/'run_report.json').read_text())
            if report.get('status') != 'completed':
                continue
            row = report
        elif (parent/'pilot_report.json').is_file() and (parent/'run_completed.json').is_file():
            report = json.loads((parent/'pilot_report.json').read_text())
            row = dict(report['selected'], rho=report['rho'], start_step=report['start_step'],
                       final_step=report['final_step'])
        else:
            continue
        runs.append(dict(path=folder, rho=float(row['rho']), seed=int(row['seed']),
                         start=int(row['start_step']), end=int(row['final_step']),
                         initial_elongated=int(row['n_elongated'])))
    if not runs:
        raise FileNotFoundError(f'No completed microscopic runs under {root}')
    return pd.DataFrame(runs).sort_values(['rho','seed','end']).reset_index(drop=True)


def block_paths(root, group, prefix):
    paths = sorted((Path(root)/group).glob(f'*/{prefix}_*.npz'))
    if not paths or len({p.parent for p in paths}) != 1:
        raise ValueError(f'Expected exactly one realization in {root}/{group}')
    return paths


def read_arrays(root, group, prefix, fields, start, end, coverage=True):
    """Concatenate a single stream; verify its interval coverage and identity."""
    parts = {k: [] for k in fields}
    previous = start
    geometry = None
    for path in block_paths(root, group, prefix):
        with np.load(path, allow_pickle=False) as d:
            np.testing.assert_array_equal(d['cell_id'], np.arange(N))
            assert int(d['schema_version']) == 1 and float(d['delta_t']) == DT, path
            current_geometry = (float(d['side']), float(d['cell_area']))
            if geometry is None:
                geometry = current_geometry
            assert geometry == current_geometry, path
            if coverage:
                first, last = int(d['tic_start']), int(d['tic_end'])
                assert first == previous+1 and first <= last, path
                previous = last
            if group == 'binary_deformation_sweeps':
                assert bool(d['order_stored']), path
            if group == 'binary_deformation_counts':
                assert tuple(d['count_names']) == COUNT_NAMES, path
            if group == 'binary_deformation_events':
                assert tuple(d['event_type_names'][1:]) == tuple(EVENT_NAMES.values()), path
            for key in fields:
                value = d[key]
                parts[key].append(value[None, ...] if group == 'binary_deformation_counts' else value)
    if coverage:
        assert previous == end, (group, previous, end)
    return {k: np.concatenate(v, axis=0) for k,v in parts.items()}, geometry


def is_round(ar):
    return np.abs(ar-1.0) <= 1e-8+1e-5


def event_counts_by_cell(rows, mask):
    return np.bincount(rows['cell_id'][mask], minlength=N)


def validate_run(run):
    """Validate one microscopic run and return compact summaries, not raw arrays.

    The phenotype at entry to a cell's unique sweep visit is the phenotype
    in frame k-1. A deformation changes only its own cell. Event step k is
    physical time (k-1)*DT; mechanical step k is after the sweep.
    """
    root, start, end = Path(run['path']), int(run['start']), int(run['end'])
    steps = np.arange(start+1,end+1,dtype=np.int64)
    frames, geom = read_arrays(root,'binary_pos_ar','frames',('tic','positions','phi','aspect_ratio'),start,end,False)
    events, g = read_arrays(root,'binary_deformation_events','events',('events',),start,end)
    assert g == geom
    sweeps, g = read_arrays(root,'binary_deformation_sweeps','sweeps',('sweep_step','elongation_enabled','order'),start,end)
    assert g == geom
    counts, g = read_arrays(root,'binary_deformation_counts','counts',('tic_start','tic_end','counts'),start,end)
    assert g == geom
    mechanics, g = read_arrays(root,'binary_mechanical_par','mechanics',('force_step','intrinsic_speed','mechanical_velocity_parallel','shrinking_flag','is_round','requests'),start,end)
    assert g == geom
    assert np.isclose(N*geom[1]/geom[0]**2,float(run['rho']),atol=1e-10,rtol=0)
    np.testing.assert_array_equal(frames['tic'],np.r_[start,steps])
    np.testing.assert_array_equal(sweeps['sweep_step'],steps)
    np.testing.assert_array_equal(mechanics['force_step'],steps)
    assert np.all(sweeps['elongation_enabled']), 'Unexpected sleeping: this campaign disables it'
    ar, pos, phi = frames['aspect_ratio'], frames['positions'], frames['phi']
    assert ar.shape == phi.shape == (len(steps)+1,N)
    assert pos.shape == (len(steps)+1,N,3)
    assert ar.dtype == phi.dtype == pos.dtype == np.float64
    assert np.all(np.isfinite(pos)) and np.all(np.isfinite(phi))
    assert np.all(np.isclose(ar,1,atol=1e-8,rtol=0) | np.isclose(ar,2.7,atol=1e-8,rtol=0))
    # Validate permutations in chunks to avoid large temporary sort arrays.
    order = sweeps['order']
    assert order.shape == (len(steps),N)
    for j in range(0,len(steps),128):
        assert np.all(np.sort(order[j:j+128],axis=1) == np.arange(N)), 'Invalid sweep order'
    rows = events['events']
    assert np.all(np.isin(rows['event_type'],list(EVENT_NAMES)))
    assert np.all((rows['cell_id'] >= 0)&(rows['cell_id'] < N))
    assert np.all((rows['sweep_rank'] >= 0)&(rows['sweep_rank'] < N))
    assert np.all((rows['step'] > start)&(rows['step'] <= end))
    np.testing.assert_array_equal(np.lexsort((rows['event_order'],rows['sweep_rank'],rows['step'])),np.arange(len(rows)))
    k = rows['step']-start-1
    j = rows['cell_id']
    np.testing.assert_array_equal(order[k,rows['sweep_rank']],j)
    # Before-state checks; if multiple events share a cell and sweep, use the
    # previous event's after-state, not the initial frame a second time.
    expected_pos, expected_phi, expected_ar = pos[k,j].copy(),phi[k,j].copy(),ar[k,j].copy()
    repeats = np.flatnonzero((k[1:]==k[:-1])&(j[1:]==j[:-1]))+1
    expected_pos[repeats] = rows['position_after'][repeats-1]
    expected_phi[repeats] = rows['phi_after'][repeats-1]
    expected_ar[repeats] = rows['ar_after'][repeats-1]
    np.testing.assert_array_equal(rows['position_before'], expected_pos)
    np.testing.assert_array_equal(rows['phi_before'], expected_phi)
    np.testing.assert_array_equal(rows['ar_before'], expected_ar)
    # Integration changes positions and angles, but never aspect ratio.
    # Reconstruct all phenotype changes, including unsuccessful requests.
    reconstructed = ar[:-1].copy()
    for row in rows:
        reconstructed[int(row['step'])-start-1,int(row['cell_id'])] = row['ar_after']
    np.testing.assert_array_equal(reconstructed, ar[1:])
    del reconstructed
    r = is_round(ar)
    assert int(np.count_nonzero(~r[0])) == run['initial_elongated']
    np.testing.assert_array_equal(mechanics['is_round'],r[1:])
    speed, u = mechanics['intrinsic_speed'], mechanics['mechanical_velocity_parallel']
    assert speed.dtype == u.dtype == np.float64
    assert np.all(np.isfinite(speed)) and np.all(np.isfinite(u))
    np.testing.assert_array_equal(mechanics['shrinking_flag'],~r[1:] & (speed+u<=0))
    req = mechanics['requests']
    contraction = rows[np.isin(rows['event_type'],[3,4])]
    for name in ('step','cell_id','proposed_max_overlap'):
        np.testing.assert_array_equal(req[name],contraction[name])
    np.testing.assert_array_equal(req['accepted'],contraction['event_type']==3)
    known = req['force_step'] >= 0
    assert np.all(req['step'][~known]==start+1), 'Unknown force outside first integration'
    assert np.all(np.isnan(req['intrinsic_speed'][~known])) and np.all(np.isnan(req['mechanical_velocity_parallel'][~known]))
    np.testing.assert_array_equal(req['force_step'][known],req['step'][known]-1)
    f, i = req['force_step'][known]-start-1,req['cell_id'][known]
    assert np.all(mechanics['shrinking_flag'][f,i])
    np.testing.assert_array_equal(req['intrinsic_speed'][known],speed[f,i])
    np.testing.assert_array_equal(req['mechanical_velocity_parallel'][known],u[f,i])
    # Per-cell exposure and outcome balances over every saved count block.
    intervals = []
    for first,last,matrix in zip(counts['tic_start'],counts['tic_end'],counts['counts']):
        lo,hi = int(first)-start-1,int(last)-start
        block = rows[(rows['step']>=first)&(rows['step']<=last)]
        c = dict(zip(COUNT_NAMES,matrix.astype(np.int64).T))
        rv = r[lo:hi].sum(axis=0)
        np.testing.assert_array_equal(c['round_sweep_visits'],rv)
        np.testing.assert_array_equal(c['elliptical_sweep_visits'],hi-lo-rv)
        np.testing.assert_array_equal(c['round_elongation_attempts'],rv)
        np.testing.assert_array_equal(c['round_elongation_proposals'],5*rv)
        for name,mask in [('round_elongation_successes',block['event_type']==1),
                          ('elliptical_elongation_successes',block['event_type']==2),
                          ('contraction_events',block['event_type']==3),
                          ('contraction_overlap_rejections',block['event_type']==4),
                          ('contraction_requests',np.isin(block['event_type'],[3,4]))]:
            np.testing.assert_array_equal(c[name],event_counts_by_cell(block,mask))
        assert np.all(c['round_elongation_valid_proposals']>=c['round_elongation_successes'])
        assert np.all(c['round_elongation_valid_proposals']<=c['round_elongation_proposals'])
        # In the instantaneous binary-shape model there is no gradual elongation.
        assert not np.any(c['elliptical_elongation_attempts'])
        re = np.count_nonzero(is_round(block['ar_before']) & ~is_round(block['ar_after']))
        er = np.count_nonzero(~is_round(block['ar_before']) & is_round(block['ar_after']))
        assert int((~r[hi]).sum())-int((~r[lo]).sum()) == re-er
        intervals.append(dict(t_start=(int(first)-1-start)*DT,t_end=(int(last)-start)*DT,
                              n_elongated_start=int((~r[lo]).sum()),n_elongated_end=int((~r[hi]).sum()),
                              R_to_E=int(re),E_to_R=int(er),**{name:int(values.sum()) for name,values in c.items()}))
    interval = pd.DataFrame(intervals)
    identity = {'rho':float(run['rho']),'seed':int(run['seed']),'start':start,'end':end}
    for name,value in identity.items(): interval[name]=value
    trajectory = pd.DataFrame(dict(t=(frames['tic']-start)*DT,f_E=(~r).mean(axis=1),**identity))
    # Copy only event-level quantities needed by the first descriptive notebook.
    table = pd.DataFrame({key:rows[key] for key in ('step','cell_id','event_type','sweep_rank','event_order','ar_before','ar_after','proposed_max_overlap','n_proposals','n_valid_proposals')})
    table['kind'] = table.event_type.map(EVENT_NAMES)
    table['t'] = (table.step-1-start)*DT
    for name,value in identity.items(): table[name]=value
    summary = dict(identity, n_frames=len(frames['tic']), n_events=len(rows),
                   f_E_initial=float(trajectory.f_E.iloc[0]),f_E_final=float(trajectory.f_E.iloc[-1]),
                   R_to_E=int(interval.R_to_E.sum()), E_to_R=int(interval.E_to_R.sum()),
                   contraction_requests=len(req),unknown_request_force=int((~known).sum()),
                   round_attempts=int(interval.round_elongation_attempts.sum()),
                   round_proposals=int(interval.round_elongation_proposals.sum()),
                   round_valid_proposals=int(interval.round_elongation_valid_proposals.sum()))
    return summary,interval,trajectory,table
