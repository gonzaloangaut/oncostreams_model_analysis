"""Local orientation at the mechanical trigger, before integration.

A uniform null within the active population, not a causal intervention.
Only requests with an observed trigger and a recorded subsequent outcome.
"""
import numpy as np
import pandas as pd
from .recruitment import is_round, read_arrays
from .local_geometry import apply_event
from .dynamic_selection import unit
from .selection_mechanisms import local_alignment

COLUMNS = ['force_step', 'step', 'cell_id', 'accepted', 'n_E', 'n_neighbors_E',
           'local_alignment', 'local_null', 'local_excess', 'local_count_excess',
           'local_count_support', 'local_defined_fraction']


def at_triggers(frames, events, mechanics, start, geom):
    side, area = geom
    r0 = np.sqrt(area / np.pi)
    req = mechanics['requests']
    known = req[req['force_step'] >= 0]
    assert np.all(known['step'] == known['force_step'] + 1)
    assert np.all(req['step'][req['force_step'] < 0] == start + 1)
    assert np.all(np.diff(events['step']) >= 0)
    rows = []
    # Pre-force geometry: frame k-1 plus the complete deformation sweep k.
    for k, group in pd.DataFrame(known).groupby('force_step', sort=True):
        k = int(k)
        off = k - start - 1
        assert 0 <= off < len(mechanics['force_step'])
        assert mechanics['force_step'][off] == k
        pos, phi, ar = (frames[c][off].copy() for c in ('positions','phi','aspect_ratio'))
        lo, hi = np.searchsorted(events['step'], [k, k+1])
        for event in events[lo:hi]:
            apply_event(pos, phi, ar, event)
        active = ~is_round(ar)
        np.testing.assert_array_equal(active, ~mechanics['is_round'][off])
        ids = np.flatnonzero(active)
        selected = group.cell_id.to_numpy(dtype=int)
        np.testing.assert_array_equal(np.sort(selected), np.flatnonzero(mechanics['shrinking_flag'][off]))
        counts, align, _ = local_alignment(pos[ids,:2], unit(phi[ids]), side, 4*r0)
        valid = np.isfinite(align)
        mean = align[valid].mean() if valid.any() else np.nan
        for row in group.itertuples(index=False):
            f = np.searchsorted(ids, row.cell_id)
            assert f < len(ids) and ids[f] == row.cell_id
            matched = valid & (counts == counts[f])
            matched_mean = align[matched].mean() if matched.any() else np.nan
            rows.append(dict(force_step=k, step=int(row.step), cell_id=int(row.cell_id),
                accepted=bool(row.accepted), n_E=len(ids), n_neighbors_E=int(counts[f]),
                local_alignment=align[f], local_null=mean, local_excess=align[f]-mean,
                local_count_excess=align[f]-matched_mean, local_count_support=int(matched.sum()),
                local_defined_fraction=valid.mean()))
    out = pd.DataFrame(rows, columns=COLUMNS)
    assert len(out) == len(known)
    assert not out.duplicated(['step','cell_id']).any()
    return out


def process_run(run):
    root, start, end = run['path'], int(run['start']), int(run['end'])
    frames, geom = read_arrays(root,'binary_pos_ar','frames',('tic','positions','phi','aspect_ratio'),start,end,False)
    ev, g = read_arrays(root,'binary_deformation_events','events',('events',),start,end)
    assert g == geom
    mech, g = read_arrays(root,'binary_mechanical_par','mechanics',('force_step','is_round','shrinking_flag','requests'),start,end)
    assert g == geom
    np.testing.assert_array_equal(frames['tic'], np.arange(start,end+1))
    np.testing.assert_array_equal(mech['force_step'], np.arange(start+1,end+1))
    return at_triggers(frames,ev['events'],mech,start,geom).assign(rho=float(run['rho']),seed=int(run['seed']))
