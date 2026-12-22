#!/usr/bin/env python3
"""Combine the two independent parent cohorts; leave long segments and source files intact."""
import argparse
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd

KEY = ['rho', 'seed', 'arm']
ARMS = {'control': (1., 1.), 'half_motion': (.5, 1.), 'no_motion': (0., 1.),
        'half_threshold': (1., .5), 'coupled_half': (.5, .5)}
TABLES = {'runs': KEY, 'windows': KEY + ['t_start'], 'snapshots': KEY + ['t']}


def validate(r, w, s, counts):
    assert not r.duplicated(KEY).any()
    assert not w.duplicated(KEY + ['t_start']).any()
    assert not s.duplicated(KEY + ['t']).any()
    assert r.groupby(['rho', 'arm']).size().to_dict() == {(rho, a): n for rho, n in counts.items() for a in ARMS}
    assert r.groupby(['rho', 'seed']).initial_geometry_sha256.nunique().eq(1).all()
    assert r.groupby(['rho', 'seed']).n_initial.nunique().eq(1).all()
    for arm, (alpha, beta) in ARMS.items():
        for f in (r, w, s):
            q = f.loc[f.arm.eq(arm)]
            assert q.alpha.eq(alpha).all() and q.beta.eq(beta).all()
    assert (r.n_final-r.n_initial == r.births-r.deaths).all()
    assert (w.n_E_end-w.n_E_start == w.births-w.deaths).all()
    assert np.allclose(w.exposure_R+w.exposure_E, 1000*(w.t_end-w.t_start))
    assert (w.births == w.round_elongation_successes).all()
    assert (w.deaths == w.contraction_events).all()
    assert (w.contraction_requests == w.deaths+w.contraction_overlap_rejections).all()
    assert np.allclose(s.f_E, s.n_E/1000)
    a = w.sort_values('t_start').groupby(KEY)
    b = s.sort_values('t').groupby(KEY)
    assert a.size().eq(100).all() and b.size().eq(101).all()
    for _, g in a:
        np.testing.assert_allclose(g.t_start, np.arange(100))
        np.testing.assert_allclose(g.t_end, np.arange(1,101))
        np.testing.assert_array_equal(g.n_E_start.iloc[1:], g.n_E_end.iloc[:-1])
    for _, g in b:
        np.testing.assert_allclose(g.t, np.arange(101))
    summary = a.agg(n_initial=('n_E_start','first'), n_final=('n_E_end','last'), births=('births','sum'), deaths=('deaths','sum')).sort_index()
    pd.testing.assert_frame_equal(summary, r.set_index(KEY)[summary.columns].sort_index(), check_dtype=False)
    start = w.merge(s[KEY+['t','n_E']], left_on=KEY+['t_start'], right_on=KEY+['t'], validate='one_to_one')
    end = w.merge(s[KEY+['t','n_E']], left_on=KEY+['t_end'], right_on=KEY+['t'], validate='one_to_one')
    assert len(start)==len(end)==len(w)
    assert start.n_E_start.eq(start.n_E).all() and end.n_E_end.eq(end.n_E).all()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[1]/'processed'
    p.add_argument('--pilot', type=Path, default=root/'job_450387')
    p.add_argument('--expanded', type=Path, default=root/'expanded_job_450464')
    p.add_argument('--out', type=Path, default=root/'combined_450387_450464')
    args = p.parse_args()
    out = args.out.resolve()
    assert not out.exists(), f'{out} already exists; rename it before rebuilding'
    frames = {}
    for cohort, path, counts in [('pilot', args.pilot, {.94:8,.98:8}), ('expanded',args.expanded,{.94:16,.98:14})]:
        path = path.resolve()
        m = json.loads((path/'_SUCCESS.json').read_text())
        assert m['N']==1000 and m['dt']==.01
        assert (m.get('start_step',m.get('time_origin_step')) == 200000)
        if cohort=='pilot': assert m['end_step']==210000 and m['window_steps']==100
        else: assert m['segment_start']==0 and m['segment_end']==100
        f = {n: pd.read_csv(path/(n+'.csv'), dtype={'seed':'int64'}) for n in TABLES}
        assert len(f['runs'])==m['n_runs'] and len(f['windows'])==m['n_windows'] and len(f['snapshots'])==m['n_snapshots']
        validate(f['runs'],f['windows'],f['snapshots'],counts)
        for x in f.values(): x['cohort']=cohort
        if 'visual_file' in f['runs']:
            f['runs']['visual_file']=f['runs'].visual_file.map(lambda v: os.path.relpath(path/v,out) if pd.notna(v) else v)
        frames[cohort]=f
    a,b=(frames[c]['runs'][['rho','seed']].drop_duplicates() for c in ('pilot','expanded'))
    assert a.merge(b,on=['rho','seed']).empty, 'Parent overlap'
    combined={}
    for n,k in TABLES.items():
        assert set(frames['pilot'][n])==set(frames['expanded'][n]), f'Schema mismatch: {n}'
        combined[n]=pd.concat([frames[c][n] for c in ('pilot','expanded')],ignore_index=True).sort_values(k)
    validate(combined['runs'],combined['windows'],combined['snapshots'],{.94:24,.98:22})
    out.mkdir(parents=True)
    for n,f in combined.items(): f.to_csv(out/(n+'.csv'),index=False)
    m=dict(n_runs=230,n_windows=23000,n_snapshots=23230,N=1000,dt=.01,start_step=200000,end_step=210000,window_steps=100,cohorts={'pilot':str(args.pilot),'expanded':str(args.expanded)},n_parents=46)
    (out/'_SUCCESS.json').write_text(json.dumps(m,indent=2)+'\n')
    print('Validated:',out, m)

if __name__=='__main__': main()
