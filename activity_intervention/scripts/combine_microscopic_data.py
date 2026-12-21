#!/usr/bin/env python3
"""Merge the microscopic summaries of the pilot and expansion, without touching sources."""
import argparse
import csv
import json
from pathlib import Path
import shutil
import tempfile

TABLES = {
    'mechanical_collective': ('initial_cells', 'early_steps', 'B_histograms',
                              'motion_windows', 'collective', 'cluster_mechanics', 'validation'),
    'destabilization_transport': ('initial_crossings', 'early_cohorts',
                                   'lagged_neighbor_loss', 'transport_lags'),
}

def need(ok, msg):
    if not ok:
        raise ValueError(msg)

def metadata(path):
    return json.loads((path / '_SUCCESS.json').read_text())

def key(row):
    return float(row['rho']), int(row['seed']), row['arm']

def merge_table(sources, dest, name, metas, keys):
    fields = None
    counts = []
    with (dest / (name + '.csv')).open('w', newline='') as out:
        for source, meta, valid_keys in zip(sources, metas, keys):
            with (source / (name + '.csv')).open(newline='') as f:
                reader = csv.DictReader(f)
                if fields is None:
                    fields = reader.fieldnames
                    need(fields is not None and {'rho', 'seed', 'arm'} <= set(fields), f'Bad schema: {name}')
                    writer = csv.DictWriter(out, fieldnames=fields)
                    writer.writeheader()
                need(set(reader.fieldnames or []) == set(fields), f'Schema mismatch: {name} in {source}')
                n = 0
                found = set()
                for row in reader:
                    k = key(row)
                    need(k in valid_keys, f'Unknown run {k} in {source}/{name}')
                    found.add(k)
                    writer.writerow(row)
                    n += 1
                need(n == meta['counts'][name], f'Wrong row count: {source}/{name}')
                if name != 'lagged_neighbor_loss':
                    need(found == valid_keys, f'Missing runs: {source}/{name}')
                if name == 'validation':
                    need(n == len(valid_keys), f'Duplicate validation rows: {source}')
                counts.append(n)
    return sum(counts)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[1] / 'processed'
    p.add_argument('--pilot', type=Path, default=root / 'job_450387')
    p.add_argument('--out', type=Path, default=root / 'combined_450387_450464')
    p.add_argument('--mechanical', type=Path, required=True, help='new mechanical_collective directory')
    p.add_argument('--transport', type=Path, required=True, help='new destabilization_transport directory')
    a = p.parse_args()
    combined = metadata(a.out)
    need(combined['n_runs'] == 230 and combined['n_parents'] == 46, 'Invalid combined first pass')
    keys = {'pilot': set(), 'expanded': set()}
    with (a.out / 'runs.csv').open(newline='') as f:
        for row in csv.DictReader(f):
            k = key(row)
            need(k not in keys[row['cohort']], 'Duplicate run')
            keys[row['cohort']].add(k)
    need(len(keys['pilot']) == 80 and len(keys['expanded']) == 150 and not keys['pilot'] & keys['expanded'], 'Wrong cohort keys')
    for stage in TABLES:
        need(not (a.out / stage).exists(), f'Refusing overwrite: {a.out / stage}')
    with tempfile.TemporaryDirectory(prefix='.microscopic_merge_', dir=a.out) as tmp:
        for stage, new in [('mechanical_collective', a.mechanical), ('destabilization_transport', a.transport)]:
            sources = [a.pilot / stage, new]
            metas = [metadata(source) for source in sources]
            for m, n in zip(metas, (80, 150)):
                need(m['n_runs'] == n and m['N'] == 1000 and m['dt'] == .01, f'Wrong metadata for {stage}')
            old, extra = metas
            compare = ('cluster_overlap', 'polar_angle_deg') if stage == 'mechanical_collective' else ('early_steps', 'lags')
            for k in compare:
                need(old[k] == extra[k], f'Incompatible {stage}: {k}')
            dest = Path(tmp) / stage
            dest.mkdir()
            counts = {n: merge_table(sources, dest, n, metas, list(keys.values())) for n in TABLES[stage]}
            m = dict(old, n_runs=230, counts=counts, sources=[str(x) for x in sources], source='pilot + expanded')
            if stage == 'destabilization_transport':
                need(not extra['visual_parents'], 'Unexpected expanded visual selection')
                shutil.copytree(sources[0] / 'visual', dest / 'visual')
                need(len(list((dest / 'visual').glob('*.npz'))) == 6, 'Missing pilot visual files')
            (dest / '_SUCCESS.json').write_text(json.dumps(m, indent=2)+'\n')
        for stage in TABLES:
            (Path(tmp) / stage).rename(a.out / stage)
            print('SUCCESS', a.out / stage, flush=True)

if __name__ == '__main__':
    main()
