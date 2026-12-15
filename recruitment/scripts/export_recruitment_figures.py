#!/usr/bin/env python3
"""Export report figures from the executed notebooks (no rerun or raw data)."""
import base64
import json
import io
from PIL import Image
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Notebook, cell index, output index, expected cell source marker, filename.
FIGURES = [
    ('02_local_elongation_opportunities.ipynb', 21, 0, 'Geometrically predicted', '02_local_composition.png'),
    ('02_local_elongation_opportunities.ipynb', 4, 0, 'Separate observed panel', '02_local_composition_observed.png'),
    ('02_local_elongation_opportunities.ipynb', 6, 0, 'Existence of a window', '02_window_existence_width.png'),
    ('02_local_elongation_opportunities.ipynb', 9, 0, 'Mean center-count density', '02_density_vs_composition.png'),
    ('02_local_elongation_opportunities.ipynb', 10, 0, 'counts_to_plot', '02_composition_fixed_density.png'),
    ('02_local_elongation_opportunities.ipynb', 13, 0, 'Polar size', '02_cluster_conditioned.png'),
    ('02_local_elongation_opportunities.ipynb', 16, 0, 'One dot per parent', '02_cluster_conditioned_density.png'),
    ('03_dynamic_generation_of_space.ipynb', 5, 1, 'n_open_risk', '03_open_close.png'),
    ('03_dynamic_generation_of_space.ipynb', 7, 1, 'examples=w.groupby', '03_deformation_examples.png'),
    ('05_active_motion_and_propagation.ipynb', 7, 0, 'Enabled by translation', '05_translation_opportunities.png'),
    ('05_active_motion_and_propagation.ipynb', 5, 0, 'First birth / initial (%)', '05_neighborhood_activations.png'),
    ('05_active_motion_and_propagation.ipynb', 9, 1, 'Mean cosine of birth directions', '05_birth_direction.png'),
    ('05_active_motion_and_propagation.ipynb', 13, 7, 'Blocked in frozen configuration', '05_frozen_births.png'),
    ('05_active_motion_and_propagation.ipynb', 15, 1, 'fig=render_example', '05_propagation_example_094.png'),
    ('05_active_motion_and_propagation.ipynb', 15, 3, 'fig=render_example', '05_propagation_example_096.png'),
    ('05_active_motion_and_propagation.ipynb', 15, 5, 'fig=render_example', '05_propagation_example_098.png'),
    ('04_dynamic_selection_and_persistence.ipynb', 5, 0, 'Fraction still in initial E episode', '04_birth_survival.png'),
    ('04_dynamic_selection_and_persistence.ipynb', 7, 2, 'cohort=ep.merge', '04_incorporation.png'),
    ('04_dynamic_selection_and_persistence.ipynb', 13, 0, 'levels=np.linspace', '04_blocking_tail.png'),
    ('04_dynamic_selection_and_persistence.ipynb', 9, 1, 'Contraction risk over', '04_contraction_risk.png'),
    ('04_dynamic_selection_and_persistence.ipynb', 11, 1, 'Large minus singleton risk (pp)', '04_contraction_risk_age.png'),
    ('04_dynamic_selection_and_persistence.ipynb', 15, 3, 'Cumulative signed change', '04_order_budget.png'),
    ('04_dynamic_selection_and_persistence.ipynb', 17, 6, 'Mean $', '04_selective_contraction.png'),
]

# The three propagation examples share a source cell. Check the accompanying
# printed density before extracting the PNG, so a skipped example cannot
# silently acquire a wrong density label.
EXAMPLE_DENSITIES = {
    '05_propagation_example_094.png': 'ρ=0.94',
    '05_propagation_example_096.png': 'ρ=0.96',
    '05_propagation_example_098.png': 'ρ=0.98',
}

def joined(value):
    return ''.join(value) if isinstance(value, list) else value

def main():
    output = ROOT / 'figures'
    cache = {}
    pending = []
    for notebook, cell_idx, out_idx, marker, filename in FIGURES:
        if notebook not in cache:
            cache[notebook] = json.loads((ROOT / notebook).read_text(encoding='utf-8'))
        try:
            cell = cache[notebook]['cells'][cell_idx]
            if marker not in joined(cell['source']):
                raise ValueError('cell source changed')
            if filename in EXAMPLE_DENSITIES:
                previous = joined(cell['outputs'][out_idx - 1]['text'])
                if EXAMPLE_DENSITIES[filename] not in previous or 'all blocked=True' not in previous:
                    raise ValueError('propagation example changed')
            data = cell['outputs'][out_idx]['data']['image/png']
            png = base64.b64decode(joined(data), validate=True)
            if not png.startswith(b'\x89PNG\r\n\x1a\n'):
                raise ValueError('invalid PNG signature')
        except (IndexError, KeyError, ValueError) as exc:
            raise RuntimeError(f'{notebook}: cell {cell_idx}, output {out_idx}; '
                               'use executed notebooks from the recruitment commit '
                               'or update the figure mapping') from exc
        pending.append((filename, png))
    # Preserve the full diagnostic and export only the left panel for the report.
    name = '02_cluster_conditioned_density.png'
    original = dict(pending)[name]
    with Image.open(io.BytesIO(original)) as image:
        if image.size != (1021, 421):
            raise RuntimeError('Cluster comparison layout changed; check crop coordinates')
        buffer = io.BytesIO()
        image.crop((0, 0, 568, 421)).save(buffer, format='PNG')
        pending.append(('02_cluster_conditioned_density_left.png', buffer.getvalue()))
    output.mkdir(exist_ok=True)
    for filename, png in pending:
        (output / filename).write_bytes(png)
        print(f'Exported {output / filename}')

if __name__ == '__main__':
    main()
