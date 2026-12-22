#!/usr/bin/env python3
"""Export the selected report figures from the executed, consolidated notebooks.
No raw or processed simulation data are needed. Execute the notebooks before export.
Figures are selected by cell tag and PNG ordinal, never by cell number.
"""
import argparse, base64, json
from pathlib import Path
from io import BytesIO

FIGURES = {'population_flux': ('01_activation_and_contraction.ipynb', 'rec_population_flux', 0, None),
 'rates': ('01_activation_and_contraction.ipynb', 'rec_phenotype_rates', 0, None),
 'local_success': ('02_local_elongation_opportunities.ipynb', 'rec_local_success', 0, None),
 'windows': ('02_local_elongation_opportunities.ipynb', 'rec_window_geometry', 0, None),
 'density': ('02_local_elongation_opportunities.ipynb', 'rec_center_density', 0, None),
 'fixed_n4': ('02_local_elongation_opportunities.ipynb', 'rec_fixed_n4', 0, None),
 'context': ('02_local_elongation_opportunities.ipynb', 'rec_cluster_context', 0, None),
 'deformation_all': ('03_dynamic_generation_of_space.ipynb', 'rec_instant_open_close_all', 0, None),
 'deformation_risk': ('03_dynamic_generation_of_space.ipynb', 'rec_instant_open_close_risk', 0, None),
 'deformation_examples': ('03_dynamic_generation_of_space.ipynb', 'rec_instant_examples', 0, None),
 'orientation_examples': ('04_dynamic_selection_and_persistence.ipynb', 'rec_birth_orientation_examples', 0, None),
 'orientation_survival': ('04_dynamic_selection_and_persistence.ipynb', 'rec_birth_survival', 0, None),
 'incorporation': ('04_dynamic_selection_and_persistence.ipynb', 'rec_birth_incorporation', 0, None),
 'size_risk': ('04_dynamic_selection_and_persistence.ipynb', 'rec_size_risk', 0, None),
 'age_risk': ('04_dynamic_selection_and_persistence.ipynb', 'rec_size_risk_age', 0, None),
 'mechanical_tail': ('04_dynamic_selection_and_persistence.ipynb', 'rec_mechanical_tail_window', 0, None),
 'mechanical_mean': ('04_dynamic_selection_and_persistence.ipynb', 'rec_mechanical_tail_window', 1, None),
 'order_budget': ('04_dynamic_selection_and_persistence.ipynb', 'rec_order_budget', 0, None),
 'selective_contraction': ('04_dynamic_selection_and_persistence.ipynb', 'rec_selective_contraction', 0, None),
 'translation': ('05_active_motion_and_propagation.ipynb', 'rec_translation_opportunities', 0, None),
 'birth_directions': ('05_active_motion_and_propagation.ipynb', 'rec_birth_directions', 0, None),
 'frozen_births': ('05_active_motion_and_propagation.ipynb', 'rec_frozen_births', 0, None),
 'propagation_094': ('05_active_motion_and_propagation.ipynb', 'rec_propagation_examples', 0, None),
 'propagation_096': ('05_active_motion_and_propagation.ipynb', 'rec_propagation_examples', 1, None),
 'propagation_098': ('05_active_motion_and_propagation.ipynb', 'rec_propagation_examples', 2, None)}

def main():
    root=Path(__file__).resolve().parents[1]
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--notebooks',type=Path,default=root)
    p.add_argument('--out',type=Path,default=root/'figures')
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    loaded={}
    for name,(nbname,tag,ordinal,crop) in FIGURES.items():
        if nbname not in loaded:
            nb=json.loads((args.notebooks/nbname).read_text())
            if any(o.get('output_type')=='error' for c in nb['cells'] for o in c.get('outputs',[])):
                raise RuntimeError(f'{nbname}: executed notebook contains an error')
            loaded[nbname]=nb
        cells=[c for c in loaded[nbname]['cells'] if tag in c.get('metadata',{}).get('tags',[])]
        if len(cells)!=1:
            raise RuntimeError(f'{nbname}: expected one tagged cell {tag}')
        imgs=[o['data']['image/png'] for o in cells[0].get('outputs',[]) if 'image/png' in o.get('data',{})]
        if ordinal>=len(imgs):
            raise RuntimeError(f'{nbname}: missing PNG {ordinal} for {tag}; execute with inline figures')
        payload=imgs[ordinal]
        data=base64.b64decode(''.join(payload) if isinstance(payload,list) else payload)
        dst=args.out/(name+'.png')
        if crop:
            from PIL import Image
            with Image.open(BytesIO(data)) as im:
                w,h=im.size
                im.crop(tuple(round(v*n) for v,n in zip(crop,(w,h,w,h)))).save(dst)
        else:
            dst.write_bytes(data)
        print(dst)
if __name__=='__main__':
    main()
