#!/usr/bin/env python3
"""Export the selected report figures from the executed, consolidated notebooks.
No raw or processed simulation data are needed. Execute the notebooks before export.
Figures are selected by cell tag and PNG ordinal, never by cell number.
"""
import argparse, base64, json
from pathlib import Path
from io import BytesIO

FIGURES = {'example': ('01_visualization.ipynb', 'act_01_paired_examples', 0, None),
 'example_high': ('01_visualization.ipynb', 'act_01_paired_examples_second', 1, None),
 'early_example': ('01_visualization.ipynb', 'act_01_early_examples', 0, None),
 'population': ('02_activity_balance.ipynb', 'act_02_population', 0, None),
 'paired': ('02_activity_balance.ipynb', 'act_02_paired_response', 0, None),
 'early_loss': ('02_activity_balance.ipynb', 'act_02_early_loss', 0, None),
 'rates_fluxes': ('02_activity_balance.ipynb', 'act_02_rates_fluxes_beta1', 0, None),
 'contrast': ('02_activity_balance.ipynb', 'act_02_integrated_contrast', 0, None),
 'initial_dependence': ('02_activity_balance.ipynb', 'act_02_initial_dependence', 0, None),
 'initial_threshold': ('03_mechanical_response.ipynb', 'act_03_initial_threshold', 0, None),
 'force_split': ('03_mechanical_response.ipynb', 'act_03_contact_force_split', 0, None),
 'round_needed': ('03_mechanical_response.ipynb', 'act_03_round_contribution_needed', 3, None),
 'opposition_distribution': ('03_mechanical_response.ipynb', 'act_03_opposition_distribution', 1, None),
 'requests': ('03_mechanical_response.ipynb', 'act_03_requests_late', 1, None),
 'structure': ('04_collective_dynamics.ipynb', 'act_04_cluster_sizes', 1, None),
 'actual_motion': ('04_collective_dynamics.ipynb', 'act_04_actual_motion', 0, None),
 'coherence': ('04_collective_dynamics.ipynb', 'act_04_velocity_coherence', 1, None),
 'threshold_crossings': ('05_mechanical_destabilization.ipynb', 'act_05_threshold_crossings', 0, None),
 'first_contraction_094': ('05_mechanical_destabilization.ipynb', 'act_05_first_contraction_094', 0, None),
 'first_contraction_098': ('05_mechanical_destabilization.ipynb', 'act_05_first_contraction_098', 1, None),
 'initial_survival': ('05_mechanical_destabilization.ipynb', 'act_05_initial_cluster_survival', 0, None),
 'matched_initial_risk': ('05_mechanical_destabilization.ipynb', 'act_05_baseline_matched_risk', 0, None),
 'relative_structure': ('06_structural_and_dynamic_organization.ipynb',
                        'act_06_relative_structure',
                        0,
                        (0, 0, 0.333, 1)),
 'efficiency': ('06_structural_and_dynamic_organization.ipynb', 'act_06_path_efficiency', 0, None),
 'matched_risk': ('06_structural_and_dynamic_organization.ipynb', 'act_06_matched_risk', 0, (0, 0, 0.328, 1)),
 'long_population': ('07_long_time_dynamics.ipynb', 'act_07_population', 0, None),
 'long_rates': ('07_long_time_dynamics.ipynb', 'act_07_rates', 0, None),
 'long_balance': ('07_long_time_dynamics.ipynb', 'act_07_block_balance', 0, None),
 'long_renewal': ('07_long_time_dynamics.ipynb', 'act_07_renewal', 0, None),
 'long_structure': ('07_long_time_dynamics.ipynb', 'act_07_largest_component', 0, None),
 'lineage': ('08_cluster_lineage.ipynb', 'act_08_survival_and_renewal', 0, None),
 'lineage_example': ('08_cluster_lineage.ipynb', 'act_08_example_094', 0, None)}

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
