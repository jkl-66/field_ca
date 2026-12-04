"""TRAIN reference for the per-case extent rule (label = image extent) of the C7 QC.

Source: inputs.extent_train = QA_EXTENT2.json of the C6 acceptance run (fieldca.qc.extent2 operator). Its
'real_dark_5_35ml' cases are REAL TRAIN lesions (PanVasc real_train, LESION_CALIB split train) of 5-35 ml with
delta >= 10 HU in contrast-phase scans (aorta >= 80 HU), measured at the tumour-PANCREAS interface only:
  prof[bin]    normalised profile, 0 = lesion core, 1 = parenchyma 2-4 mm outside, sd bins of 0.5 mm from -4 to +4 mm
  outer_ring   normalised value of the outermost label voxels (sd in (-1, 0])
Fill = 1 - prof = the fraction of the lesion contrast present at that distance. The profile is normalised by the
lesion's own contrast, so it describes where the annotators put the label relative to the visible edge (label offset +
scanner blur), not the contrast itself; it can only be measured where the contrast is >= 8 HU.

Per-case rule used by fieldca.gen.qc_c7 (thresholds are TRAIN quantiles; only T5 is inherited from C6):
  inside   fill at the outer label ring >= TRAIN q25 (the synthetic lesion fills its label at least as well as three
           quarters of real TRAIN labels; q95 is reported, not gated: a sharper edge is not an extent violation)
  outside  fill in every bin centred 0-3 mm outside the label <= TRAIN q75 of that bin (no tissue ring beyond what three
           quarters of real labels show = label offset + scanner blur); bins centred beyond 3 mm |fill| <= 0.02 (C6 T5)
The choice of q25 / q75 (rather than q5 / q95) is a design decision: it keeps every synthetic case inside the central
half or better of the TRAIN label-to-edge relation in the direction that matters for "label = image extent".
usage: python -m fieldca.calib.extent_targets OUT.json"""
import json
import sys
from pathlib import Path
import numpy as np

from fieldca import site as _site

QS = (5, 25, 50, 75, 95)
T5_MAX = 0.02           # C6 acceptance T5 (fieldca.qc.accept): added contrast beyond 3 mm


def build(qa_extent2_path):
    J = json.loads(Path(qa_extent2_path).read_text())
    real = [c for c in J['cases'] if c.get('kind') == 'real_dark_5_35ml' and 'prof' in c]
    xc = [float(x) for x in J['summary']['bins_mm']]
    F = 1.0 - np.array([c['prof'] for c in real], float)
    ro = 1.0 - np.array([c['outer_ring'] for c in real], float)
    per_bin = []
    for i, x in enumerate(xc):
        col = F[:, i][np.isfinite(F[:, i])]
        per_bin.append(dict(x_mm=x, n=int(len(col)), q={str(q): float(np.percentile(col, q)) for q in QS} if len(col) >= 10 else None))
    return dict(source=str(Path(qa_extent2_path).name), operator='fieldca.qc.extent2 (tumour-pancreas interface)',
                cohort='REAL TRAIN, 5-35 ml, delta >= 10 HU, contrast phase (aorta >= 80 HU)', n_cases=len(real),
                bins_mm=xc, fill_per_bin=per_bin,
                outer_ring_fill={str(q): float(np.percentile(ro, q)) for q in QS},
                rule=dict(inside_min=float(np.percentile(ro, 25)), inside_max=float(np.percentile(ro, 95)),
                          outside_bins_mm=[0.0, 3.0], outside_max='per-bin q75', inside_max_report_only=True, beyond_mm=3.0, beyond_abs_max=T5_MAX))


def main(out):
    res = build(_site.inp('extent_train'))
    Path(out).write_text(json.dumps(res, indent=1))
    print('EXTENT TARGETS n=%d inside [%.3f, %.3f]' % (res['n_cases'], res['rule']['inside_min'], res['rule']['inside_max']))
    for b in res['fill_per_bin']:
        if b['q'] and b['x_mm'] > 0:
            print('  +%.2f mm  q50 %.3f  q75 %.3f' % (b['x_mm'], b['q']['50'], b['q']['75']))
    return res


if __name__ == '__main__':
    main(sys.argv[1])
