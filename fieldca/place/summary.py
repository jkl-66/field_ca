"""Run summary (synth_v8 summarize).
Functions copied verbatim from GEN_V8_20261128/synth_v8.py unless noted."""
import json
import numpy as np
from fieldca.place.params import *  # noqa: F401,F403


def summarize(out):
    rows = []
    for d in sorted((out / 'cases').glob('S*')):
        m = json.loads((d / 'meta_v2.json').read_text())
        r = json.loads((d / 'render_v2.json').read_text()) if (d / 'render_v2.json').exists() else {}
        rows.append(dict(case=d.name, kind=m['slot']['kind'], target=m['slot']['target'], depth=m['slot']['depth'],
                         volume_ml=m['shape']['volume_ml'], sphericity=m['shape']['sphericity'],
                         contact={k: m['measured'][k]['state'] for k in VESSEL},
                         emax_tau1={k: m['measured'][k]['emax_tau1'] for k in VESSEL},
                         gap_mm={k: m['measured'][k]['gap_mm'] for k in VESSEL},
                         outside_pancreas=m['outside_pancreas'], n_attempts=len(m['attempts']),
                         render=r.get('status'), phase=r.get('phase'), calibration=r.get('calibration'),
                         noise=(r.get('noise') or {}).get('status', 'APPLIED' if r.get('noise') else None),
                         latent_mask_dice=r.get('latent_mask_dice'), fat_inside_label=r.get('fat_inside_tumour_label')))
    rej = sorted(p.name for p in (out / 'rejected').glob('*.json')) if (out / 'rejected').exists() else []
    s = dict(n_cases=len(rows), n_rendered=sum(r['render'] == 'RENDERED' for r in rows), rejected_slots=rej, rows=rows)
    (out / 'SUMMARY.json').write_text(json.dumps(s, indent=1))
    print(json.dumps({k: v for k, v in s.items() if k != 'rows'}))
    for r in rows:
        c = r['calibration'] or {}
        print(r['case'], r['kind'], r['target'], r['depth'], '%.1fml' % r['volume_ml'], 'sph %.2f' % r['sphericity'],
              r['contact'], {k: round(v) for k, v in r['emax_tau1'].items()}, r['render'], r['phase'],
              'delta %.0f->%.0f (t %.0f)' % (c.get('delta_before', np.nan), c.get('delta_after', np.nan), c.get('delta_target', np.nan)),
              'noise', r['noise'], 'fat_in_label %.3f' % (r['fat_inside_label'] or 0))
