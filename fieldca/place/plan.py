"""Slot plan for the field-CA generator (synth_v8 make_plan / make_refill).
Functions copied verbatim from GEN_V8_20261128/synth_v8.py unless noted."""
import hashlib, json
import numpy as np
from fieldca.place.params import *  # noqa: F401,F403
from fieldca.place import params as _P


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for blk in iter(lambda: f.read(8 << 20), b''): h.update(blk)
    return h.hexdigest()


def make_plan(pilot, out):
    rng = np.random.default_rng(20261128)
    meas = {h['case']: h for h in json.loads(HOST_PHASE_FILE.read_text()) if 'error' not in h}
    good = lambda cid, a: (meas.get(cid, {}).get('aorta_HU') or 0) >= a and (meas.get(cid, {}).get('pancreas_fat') or 1) <= MAX_HOST_FAT
    hosts = [r for r in json.loads(HOSTS.read_text())['rows'] if r['status'] == 'ELIGIBLE' and good(r['case_id'], MIN_AORTA)]
    slots = []
    for cat, kind, tgt, depth, vr, dr, extra, nf, npil in QUOTA_V8:
        for k in range(npil if pilot else nf):
            vol = float(np.exp(rng.uniform(np.log(vr[0]), np.log(vr[1]))))
            dlo, dhi = TIERS[(k // 2) % 2] if dr == 'tiers' else dr   # (k//2): tier independent of region (k%2)
            if kind == 'touch':
                want = {'CA': 'any', 'SMA': 'any', 'vein': 'any'}; want[tgt] = 'touch'
            elif kind == 'small':
                want = {'CA': 'no_touch', 'SMA': 'no_touch', 'vein': 'no_touch'}
            else:
                want = {'CA': 'no_encase', 'SMA': 'no_encase', 'vein': 'any'}
            order = [h['case_id'] for h in hosts if cat != 'cat3_hyper' or good(h['case_id'], MIN_AORTA_HYPER)]
            w = np.array([THICK_WEIGHT if (meas[c].get('z_mm') or 0) >= THICK_Z_MM else 1.0 for c in order])
            order = [order[i] for i in rng.choice(len(order), size=len(order), replace=False, p=w / w.sum())]
            slots.append(dict(slot=len(slots), cat=cat, kind=kind, target=tgt, depth=depth, target_ml=vol, want=want,
                              delta_range=[float(dlo), float(dhi)], region='bodytail' if k % 2 == 0 else 'any', **extra,
                              host_order=order[:N_HOST_ORDER], rng_seed=int(rng.integers(1, 2 ** 31 - 1))))
    host_index = {h['case_id']: dict(ct=h['ct'], label=h['label'], ct_sha256=h.get('ct_sha256'),
                                     label_sha256=h.get('label_sha256'), manifest_phase=h.get('phase')) for h in hosts}
    plan = dict(version=VERSION, pilot=pilot, n=len(slots), quota=QUOTA_V8, slots=slots, hosts=host_index,
                params=dict(FAT_PANC_MM=FAT_PANC_MM, FAT_VES_MM=FAT_VES_MM, HARD_HU=HARD_HU,
                            MAX_OUTSIDE_PANC=MAX_OUTSIDE_PANC, TOUCH_TAU=TOUCH_TAU, NEAR_MM=NEAR_MM,
                            MAX_FAT_FRAC=MAX_FAT_FRAC, MAX_FAT_FRAC_VEIN=MAX_FAT_FRAC_VEIN, VEIN_ABUT_SEED=VEIN_ABUT_SEED,
                            N_HOST_ORDER=N_HOST_ORDER, MAX_HOSTS=MAX_HOSTS, THICK_Z_MM=THICK_Z_MM, THICK_WEIGHT=THICK_WEIGHT,
                            TIERS=TIERS),
                source_sha256=sha(_P.__file__))
    out.mkdir(parents=True, exist_ok=True)
    (out / 'PLAN.json').write_text(json.dumps(plan, indent=1))
    print('PLAN', out / 'PLAN.json', len(slots))


def make_refill(src, out):
    """Second pass for slots rejected in `src`: same specification, new growth seed, same host order.
    Arterial slots (CA/SMA) may also encase the regional vein. Full run: 403/533 CA-abut attempts wrapped the
    splenic/portal vein, which runs between the pancreatic body and the CA. In real test GT, 27% of CA-abut and
    33% of SMA-abut tumours also encase the vein, so rejecting all of them removed most arterial contact."""
    plan = json.loads((src / 'PLAN.json').read_text())
    rej = sorted(int(p.stem[1:]) for p in (src / 'rejected').glob('S*.json'))
    rng = np.random.default_rng(20261121)
    slots = []
    for s in plan['slots']:
        if s['slot'] not in rej: continue
        s = dict(s, rng_seed=int(rng.integers(1, 2 ** 31 - 1)), refill_round=1)
        if s['kind'] == 'touch' and s['target'] in ('CA', 'SMA'):
            s['allow_vein_encase'] = True
        slots.append(s)
    plan.update(version=VERSION + '+refill1', refill_of=str(src), n=len(slots), slots=slots, source_sha256=sha(_P.__file__))
    out.mkdir(parents=True, exist_ok=False)
    (out / 'PLAN.json').write_text(json.dumps(plan, indent=1))
    print('REFILL', len(slots), [(s['slot'], s['cat'], s.get('allow_vein_encase', False)) for s in slots])
