"""Fit the single field-CA surface-tension parameter (fieldca.field.field_wrap, params.SURFACE_TENSION) to TRAIN boundary
roughness (fieldca.calib.roughness, ROUGHNESS_TRAIN.json). Pilot-size, CPU.

For every slot of PLAN with target_ml >= 0.5 (the TRAIN roughness reference is ml >= 0.5): the first valid host of its host
order, the grow_c7 crop, fields (place.grow.build_fields) and seed candidates (place.grow.seed_candidates + FOV filter);
REPS seeds per slot. For each seed the growth is run once per lambda of the grid with the SAME seed voxel and CA rng
(paired), to the slot's target volume (step cap 900), then the grow_c7 label steps (fill holes, HARD_HU, no-holes
closing). Roughness of the raw CA mask and of the final mask with the TRAIN operator. The fitted lambda minimises the
sum over size bins (small 0.5-2 ml, large >= 2 ml, by the final mask volume) of |median rough_oc - TRAIN all|bin median| /
TRAIN CI half-width (the CA is not class-specific); per class the TRAIN large-bin medians are reported beside it. Finger
check (no rule fitted on it): share of the final mask on unlabelled host voxels (label 0, peripancreatic fat) and the
largest in-plane radius-2 protrusion (3D component of mask minus its 5 x 5 x 1 opening, ml). Slot gates (contact, sphericity, cuff) are not applied: this isolates the front.
usage: python scripts/fit_surface_tension.py PLAN.json ROUGHNESS_TRAIN.json OUT.json [REPS] [NPROC] [LAMBDAS comma list]"""
import json, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fieldca import site as _site                  # noqa: E402,F401
from fieldca.place import params as P              # noqa: E402

KEYS = ('rough_open', 'rough_oc', 'defects_cm2', 'n_notch', 'n_prot', 'n_boundary')


def one(item):
    import torch, nibabel as nib
    torch.set_num_threads(1)
    from fieldca.field import field_wrap as fw
    from fieldca.place import grow as G
    from fieldca.gen import fov_duct as FD
    from fieldca.calib import roughness as RG
    plan_hosts, slot, rep, lams = item
    out = []
    for host in slot['host_order']:
        h = plan_hosts[host]
        limg = nib.load(h['label']); lab0 = np.asarray(limg.dataobj).astype(np.uint8)
        ct0 = np.asarray(nib.load(h['ct']).dataobj).astype(np.float32)
        if lab0.shape != ct0.shape or (lab0 == P.TUMOUR).any(): continue
        sp = tuple(float(s) for s in limg.header.get_zooms()[:3])
        if sp[2] > P.MAX_HOST_Z_MM: continue
        m = np.isin(lab0, P.PANC + tuple(P.VESSEL.values()))
        bb = np.argwhere(m); mm = np.ceil(25 / np.asarray(sp)).astype(int)
        lo = np.maximum(bb.min(0) - mm, 0); hi = np.minimum(bb.max(0) + 1 + mm, lab0.shape)
        sl = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
        lab, ct = lab0[sl].copy(), ct0[sl].copy()
        pm = np.isin(lab, P.PANC)
        if float((ct[pm] < -20).mean()) > P.MAX_HOST_PANC_FAT: continue
        fields = G.build_fields(fw, lab, ct, sp, slot['phase'] if P.SUPPORT_PHASE_RULE else None)
        cands, r_eq = G.seed_candidates(lab, ct, sp, slot, fields)
        if len(cands): cands = cands[FD.seed_ok(cands + lo, lab0.shape, sp, r_eq)]
        if not len(cands): continue
        rng = np.random.default_rng([int(slot['rng_seed']), int(rep), 20261203])
        c = tuple(int(x) for x in cands[rng.integers(len(cands))]); ca_seed = int(rng.integers(1, 2 ** 31 - 1))
        vox_ml = float(np.prod(sp)) / 1000
        for lam in lams:
            seed = np.zeros(lab.shape, bool); seed[c] = True
            model = fw.FieldWrap(lab, fields, seed_mask=seed, rng_seed=ca_seed, surface_tension=lam)
            stop = 'step_cap'
            while model.state.step < 900:
                if (model.state.labels == P.TUMOUR).sum() * vox_ml >= slot['target_ml']: stop = 'volume_target'; break
                model.step()
            raw = model.state.labels == P.TUMOUR
            tmp = lab.copy(); tmp[raw] = P.TUMOUR
            fin = G.fill_label_holes(tmp, lab)[0] == P.TUMOUR
            fin &= ct <= P.HARD_HU
            fin, _, hinfo = FD.close_label(fin, lab)
            from scipy import ndimage as ndi
            pr = fin & ~ndi.binary_opening(fin, np.ones((5, 5, 1), bool))
            cc, n = ndi.label(pr, np.ones((3, 3, 3)))
            big = float(np.bincount(cc.ravel())[1:].max() * vox_ml) if n else 0.0
            r = dict(slot=slot.get('slot_id', slot.get('id')), cls=slot['att_class'], target_ml=slot['target_ml'], host=host, rep=rep,
                     lam=lam, stop=stop, steps=int(model.state.step), ml=float(fin.sum() * vox_ml),
                     raw={k: RG.rough(raw, sp).get(k) for k in KEYS}, final={k: RG.rough(fin, sp).get(k) for k in KEYS},
                     holes_reject=hinfo['reject'], fat_share=float((fin & (lab == 0)).sum() / max(fin.sum(), 1)), finger_ml=big)
            out.append(r)
        return out
    return [dict(slot=slot.get('slot_id'), rep=rep, err='no valid host / seed')]


def boot_med(x, n=2000, seed=0):
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], float)
    if len(x) < 3: return dict(n=int(len(x)), median=None, ci95=None)
    b = np.median(np.random.default_rng(seed).choice(x, (n, len(x))), 1)
    return dict(n=int(len(x)), median=float(np.median(x)), ci95=[float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))])


def main(plan_path, train_json, out, reps=2, nproc=16, lams='0,0.25,0.5,1,2,4'):
    plan = json.loads(Path(plan_path).read_text()); T = json.loads(Path(train_json).read_text())
    lams = [float(x) for x in str(lams).split(',')]
    slots = [s for s in plan['slots'] if s['target_ml'] >= 0.5]
    # small bin (0.5-2 ml): the pilot plan has no small slot, so each slot is also grown to 1.0 ml on the same host order
    # (fit device only; the slot's own target is unchanged)
    slots = slots + [dict(s, target_ml=1.0, slot_id='%s_small' % s.get('slot_id', s.get('slot'))) for s in slots]
    items = [(plan['hosts'], s, r, lams) for s in slots for r in range(int(reps))]
    with Pool(int(nproc)) as p:
        rows = [x for rs in p.map(one, items, chunksize=1) for x in rs]
    def _tb(c):
        q = c['q5_q25_q50_q75_q95']
        return dict(median=c['median']['median'], ci95=c['median']['ci95'], q5=q[0], q95=q[4], n=c['median']['n'])
    TB = {b: _tb(T['cells']['all|%s' % b]['rough_oc']) for b in ('small', 'large')}
    bin_ = lambda ml: 'large' if ml >= 2.0 else ('small' if ml >= 0.5 else None)
    res = dict(n_slots=len(slots), reps=int(reps), lambdas=lams, train_all_rough_oc=TB,
               train_large_by_class={c.split('|')[0]: T['cells'][c]['rough_oc']['median']['median'] for c in T['cells'] if c.endswith('|large')},
               by_lambda={}, rows=rows)
    ok = [r for r in rows if 'err' not in r]
    for lam in lams:
        g = [r for r in ok if r['lam'] == lam]
        d = dict(n=len(g), reached_volume=float(np.mean([r['stop'] == 'volume_target' for r in g])) if g else None,
                 holes_reject=int(sum(bool(r['holes_reject']) for r in g)),
                 fat_share=boot_med([r['fat_share'] for r in g]), finger_ml=boot_med([r['finger_ml'] for r in g]),
                 **{'%s_%s' % (w, k): boot_med([r[w][k] for r in g]) for w in ('raw', 'final') for k in KEYS})
        sc = 0.0
        for b, t in TB.items():
            gb = [r['final']['rough_oc'] for r in g if bin_(r['ml']) == b and r['final']['rough_oc'] is not None]
            st = boot_med(gb); st['in_q5_q95'] = float(np.mean([t['q5'] <= v <= t['q95'] for v in gb])) if gb else None
            d['final_rough_oc_' + b] = st
            if st['median'] is not None:
                sc += abs(st['median'] - t['median']) / max((t['ci95'][1] - t['ci95'][0]) / 2, 0.005)
        d['score'] = sc
        res['by_lambda'][str(lam)] = d
    fit = min(lams, key=lambda l: res['by_lambda'][str(l)]['score'])
    res['fitted_lambda'] = fit
    res['fitted_inside_train_ci'] = {b: bool(res['by_lambda'][str(fit)]['final_rough_oc_' + b]['median'] is not None and
                                             t['ci95'][0] <= res['by_lambda'][str(fit)]['final_rough_oc_' + b]['median'] <= t['ci95'][1]) for b, t in TB.items()}
    Path(out).write_text(json.dumps(res, indent=1, default=float))
    f = lambda s: '-' if s.get('median') is None else '%.3f [%.3f, %.3f] n%d' % (s['median'], *s['ci95'], s['n'])
    print('TRAIN rough_oc', {b: '%.3f [%.3f, %.3f] q95 %.3f' % (t['median'], *t['ci95'], t['q95']) for b, t in TB.items()})
    for lam in lams:
        b = res['by_lambda'][str(lam)]
        print('lambda %-5s n %3d reached %.2f holes_reject %d score %.1f | large %s in_q %s | small %s in_q %s | fat_share %s finger_ml %s | defects %s' % (
            lam, b['n'], b['reached_volume'] or 0, b['holes_reject'], b['score'], f(b['final_rough_oc_large']), b['final_rough_oc_large'].get('in_q5_q95'),
            f(b['final_rough_oc_small']), b['final_rough_oc_small'].get('in_q5_q95'), f(b['fat_share']), f(b['finger_ml']), f(b['final_defects_cm2'])))
    print('fitted lambda', fit, 'inside TRAIN CI', res['fitted_inside_train_ci'])


if __name__ == '__main__':
    main(*sys.argv[1:])
