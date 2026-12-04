"""Fit the single extrapancreatic resistance (params.EXTRAPANC_R, grow.build_fields: R + x on growable label-0 voxels) to the
TRAIN tumour face-shell share on label 0 (fieldca.calib.label_fill, LABEL_FILL_TRAIN.json, solid classes). Pilot-size, CPU.
Growth as scripts/fit_surface_tension.py (first valid host of the slot's host order, grow_c7 crop, build_fields with the
phase rule, seed candidates + FOV filter, REPS seeds, paired seed / CA rng across the grid, SURFACE_TENSION fixed, to the
slot's target volume, then fill holes / HARD_HU / no-holes closing); slot gates not applied.
Measured per final mask: shell_label0 (6-face shell minus mask, share on label 0), rough_oc, fat_share, ml.
Score = |median synthetic shell_label0 - TRAIN median| / max(TRAIN CI half-width, 0.01), for the POOLED TRAIN solid lesions
(phase difference judged a cohort / annotation effect, DESIGN) and, reported beside it, per phase. Fitted x = minimum pooled score.
usage: python scripts/fit_extrapanc.py PLAN.json LABEL_FILL_TRAIN.json OUT.json [REPS] [NPROC] [X comma list]"""
import json, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fieldca import site as _site                  # noqa: E402,F401
from fieldca.place import params as P              # noqa: E402


def shell0(fin, lab):
    from scipy import ndimage as ndi
    sh = ndi.binary_dilation(fin, ndi.generate_binary_structure(3, 1)) & ~fin
    return float((lab[sh] == 0).mean()) if sh.any() else None


def one(item):
    import torch, nibabel as nib
    torch.set_num_threads(1)
    from fieldca.field import field_wrap as fw
    from fieldca.place import grow as G
    from fieldca.gen import fov_duct as FD
    from fieldca.calib import roughness as RG
    plan_hosts, slot, rep, xs = item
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
        base = G.build_fields(fw, lab, ct, sp, slot['phase'], extrapanc_r=0.0)
        cands, r_eq = G.seed_candidates(lab, ct, sp, slot, base)
        if len(cands): cands = cands[FD.seed_ok(cands + lo, lab0.shape, sp, r_eq)]
        if not len(cands): continue
        rng = np.random.default_rng([int(slot['rng_seed']), int(rep), 20261205])
        c = tuple(int(x) for x in cands[rng.integers(len(cands))]); ca_seed = int(rng.integers(1, 2 ** 31 - 1))
        vox_ml = float(np.prod(sp)) / 1000
        for x in xs:
            fields = G.build_fields(fw, lab, ct, sp, slot['phase'], extrapanc_r=x)
            seed = np.zeros(lab.shape, bool); seed[c] = True
            model = fw.FieldWrap(lab, fields, seed_mask=seed, rng_seed=ca_seed, surface_tension=float(P.SURFACE_TENSION or 0.0))
            stop = 'step_cap'
            while model.state.step < 900:
                if (model.state.labels == P.TUMOUR).sum() * vox_ml >= slot['target_ml']: stop = 'volume_target'; break
                model.step()
            raw = model.state.labels == P.TUMOUR
            tmp = lab.copy(); tmp[raw] = P.TUMOUR
            fin = G.fill_label_holes(tmp, lab)[0] == P.TUMOUR
            fin &= ct <= P.HARD_HU
            fin, _, hinfo = FD.close_label(fin, lab)
            out.append(dict(slot=slot.get('slot'), cls=slot['att_class'], phase=slot['phase'], target_ml=slot['target_ml'], host=host,
                            rep=rep, x=x, stop=stop, steps=int(model.state.step), ml=float(fin.sum() * vox_ml),
                            shell_label0=shell0(fin, lab), rough_oc=RG.rough(fin, sp).get('rough_oc'),
                            fat_share=float((fin & (lab == 0)).sum() / max(fin.sum(), 1))))
        return out
    return [dict(slot=slot.get('slot'), rep=rep, err='no valid host / seed')]


def boot(x, n=2000, seed=0):
    x = np.asarray([v for v in x if v is not None], float)
    if len(x) < 3: return dict(n=int(len(x)), median=float(np.median(x)) if len(x) else None)
    b = np.median(np.random.default_rng(seed).choice(x, (n, len(x))), axis=1)
    return dict(n=int(len(x)), median=float(np.median(x)), ci95=[float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))],
                q5_q95=[float(np.percentile(x, 5)), float(np.percentile(x, 95))])


def main(plan_path, train_json, out, reps=2, nproc=16, xs='0,1,2,4,8,16'):
    plan = json.loads(Path(plan_path).read_text()); tr = json.loads(Path(train_json).read_text())
    xs = [float(v) for v in str(xs).split(',')]
    sol = [l for l in tr['lesions'] if l['cls'] in ('hypo', 'iso', 'hyper')]
    T = dict(pooled=boot([l['shell_label0'] for l in sol]))
    for ph in ('Non-contrast', 'Arterial', 'Venous'): T[ph] = boot([l['shell_label0'] for l in sol if l['phase'] == ph])
    slots = [s for s in plan['slots'] if s['target_ml'] >= 0.5 and s['att_class'] != 'cyst']
    items = [(plan['hosts'], s, r, xs) for s in slots for r in range(int(reps))]
    with Pool(int(nproc)) as p:
        rows = [x for rs in p.map(one, items, chunksize=1) for x in rs]
    res = dict(method=__doc__.split('usage')[0], train=T, grid=xs, surface_tension=P.SURFACE_TENSION, by_x={}, rows=rows)
    hw = lambda t: max((t['ci95'][1] - t['ci95'][0]) / 2, 0.01)
    for x in xs:
        rr = [r for r in rows if r.get('x') == x]
        e = dict(all=boot([r['shell_label0'] for r in rr]), rough_oc=boot([r['rough_oc'] for r in rr]),
                 fat_share=boot([r['fat_share'] for r in rr]), reached=float(np.mean([r['stop'] == 'volume_target' for r in rr])) if rr else None)
        for ph in ('Non-contrast', 'Arterial', 'Venous'): e[ph] = boot([r['shell_label0'] for r in rr if r['phase'] == ph])
        e['score_pooled'] = abs(e['all']['median'] - T['pooled']['median']) / hw(T['pooled']) if e['all'].get('median') is not None else None
        res['by_x'][str(x)] = e
    ok = {k: v for k, v in res['by_x'].items() if v['score_pooled'] is not None}
    res['fitted'] = float(min(ok, key=lambda k: ok[k]['score_pooled'])) if ok else None
    Path(out).parent.mkdir(parents=True, exist_ok=True); Path(out).write_text(json.dumps(res, indent=1))
    f = lambda b: '-' if not b or b.get('median') is None else ('%.3f' % b['median'] + (' [%.3f, %.3f]' % tuple(b['ci95']) if 'ci95' in b else '') + ' n%d' % b['n'])
    print('TRAIN shell_label0', {k: f(v) for k, v in T.items()})
    for k, e in res['by_x'].items():
        print('x %-5s score %s | all %s | NC %s | Art %s | Ven %s | rough_oc %s | fat %s | reached %s' % (
            k, '-' if e['score_pooled'] is None else '%.1f' % e['score_pooled'], f(e['all']), f(e['Non-contrast']), f(e['Arterial']),
            f(e['Venous']), f(e['rough_oc']), f(e['fat_share']), e['reached']))
    print('fitted', res['fitted'])


if __name__ == '__main__':
    main(*sys.argv[1:])
