"""P8 (stage C, 2026-12-04): fat / vessel-facing edge of the render recalibrated on the TRAIN boundary_rim operator.
Target (TRAIN, boundary_rim train_all rows): inner_rim_nonpan = innermost label layer facing non-pancreas (fat, duct, vessel)
minus the label interior at 1.5-3 mm, per class x phase cell (n >= 10, else class pooled; median and bootstrap CI).
Synthetic: every non-tiny case of the CALIBRATION run (old pilot masks, not the stage-C pilot that is the check) is re-rendered
with the default interior ('field') and the fat-side edge (sigma_f, x0_f) of the grid (render_c7.render_case edges_override;
pancreas side unchanged) into a copy (OUT/grid/<sigma>_<x0>/cases/<case>; source untouched) and measured with
boundary_rim.profile_stats. Score of a grid point = median over cases of |synthetic - TRAIN median| / max(CI half-width, 1 HU);
sigma_f >= the TRAIN aorta|fat PSF floor (as fat_edge_cal). The image-level targets stay as in the slot.
usage: python -m fieldca.calib.p8_cal OUT_DIR BOUNDARY_RIM_TRAIN_ALL.json RUN_DIR [NPROC]"""
import json, shutil, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np

from fieldca import site as _site

SIGMAS = (1.4, 1.8, 2.2, 2.6)
X0S = (0.5, 0.0, -0.4, -0.8)


def _one(item):
    from fieldca.gen.render_c7 import render_case
    from fieldca.calib import boundary_rim as BR
    src, dst, edges, it = item
    dst = Path(dst)
    try:
        if not (dst / 'ct_v2.nii.gz').exists():
            dst.mkdir(parents=True, exist_ok=True)
            for f in ('meta_v2.json', 'label_v2.nii.gz', 'narrowed.npz', 'inpaint.npz', 'absorbed.npz'):
                if (Path(src) / f).exists(): shutil.copyfile(Path(src) / f, dst / f)
            att = json.loads(_site.inp('attenuation_calib').read_text())
            fc = json.loads(_site.inp('field_cal').read_text())
            from fieldca.gen import interior_field as IF
            _, st = render_case(dst, None, att, edges_override=edges, interior='field',
                                field_params={k: fc['chosen_params'][k] for k in IF.DEFAULT}, interior_train=it)
            if st != 'RENDERED': return dict(case=dst.name, err=st)
        return BR._syn_one(dst)
    except Exception as e:
        return dict(case=dst.name, err=repr(e))


def main(out, rim_json, run, nproc=16):
    from fieldca.calib.boundary_rim import boot_med
    from fieldca.gen.render_c7 import V3_EDGES
    floor = float(json.loads(_site.inp('psf_train').read_text())['summary']['aorta|fat']['sigma_median'])
    it = json.loads(_site.inp('interior_train').read_text())
    R = [r for r in json.loads(Path(rim_json).read_text())['rows'] if 'err' not in r and r.get('real', {}).get('inner_rim_nonpan') is not None]
    tg = {}
    for r in R:
        for k in ('%s|%s' % (r['cls'], r['phase']), '%s|pooled' % r['cls']):
            tg.setdefault(k, []).append(r['real']['inner_rim_nonpan'])
    T = {k: boot_med(v) for k, v in tg.items()}
    cases = [d for d in sorted((Path(run) / 'cases').glob('S*')) if (d / 'meta_v2.json').exists()
             and json.loads((d / 'meta_v2.json').read_text())['slot'].get('size_bin') != 'tiny']
    sig = sorted(set(SIGMAS) | {round(floor, 2)})
    grid = [(s, x) for s in sig if s >= floor for x in X0S]
    items = [(str(d), str(Path(out) / 'grid' / ('%g_%g' % g) / 'cases' / d.name), dict(pan=V3_EDGES['pan'], fat=g), it) for g in grid for d in cases]
    items += [(str(d), str(Path(out) / 'grid' / 'current' / 'cases' / d.name), V3_EDGES, it) for d in cases]
    with Pool(nproc) as p:
        rows = p.map(_one, items, chunksize=1)
    keys = ['%g_%g' % g for g in grid] + ['current']
    res = dict(floor_sigma=floor, grid=grid, current=V3_EDGES['fat'], targets={k: v for k, v in T.items()}, by_grid={})
    for gi, key in enumerate(keys):
        rr = rows[gi * len(cases):(gi + 1) * len(cases)]
        sc, per = [], []
        for r in rr:
            if 'err' in r or r.get('real', {}).get('inner_rim_nonpan') is None: per.append(dict(case=r.get('case'), err=r.get('err'))); continue
            c = '%s|%s' % (r['cls'], r['phase']); t = T.get(c)
            if t is None or t['n'] < 10: c = '%s|pooled' % r['cls']; t = T.get(c)
            if t is None or t.get('median') is None: continue
            hw = max((t['ci95'][1] - t['ci95'][0]) / 2, 1.0)
            v = r['real']['inner_rim_nonpan']; sc.append(abs(v - t['median']) / hw)
            per.append(dict(case=r['case'], cell=c, v=v, T=t['median'], ci=t['ci95'], in_ci=bool(t['ci95'][0] <= v <= t['ci95'][1])))
        res['by_grid'][key] = dict(score=float(np.median(sc)) if sc else None, n=len(sc), in_ci=int(sum(1 for x in per if x.get('in_ci'))), rows=per)
    ok = {k: v for k, v in res['by_grid'].items() if k != 'current' and v['score'] is not None}
    res['chosen'] = min(ok, key=lambda k: ok[k]['score']) if ok else None
    Path(out).mkdir(parents=True, exist_ok=True)
    (Path(out) / 'P8_CAL.json').write_text(json.dumps(res, indent=1, default=float))
    print('TRAIN inner_rim_nonpan', {k: (round(v['median'], 1) if v.get('median') is not None else None, v['n']) for k, v in sorted(T.items())})
    for k, v in res['by_grid'].items():
        print('%-10s score %s in TRAIN CI %d / %d | %s' % (k, '-' if v['score'] is None else '%.2f' % v['score'], v['in_ci'], v['n'],
              ' '.join('%s %.1f' % (x['case'][:5], x['v']) for x in v['rows'] if 'v' in x)))
    print('chosen', res['chosen'], 'current', V3_EDGES['fat'], 'floor', floor)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 16)
