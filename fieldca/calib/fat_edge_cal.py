"""Fat-side edge of the render calibrated to REAL TRAIN tumour|fat interfaces (visual QC item 4, 2026-12-04).

Target (TRAIN): VISQC_TARGETS.json fat_edge (fieldca.calib.visqc_targets): psf_fit.edge tumour|fat fits (rms < 0.2) of the REAL
TRAIN lesions, 3D signed distance and in-plane (axial) signed distance; 10-90 % width = 2.563 sigma.
Synthetic: the same operator on rendered cases (ct_v2 / label_v2; lesion = 28, outside = label 0 with fat ring).
Grid: every rendered case of the given staging runs is re-composed (fieldca.gen.render_c7.render_case, the same code, the case's
own saved DiffTumor candidate, pancreas-side edge unchanged) with fat-side edge (sigma_f, x0_f) from the grid, into a COPY of the
case directory (OUT/grid/<sigma>_<x0>/cases/<case>); the source runs are not touched. Physical floor: no image edge can be sharper
than the scanner PSF, so sigma_f >= the TRAIN aorta|fat PSF (psf_train summary 'aorta|fat' sigma_median, 1.16 mm, n 14); the C6
value 0.6 mm is below it (and below the in-plane voxel size), which renders the label's voxel staircase. Chosen value: among grid
points with sigma_f >= the floor, the one whose median synthetic in-plane 10-90 % width and median x0 are closest to the TRAIN
medians (|d width| / TRAIN width CI half-range + |d x0| / TRAIN x0 CI half-range); the 3D operator is reported beside it.
usage: python -m fieldca.calib.fat_edge_cal OUT_DIR RUN_DIR [RUN_DIR ...]"""
import json, shutil, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np

from fieldca import site as _site

SIGMAS = (0.6, 1.0, 1.4, 1.8, 2.2)     # + the PSF floor itself (added in main)
X0S = (0.5, 0.0, -0.4)
Z_1090 = 2 * 1.2816


class SavedCandidate:
    """Sampler stand-in: returns the DiffTumor candidate the case was rendered with (difftumor_candidate.npz of the source)."""

    def __init__(self, src):
        self.src = Path(src)

    def sample(self, ctimg, tumor, name):
        z = np.load(self.src / name / 'difftumor_candidate.npz')
        return z['cand'].astype(np.float32), z['cropaff'], dict(saved_candidate=True)


def measure(d):
    import nibabel as nib
    from fieldca.calib import psf_fit as PF
    d = Path(d)
    li = nib.load(str(d / 'label_v2.nii.gz')); lab = np.asarray(li.dataobj).astype(np.int16)
    sp = tuple(float(s) for s in li.header.get_zooms()[:3])
    ct = np.asarray(nib.load(str(d / 'ct_v2.nii.gz')).dataobj).astype(np.float32)
    t = lab == 28
    out = dict(case=d.name)
    for k, ip in (('3d', False), ('in_plane', True)):
        f = PF.edge(ct, lab, t, lab == 0, sp, 3.0, need_fat=True, in_plane=ip)
        out[k] = None if f is None or f['rms'] >= 0.2 else dict(sigma=f['sigma'], x0=f['x0'], width_10_90=Z_1090 * f['sigma'], rms=f['rms'])
    return out


def _one(item):
    src, case, dst, edges = item
    from fieldca.gen.render_c7 import render_case
    try:
        dd = Path(dst) / 'cases' / case
        dd.mkdir(parents=True, exist_ok=True)
        for f in ('meta_v2.json', 'label_v2.nii.gz', 'narrowed.npz'):
            if (Path(src) / case / f).exists(): shutil.copyfile(Path(src) / case / f, dd / f)
        att = json.loads(_site.inp('attenuation_calib').read_text())
        if edges is None:                                              # the case as rendered (copy only)
            shutil.copyfile(Path(src) / case / 'ct_v2.nii.gz', dd / 'ct_v2.nii.gz'); st = 'COPIED'
        else:
            _, st = render_case(dd, SavedCandidate(src), att, edges_override=edges)
        r = measure(dd) if st in ('RENDERED', 'COPIED') else dict(case=case)
        r['status'] = st
        return r
    except Exception as e:
        return dict(case=case, error=repr(e))


def med(v):
    v = [x for x in v if x is not None]
    return dict(n=len(v), median=float(np.median(v)) if v else None)


def main(out, runs, nproc=16):
    from fieldca.gen.render_c7 import C6_EDGES
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    vt = json.loads(_site.work('calib', 'VISQC_TARGETS.json').read_text())['fat_edge']
    T = dict(in_plane=vt['all_in_plane'], d3=vt['all'])
    cases = []
    for run in runs:
        src = Path(run) / 'cases'
        for d in sorted(src.iterdir()):
            if (d / 'ct_v2.nii.gz').exists() and (d / 'difftumor_candidate.npz').exists():
                cases.append((str(src), d.name))
    floor = float(json.loads(_site.inp('psf_train').read_text())['summary']['aorta|fat']['sigma_median'])
    sig = sorted(set(SIGMAS) | {round(floor, 2)})
    grid = [('as_rendered', None)] + [('%.2f_%+.1f' % (s, x), dict(pan=C6_EDGES['pan'], fat=(s, x))) for s in sig for x in X0S]
    items = [(src, case, str(out / 'grid' / g), e) for g, e in grid for src, case in cases]
    with Pool(nproc) as p:
        rows = p.map(_one, items, chunksize=1)
    res = dict(train=T, cases=[c for _, c in cases], grid={})
    for (g, e), i in zip(grid, range(0, len(items), len(cases))):
        R = rows[i:i + len(cases)]
        res['grid'][g] = dict(edges=e, rows=R, **{k: dict(sigma=med([(r.get(k) or {}).get('sigma') for r in R]),
                                                           x0=med([(r.get(k) or {}).get('x0') for r in R]),
                                                           width_10_90=med([(r.get(k) or {}).get('width_10_90') for r in R]))
                                                  for k in ('3d', 'in_plane')})
    tw, tx = T['in_plane']['width_10_90'], T['in_plane']['x0']
    hw = (tw['ci95'][1] - tw['ci95'][0]) / 2; hx = (tx['ci95'][1] - tx['ci95'][0]) / 2
    score = {}
    for g, v in res['grid'].items():
        w, x = v['in_plane']['width_10_90']['median'], v['in_plane']['x0']['median']
        score[g] = None if (w is None or x is None) else abs(w - tw['median']) / hw + abs(x - tx['median']) / hx
    ok = {g: s for g, s in score.items() if s is not None and g != 'as_rendered' and res['grid'][g]['edges']['fat'][0] >= round(floor, 2)}
    res['psf_floor_sigma'] = floor
    res['score'] = score; res['chosen'] = min(ok, key=ok.get) if ok else None
    res['chosen_edges'] = res['grid'][res['chosen']]['edges'] if res['chosen'] else None
    (out / 'FAT_EDGE_CAL.json').write_text(json.dumps(res, indent=1, default=float))
    L = ['FAT EDGE CAL: TRAIN in-plane width %.2f [%.2f, %.2f] x0 %.2f [%.2f, %.2f] n %d | 3D width %.2f x0 %.2f n %d' % (
        tw['median'], *tw['ci95'], tx['median'], *tx['ci95'], tw['n'], T['d3']['width_10_90']['median'], T['d3']['x0']['median'],
        T['d3']['width_10_90']['n'])]
    for g, v in res['grid'].items():
        a, b = v['in_plane'], v['3d']
        L.append('  %-12s in-plane width %s x0 %s (n %d) | 3D width %s x0 %s (n %d) | score %s' % (
            g, _r(a['width_10_90']['median']), _r(a['x0']['median']), a['width_10_90']['n'], _r(b['width_10_90']['median']),
            _r(b['x0']['median']), b['width_10_90']['n'], _r(score[g])))
    L.append('  PSF floor (TRAIN aorta|fat sigma) %.2f mm; chosen (sigma_f >= floor) %s -> %s' % (floor, res['chosen'], res['chosen_edges']))
    (out / 'FAT_EDGE_CAL.txt').write_text('\n'.join(L) + '\n'); print('\n'.join(L))


def _r(v):
    return None if v is None else round(v, 2)


if __name__ == '__main__':
    a = sys.argv[1:]
    n = int(a[a.index('--nproc') + 1]) if '--nproc' in a else 16
    if '--nproc' in a: k = a.index('--nproc'); a = a[:k] + a[k + 2:]
    main(a[0], a[1:], n)
