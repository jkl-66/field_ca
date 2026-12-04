"""TRAIN measurements behind the visual-QC fixes of C7-v3 (2026-12-04). Same lesion rows as fieldca.calib.lesion_targets
(LESION_TARGETS.json 'lesions': REAL TRAIN, Non-contrast / Arterial / Venous, class from fieldca.calib.attenuation).

Per lesion component (label 28, 26-connected, as lesion_targets):
  duct      holes  = binary_fill_holes(lesion) & ~lesion (3D enclosed holes of the lesion label)
            duct_hole_vox   holes labelled 21 (pancreatic duct) -> "enclosed duct" (visual QC item 2)
            duct_env_vox    duct voxels inside the 3 mm closing envelope of the lesion (fieldca.gen.grow_c7.occlusion operator:
                            a duct tunnelling through the lesion is not a 3D hole but is inside its extent)
            duct_touch      any duct voxel face-adjacent to the lesion
  fat edge  fieldca.calib.psf_fit.edge(ct, lab, lesion, lab == 0, sp, 3.0, need_fat=True): erf fit of the tumour|fat profile
            (outside tissue = label 0 with 2-4 mm ring median < -30 HU); width_10_90 = 2 x 1.2816 x sigma; fits with rms < 0.2;
            3D signed distance (as PSF_FIT_TRAIN) and in-plane signed distance (in_plane=True: the axial-slice edge)
  fov       lesion bounding-box margin to every volume face (mm, per axis) -> how often a REAL TRAIN lesion sits within
            max(5 mm, 2 slices) of a face
Host pool (hosts/HOSTS.json, status ELIGIBLE): does the gland (17-21) touch a z face (first / last slice)?
usage: python -m fieldca.calib.visqc_targets OUT.json [NPROC]"""
import json, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np

from fieldca import site as _site

Z_1090 = 2 * 1.2816
DUCT = 21
GLAND_DUCT = (17, 18, 19, 20, 21)


from fieldca.gen.fov_duct import fov_margin_mm, fov_required_mm   # one operator for grow, QC and TRAIN


def duct_measures(M, L, sp):
    from scipy import ndimage as ndi
    from fieldca.gen.grow_c7 import occlusion
    holes = ndi.binary_fill_holes(M) & ~M
    env = occlusion(M, L, sp, DUCT)
    touch = ndi.binary_dilation(M) & ~M & (L == DUCT)
    v = float(np.prod(sp)) / 1000
    return dict(hole_vox=int(holes.sum()), duct_hole_vox=int((holes & (L == DUCT)).sum()),
                duct_hole_ml=float((holes & (L == DUCT)).sum() * v), duct_env_vox=int(env.sum()), duct_env_ml=float(env.sum() * v),
                duct_touch=bool(touch.any()), duct_in_case=bool((L == DUCT).any()))


def measure(item):
    import nibabel as nib
    from scipy import ndimage as ndi
    from fieldca.calib import psf_fit as PF
    case, ctp, lbp, comps = item
    try:
        li = nib.load(lbp); lab = np.asarray(li.dataobj).astype(np.int16); sp = tuple(float(s) for s in li.header.get_zooms()[:3])
        ct = np.asarray(nib.load(ctp).dataobj).astype(np.float32)
        cc, _ = ndi.label(lab == 28, np.ones((3, 3, 3)))
        out = {}
        for comp in comps:
            t = cc == comp
            if not t.any():
                out[comp] = dict(error='empty component'); continue
            fov = fov_margin_mm(t, sp)
            zz = np.argwhere(t); mm = np.ceil(12 / np.asarray(sp)).astype(int)
            lo = np.maximum(zz.min(0) - mm, 0); hi = np.minimum(zz.max(0) + 1 + mm, t.shape)
            sl = tuple(slice(a, b) for a, b in zip(lo, hi))
            r = dict(sp=list(sp), fov_margin_mm=fov, fov_ok=bool(all(f >= q for f, q in zip(fov, fov_required_mm(sp)))))
            r.update(duct_measures(t[sl], lab[sl], sp))
            f = PF.edge(ct, lab, t, lab == 0, sp, 3.0, need_fat=True)
            r['fat_edge'] = None if f is None else dict(sigma=f['sigma'], x0=f['x0'], rms=f['rms'], contrast=f['contrast'],
                                                         width_10_90=Z_1090 * f['sigma'])
            f2 = PF.edge(ct, lab, t, lab == 0, sp, 3.0, need_fat=True, in_plane=True)
            r['fat_edge_2d'] = None if f2 is None else dict(sigma=f2['sigma'], x0=f2['x0'], rms=f2['rms'], contrast=f2['contrast'],
                                                             width_10_90=Z_1090 * f2['sigma'])
            out[comp] = r
        return case, out
    except Exception as e:
        return case, dict(error=repr(e))


def host_face(item):
    import nibabel as nib
    cid, lbp = item
    try:
        im = nib.load(lbp); lab = np.asarray(im.dataobj)
        codes = nib.aff2axcodes(im.affine); zax = [i for i, a in enumerate(codes) if a in 'SI'][0]
        g = np.isin(lab, GLAND_DUCT)
        if not g.any(): return dict(case_id=cid, error='no gland')
        pz = np.where(g.any(axis=tuple(i for i in range(3) if i != zax)))[0]
        n = lab.shape[zax]; zmm = float(im.header.get_zooms()[zax])
        return dict(case_id=cid, nz=int(n), z_mm=zmm, gland_z=[int(pz.min()), int(pz.max())],
                    touches_z_face=bool(pz.min() == 0 or pz.max() == n - 1),
                    gland_margin_mm=float(min(pz.min(), n - 1 - pz.max()) * zmm))
    except Exception as e:
        return dict(case_id=cid, error=repr(e))


def boot_share(x, n=2000, seed=0):
    x = np.asarray(x, float)
    if not len(x): return dict(n=0, share=None, ci95=None)
    rng = np.random.default_rng(seed)
    b = rng.choice(x, (n, len(x))).mean(1)
    return dict(n=int(len(x)), k=int(x.sum()), share=float(x.mean()), ci95=[float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))])


def boot_median(x, n=2000, seed=0):
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], float)
    if not len(x): return dict(n=0, median=None, ci95=None)
    rng = np.random.default_rng(seed)
    b = np.median(rng.choice(x, (n, len(x))), 1)
    return dict(n=int(len(x)), median=float(np.median(x)), q25_q75=[float(v) for v in np.percentile(x, [25, 75])],
                ci95=[float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))])


def aggregate(rows, hosts):
    from fieldca.calib.attenuation import CLASSES
    ok = [r for r in rows if r.get('v') and 'error' not in r['v']]
    res = dict(n_lesions=len(rows), n_measured=len(ok), duct={}, fat_edge={}, fov={}, hosts={})
    for c in list(CLASSES) + ['all']:
        R = [r for r in ok if c == 'all' or r['cls'] == c]
        D = [r for r in R if r['v']['duct_in_case']]
        res['duct'][c] = dict(enclosed_duct=boot_share([r['v']['duct_hole_vox'] > 0 for r in R]),
                              enclosed_duct_in_cases_with_duct=boot_share([r['v']['duct_hole_vox'] > 0 for r in D]),
                              enclosed_duct_ml=boot_median([r['v']['duct_hole_ml'] for r in R if r['v']['duct_hole_vox'] > 0]),
                              duct_in_envelope=boot_share([r['v']['duct_env_vox'] > 0 for r in R]),
                              duct_in_envelope_ml=boot_median([r['v']['duct_env_ml'] for r in R if r['v']['duct_env_vox'] > 0]),
                              duct_touch=boot_share([r['v']['duct_touch'] for r in R]))
        for key, nm in (('fat_edge', c), ('fat_edge_2d', c + '_in_plane')):
            F = [r['v'][key] for r in R if r['v'].get(key) and r['v'][key]['rms'] < 0.2]
            res['fat_edge'][nm] = dict(sigma=boot_median([f['sigma'] for f in F]), x0=boot_median([f['x0'] for f in F]),
                                       width_10_90=boot_median([f['width_10_90'] for f in F]),
                                       n_fit_attempted=sum(1 for r in R if r['v'].get(key)))
        res['fov'][c] = boot_share([not r['v']['fov_ok'] for r in R])
    for zr, sel in (('z_le_1p5', lambda r: r['v']['sp'][2] <= 1.5), ('z_gt_1p5', lambda r: r['v']['sp'][2] > 1.5)):
        F = [r['v']['fat_edge'] for r in ok if sel(r) and r['v'].get('fat_edge') and r['v']['fat_edge']['rms'] < 0.2]
        res['fat_edge']['all_' + zr] = dict(sigma=boot_median([f['sigma'] for f in F]), x0=boot_median([f['x0'] for f in F]),
                                            width_10_90=boot_median([f['width_10_90'] for f in F]))
    H = [h for h in hosts if 'error' not in h]
    res['hosts'] = dict(n_eligible=len(hosts), n_measured=len(H), touches_z_face=boot_share([h['touches_z_face'] for h in H]),
                        gland_margin_lt_5mm=boot_share([h['gland_margin_mm'] < 5.0 for h in H]),
                        errors=[h for h in hosts if 'error' in h])
    return res


def main(out, nproc=16):
    lt = json.loads(_site.inp('lesion_targets').read_text())
    MAN = {r['case_id']: r for r in json.loads(_site.inp('panvasc_manifest').read_text())['real_train']}
    by_case = {}
    for r in lt['lesions']:
        if r['case'] in MAN: by_case.setdefault(r['case'], []).append(r['comp'])
    items = [(c, MAN[c]['ct'], MAN[c]['label'], comps) for c, comps in sorted(by_case.items())]
    hosts = [h for h in json.loads(Path(_site.work('hosts', 'HOSTS.json')).read_text())['rows'] if h['status'] == 'ELIGIBLE']
    with Pool(nproc) as p:
        meas = dict(p.map(measure, items, chunksize=1))
        hres = p.map(host_face, [(h['case_id'], h['label']) for h in hosts], chunksize=4)
    rows = []
    for r in lt['lesions']:
        m = meas.get(r['case'], {})
        v = m.get(r['comp']) if isinstance(m, dict) and 'error' not in m else m
        rows.append(dict(case=r['case'], comp=r['comp'], cls=r['cls'], phase=r['phase'], grade=r['grade'], ml=r['ml'], v=v))
    res = aggregate(rows, hres)
    res['lesions'] = rows; res['host_rows'] = hres
    Path(out).write_text(json.dumps(res, indent=1, default=float))
    print(report(res))
    return res


def report(res):
    L = ['VISQC TARGETS: lesions %d measured %d' % (res['n_lesions'], res['n_measured'])]
    for c, d in res['duct'].items():
        e, v, t = d['enclosed_duct'], d['duct_in_envelope'], d['duct_touch']
        L.append('  duct %-5s enclosed %s/%s = %.3f %s  ml median %s | in 3 mm envelope %s/%s = %.3f %s | touching %.3f' % (
            c, e['k'], e['n'], e['share'], [round(x, 3) for x in e['ci95']], d['enclosed_duct_ml']['median'],
            v['k'], v['n'], v['share'], [round(x, 3) for x in v['ci95']], t['share']))
    for c, d in res['fat_edge'].items():
        w = d['width_10_90']
        L.append('  fat edge %-14s n %s sigma %s x0 %s width10-90 %s ci %s' % (
            c, w['n'], None if d['sigma']['median'] is None else round(d['sigma']['median'], 2),
            None if d['x0']['median'] is None else round(d['x0']['median'], 2),
            None if w['median'] is None else round(w['median'], 2), w['ci95'] and [round(x, 2) for x in w['ci95']]))
    for c, d in res['fov'].items():
        L.append('  real lesion within max(5 mm, 2 slices) of a face %-5s %s/%s = %s' % (c, d.get('k'), d['n'], d['share']))
    h = res['hosts']
    L.append('  hosts: eligible %d measured %d gland touches a z face %s/%s = %.3f %s; gland margin < 5 mm %s' % (
        h['n_eligible'], h['n_measured'], h['touches_z_face']['k'], h['touches_z_face']['n'], h['touches_z_face']['share'],
        [round(x, 3) for x in h['touches_z_face']['ci95']], h['gland_margin_lt_5mm']['k']))
    return '\n'.join(L)


if __name__ == '__main__':
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 16)
