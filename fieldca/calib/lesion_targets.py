"""Per-lesion TRAIN measurements for the C7 forward model and the C7 mask acceptance (all on REAL TRAIN lesions, the
same rows and class assignment as fieldca.calib.attenuation.train_rows).

Forward model (intrinsic lesion value)
  The image of a lesion is its intrinsic value blurred by the scanner and the label-to-edge offset. The measured TRAIN
  edge of visible lesions (inputs.psf_train, tumour|pancreas erf fit: sigma_T, x0_T) reaches 99 % of the lesion contrast
  at depth D = -x0_T + 2.326 sigma_T below the label surface (ndtr(2.326) = 0.99; the 0.99 level is the stated choice).
  A TRAIN lesion is "large enough" when it has >= 20 voxels at depth >= D (the extent2 core floor); its core is then
  unaffected by blur and gives the intrinsic value:
    core_HU      median HU of the voxels at depth >= D
    ring_HU      median HU of pancreas 2-6 mm outside, -50..250 HU (the render's ring, fieldca.gen.render_c7.compose_c7;
                 < 50 voxels: any tissue 2-6 mm outside, -20..250 HU, as the render)
    delta_intr   ring_HU - core_HU (hypo / iso / hyper); cyst uses core_HU (absolute)
  Quantiles per class x phase over the qualifying lesions (n >= 10, else the cell has no intrinsic target).
Image statistics per size bin (QC of the rendered image): delta and HU_med with the lesion_calib operator (the
  attenuation rows), per class x phase x size bin (tiny < 0.5, small 0.5-2, large >= 2 ml).
Mask acceptance (fieldca.gen.grow_c7), every operator the same as on the synthetic mask:
  fat_frac      fraction of label voxels < -20 HU            -> q95 per contact grade (none / abut / encase)
  sphericity    fieldca.place.grow.shape_stats              -> q5 per class x grade, phases pooled (geometric); a cell
                                                               with < 10 lesions uses the grade over all classes
  ring_median   fieldca.place.grow.ring_median (2-6 mm pancreas) -> q5 per phase (host ring HU floor)
  extent_mm     bounding-box extent (max over axes)          -> share of TRAIN lesions above the 76 mm DiffTumor crop,
                                                               per geometry cell (report: mass the hard cap truncates)
  abut emax     prior_encase emax of abutted vessels (TRAIN case grades) -> q5 per vessel (minimum abutment angle)
  outside gland no TRAIN operator: the gland before the lesion is not observable in a real scan -> no limit (dropped)
usage: python -m fieldca.calib.lesion_targets OUT.json"""
import json, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np

from fieldca import site as _site

Q21 = np.linspace(0, 100, 21)
O99 = 2.326                 # ndtr(2.326) = 0.99: depth at which the TRAIN edge has reached 99 % of the contrast
MIN_CORE_VOX, MIN_N = 20, 10
PANC = (17, 18, 19, 20)
EXTENT_CAP_MM = 76.0


def q(x):
    x = [float(v) for v in x if v is not None and np.isfinite(v)]
    return dict(n=len(x), quantiles=[float(v) for v in np.percentile(x, Q21)] if len(x) >= 5 else None,
                median=float(np.median(x)) if x else None)


def core_depth(psf_train_path):
    s = json.loads(Path(psf_train_path).read_text())['summary']['tumour|pancreas']
    return dict(sigma=s['sigma_median'], x0=s['x0_median'], n_fits=s['n'], depth_mm=-s['x0_median'] + O99 * s['sigma_median'])


def measure_case(item):
    """item = (case, ct, label, [comp, ...], D) -> {comp: measurements}."""
    import nibabel as nib
    from scipy import ndimage as ndi
    from fieldca.place import grow as G
    case, ctp, lbp, comps, D = item
    try:
        li = nib.load(lbp); lab = np.asarray(li.dataobj).astype(np.int16); sp = tuple(float(s) for s in li.header.get_zooms()[:3])
        ct = np.asarray(nib.load(ctp).dataobj).astype(np.float32)
        cc, _ = ndi.label(lab == 28, np.ones((3, 3, 3)))
        out = {}
        for comp in comps:
            t = cc == comp
            if not t.any():
                out[comp] = dict(error='empty component'); continue
            zz = np.argwhere(t); mm = np.ceil(12 / np.asarray(sp)).astype(int)
            lo = np.maximum(zz.min(0) - mm, 0); hi = np.minimum(zz.max(0) + 1 + mm, t.shape)
            sl = tuple(slice(a, b) for a, b in zip(lo, hi))
            M, C, L = t[sl], ct[sl], lab[sl]
            din = ndi.distance_transform_edt(M, sampling=sp); dout = ndi.distance_transform_edt(~M, sampling=sp)
            core = M & (din >= D)
            ring = (~M) & (dout > 2) & (dout <= 6) & np.isin(L, PANC) & (C > -50) & (C < 250)
            if ring.sum() < 50: ring = (~M) & (dout > 2) & (dout <= 6) & (C > -20) & (C < 250) & (L != 28)
            r = dict(n_vox=int(M.sum()), ml=float(M.sum() * np.prod(sp) / 1000), n_core=int(core.sum()),
                     core_HU=float(np.median(C[core])) if core.sum() >= MIN_CORE_VOX else None,
                     ring_HU=float(np.median(C[ring])) if ring.any() else None,
                     fat_frac=float((C[M] < -20).mean()),
                     extent_mm=float(((zz.max(0) - zz.min(0) + 1) * np.asarray(sp)).max()),
                     ring_median=G.ring_median(C, L, M, sp),
                     sphericity=G.shape_stats(M, sp)['sphericity'] if M.sum() >= 8 else None)
            r['delta_intr'] = (r['ring_HU'] - r['core_HU']) if (r['core_HU'] is not None and r['ring_HU'] is not None) else None
            out[comp] = r
        return case, out
    except Exception as e:
        return case, dict(error=repr(e))


def aggregate(rows, D, prior_raw):
    from fieldca.calib.attenuation import CLASSES, PHASES, SIZE_BINS
    from fieldca.calib.geometry_targets import VN
    res = dict(core_depth=D, rule=dict(o99=O99, min_core_vox=MIN_CORE_VOX, min_n=MIN_N), intrinsic={}, image_by_size={},
               accept={})
    ok = [r for r in rows if r.get('m') and 'error' not in r['m']]
    qual = [r for r in ok if r['m']['core_HU'] is not None]
    res['n_lesions'], res['n_measured'], res['n_qualifying'] = len(rows), len(ok), len(qual)
    res['qualifying_ml'] = q([r['m']['ml'] for r in qual])
    for c in CLASSES:
        res['intrinsic'][c], res['image_by_size'][c] = {}, {}
        for ph in PHASES:
            Q = [r for r in qual if r['cls'] == c and r['phase'] == ph]
            n_cell = sum(1 for r in ok if r['cls'] == c and r['phase'] == ph)
            res['intrinsic'][c][ph] = dict(n_qualifying=len(Q), n_cell=n_cell, usable=len(Q) >= MIN_N,
                                           delta_intr=q([r['m']['delta_intr'] for r in Q]), core_HU=q([r['m']['core_HU'] for r in Q]),
                                           ring_HU=q([r['m']['ring_HU'] for r in Q]), ml=q([r['m']['ml'] for r in Q]))
            res['image_by_size'][c][ph] = {}
            for b, lo, hi in SIZE_BINS:
                B = [r for r in rows if r['cls'] == c and r['phase'] == ph and lo <= r['ml'] < hi]
                res['image_by_size'][c][ph][b] = dict(n=len(B), usable=len(B) >= MIN_N, delta=q([r.get('delta') for r in B]),
                                                      HU_med=q([r.get('HU_med') for r in B]), frac_lt20=q([r.get('frac_lt20') for r in B]))
    A = res['accept']
    graded = [r for r in ok if r.get('grade') in ('none', 'abut', 'encase') and r['cls'] in CLASSES]
    A['fat_frac_q95'] = {g: dict(q95=_p([r['m']['fat_frac'] for r in graded if r['grade'] == g], 95),
                                 n=sum(1 for r in graded if r['grade'] == g)) for g in ('none', 'abut', 'encase')}
    A['sphericity_q5'] = {}
    for c in CLASSES:
        A['sphericity_q5'][c] = {}
        for g in ('none', 'abut', 'encase'):
            x = [r['m']['sphericity'] for r in graded if r['cls'] == c and r['grade'] == g]
            xg = [r['m']['sphericity'] for r in graded if r['grade'] == g]
            src = 'class x grade' if len([v for v in x if v is not None]) >= MIN_N else 'grade, all classes (class x grade n < %d)' % MIN_N
            A['sphericity_q5'][c][g] = dict(q5=_p(x if src == 'class x grade' else xg, 5), n_cell=len(x), n_used=len(x if src == 'class x grade' else xg), source=src)
    A['ring_median_q5'] = {ph: dict(q5=_p([r['m']['ring_median'] for r in ok if r['phase'] == ph], 5),
                                    n=sum(1 for r in ok if r['phase'] == ph and r['m']['ring_median'] is not None)) for ph in PHASES}
    cells = sorted({r.get('cell') for r in ok if r.get('cell')})
    A['extent_over_cap'] = {cl: dict(n=sum(1 for r in ok if r.get('cell') == cl),
                                     share_over_76mm=float(np.mean([r['m']['extent_mm'] > EXTENT_CAP_MM for r in ok if r.get('cell') == cl])))
                            for cl in cells}
    emax = {vn: [] for vn in VN}
    for cid, r in prior_raw.items():
        if r.get('status') != 'OK': continue
        for vn in VN:
            e = r['v'].get(vn, {}).get('emax')
            if e and 0 < e <= 180: emax[vn].append(float(e))
    A['abut_emax_q5'] = {vn: dict(q5=_p(v, 5), n=len(v)) for vn, v in emax.items()}
    A['outside_gland'] = 'no TRAIN operator (the gland before the lesion is not observable in a real scan): limit dropped'
    return res


def _p(x, p):
    x = [float(v) for v in x if v is not None and np.isfinite(v)]
    return float(np.percentile(x, p)) if len(x) >= MIN_N else None


def main(out, nproc=16):
    from fieldca.calib.attenuation import train_rows
    T = train_rows()
    rows = [r for r in T['rows'] if r['phase'] in ('Non-contrast', 'Arterial', 'Venous')]
    D = core_depth(_site.inp('psf_train'))
    MAN = {r['case_id']: r for r in json.loads(_site.inp('panvasc_manifest').read_text())['real_train']}
    by_case = {}
    for r in rows:
        if r['case'] in MAN: by_case.setdefault(r['case'], []).append(r['comp'])
    items = [(c, MAN[c]['ct'], MAN[c]['label'], comps, D['depth_mm']) for c, comps in sorted(by_case.items())]
    with Pool(nproc) as p:
        meas = dict(p.map(measure_case, items, chunksize=1))
    slim = []
    for r in rows:
        m = meas.get(r['case'], {})
        m = m.get(r['comp']) if isinstance(m, dict) and 'error' not in m else (m if isinstance(m, dict) else None)
        slim.append(dict(case=r['case'], comp=r['comp'], cls=r['cls'], phase=r['phase'], grade=r['grade'], cell=r['cell'],
                         ml=r['ml'], delta=r.get('delta'), HU_med=r.get('HU_med'), frac_lt20=r.get('frac_lt20'), m=m))
    res = aggregate(slim, D, json.loads(_site.inp('prior_raw').read_text()))
    res['lesions'] = slim
    Path(out).write_text(json.dumps(res, indent=1, default=float))
    print(report(res))
    return res


def report(res):
    D = res['core_depth']
    L = ['LESION TARGETS: lesions %d, measured %d, qualifying %d (>= %d voxels deeper than %.2f mm = -x0 %.2f + 2.326 x sigma %.2f, '
         'TRAIN edge fit n=%d); qualifying ml q5/q50 %s' % (res['n_lesions'], res['n_measured'], res['n_qualifying'], MIN_CORE_VOX,
                                                         D['depth_mm'], D['x0'], D['sigma'], D['n_fits'],
                                                         [round(res['qualifying_ml']['quantiles'][i], 2) for i in (1, 10)] if res['qualifying_ml']['quantiles'] else None)]
    for c, d in res['intrinsic'].items():
        for ph, v in d.items():
            dq, cq = v['delta_intr']['quantiles'], v['core_HU']['quantiles']
            L.append('  intrinsic %-5s %-12s qual %3d / %3d  delta_intr q5/50/95 %s  core_HU q5/50/95 %s' % (
                c, ph, v['n_qualifying'], v['n_cell'], [round(dq[i], 1) for i in (1, 10, 19)] if dq else None,
                [round(cq[i], 1) for i in (1, 10, 19)] if cq else None))
    A = res['accept']
    L.append('  fat_frac q95 per grade %s' % {g: (None if v['q95'] is None else round(v['q95'], 3), v['n']) for g, v in A['fat_frac_q95'].items()})
    for c, d in A['sphericity_q5'].items():
        L.append('  sphericity q5 %-5s %s' % (c, {g: (None if v['q5'] is None else round(v['q5'], 3), v['n_used'], v['source'][:5]) for g, v in d.items()}))
    L.append('  ring_median q5 per phase %s' % {k: (None if v['q5'] is None else round(v['q5'], 1), v['n']) for k, v in A['ring_median_q5'].items()})
    L.append('  extent > 76 mm share per cell %s' % {k: (round(v['share_over_76mm'], 3), v['n']) for k, v in A['extent_over_cap'].items()})
    L.append('  abut emax q5 per vessel %s' % {k: (None if v['q5'] is None else round(v['q5'], 1), v['n']) for k, v in A['abut_emax_q5'].items()})
    return '\n'.join(L)


if __name__ == '__main__':
    main(sys.argv[1])
