"""Boundary roughness of a lesion label (QC operator, measurement only; lead request 2026-12-03 after visual QC: synthetic
outlines look serrated, real TRAIN iso outlines smoother).

Operator (in-plane, per axial slice, on the label's z-interior slices: the first and last slice are end caps whose shape is
set by the slice spacing, not the outline). Structuring element: in-plane 3 x 3 square, i.e. radius 1 voxel (0.6-1.0 mm in-plane);
a 4-neighbour cross was not used because its closing does not fill a 1-voxel notch in a straight edge.
  B          boundary voxels: label voxels with an in-plane 4-neighbour outside
  prot       label voxels removed by the in-plane opening (protrusions <= 2 voxels wide)
  notch      non-label voxels added by the in-plane closing (notches / inlets <= 2 voxels wide)
  rough_open   |prot| / |B|                    (fraction of boundary voxels removed by a 1-voxel opening; lead option 2)
  rough_oc     (|prot| + |notch|) / |B|        (open + close)
  defects_cm2  number of 8-connected 2D components of prot and of notch per cm^2 of in-plane boundary surface
               (|B| x in-plane spacing x slice spacing; lead option 3)
All three are ratios to the boundary, so they do not grow with lesion size; they are in voxel units in-plane (the TRAIN
in-plane spacing range is narrow) and say nothing about the through-plane outline (stated).
TRAIN reference: every lesion of LESION_TARGETS with ml >= 0.5 (all classes, 26-connected components as lesion_calib),
per class x size bin (attenuation.size_bin; bin when n >= 10, else class over all sizes) q5 / q25 / q50 / q75 / q95 and a
bootstrap CI of the median. Synthetic: the largest component of label_v2 of each case of the given runs, with PIT against its
cell, plus an attribution of prot / notch voxels: host label under them, HARD_HU (> 300 HU) voxels, voxels absorbed by the
no-holes relabel (absorbed.npz) and vessel-edit voxels (narrowed.npz), and the biggest 2-voxel-opening protrusion.
usage: python -m fieldca.calib.roughness train OUT.json [NPROC]
       python -m fieldca.calib.roughness syn TRAIN.json OUT.json RUN [RUN ...]"""
import json, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np

from fieldca import site as _site

TUM, MIN_ML, HARD_HU = 28, 0.5, 300.0
S26 = np.ones((3, 3, 3), bool)
K4 = np.zeros((3, 3, 1), bool); K4[1, :, 0] = K4[:, 1, 0] = True
Q9 = np.ones((3, 3, 1), bool)                                   # in-plane 3 x 3 square (radius 1 voxel)
K8 = np.zeros((3, 3, 3), bool); K8[:, :, 1] = True          # 8-connected within a slice (ndi.label needs 3x3x3)
KEYS = ('rough_open', 'rough_oc', 'defects_cm2')


def _crop(m, pad=4):
    idx = np.argwhere(m); lo = np.maximum(idx.min(0) - pad, 0); hi = np.minimum(idx.max(0) + pad + 1, m.shape)
    return tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))


def parts(M):
    """prot, notch, boundary and the z-interior slice mask on a crop (padded so that closing never touches the border)."""
    from scipy import ndimage as ndi
    Mp = np.pad(M, ((3, 3), (3, 3), (0, 0)))
    zs = np.flatnonzero(Mp.any((0, 1)))
    zi = np.zeros(Mp.shape, bool)
    if len(zs) >= 3: zi[:, :, zs[1]:zs[-1]] = True
    O = ndi.binary_opening(Mp, Q9); C = ndi.binary_closing(Mp, Q9)
    B = Mp & ~ndi.binary_erosion(Mp, K4)
    un = lambda a: a[3:-3, 3:-3, :]
    return un(Mp & ~O & zi), un(C & ~Mp & zi), un(B & zi), un(zi)


def rough(M, sp):
    from scipy import ndimage as ndi
    prot, notch, B, zi = parts(M)
    nb = int(B.sum())
    if nb < 30: return dict(n_boundary=nb, status='too_small')
    ncomp = lambda a: int(ndi.label(a, K8)[1])
    area_cm2 = nb * float(np.sqrt(sp[0] * sp[1])) * sp[2] / 100.0
    return dict(n_boundary=nb, n_prot=int(prot.sum()), n_notch=int(notch.sum()), rough_open=prot.sum() / nb,
                rough_oc=(prot.sum() + notch.sum()) / nb, defects_cm2=(ncomp(prot) + ncomp(notch)) / area_cm2,
                n_slices_used=int(zi.any((0, 1)).sum()), status='ok')


def _one_train(item):
    from scipy import ndimage as ndi
    from fieldca.calib import lesion_signs as LS
    cid, ctp, lbp, rows = item
    try:
        _, lab, sp = LS.load(ctp, lbp)
        cc, n = ndi.label(lab == TUM, S26)
        out = []
        for l in rows:
            if l['comp'] > n: out.append(dict(l, err='comp > n')); continue
            m = cc == l['comp']; sl = _crop(m)
            out.append(dict(l, **rough(m[sl], sp)))
        return out
    except Exception as e:
        return [dict(l, err=repr(e)) for l in rows]


def boot_med(x, n=2000, seed=0):
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], float)
    if len(x) < 5: return dict(n=int(len(x)), median=None, ci95=None)
    b = np.median(np.random.default_rng(seed).choice(x, (n, len(x))), 1)
    return dict(n=int(len(x)), median=float(np.median(x)), ci95=[float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))])


def train(out, nproc=16):
    from fieldca.calib.attenuation import size_bin
    LT = json.loads(_site.inp('lesion_targets').read_text())['lesions']
    REAL = {r['case_id']: (r['ct'], r['label']) for r in json.loads(_site.inp('panvasc_manifest').read_text())['real_train']}
    by = {}
    for l in LT:
        if l['ml'] >= MIN_ML and l['case'] in REAL:
            by.setdefault(l['case'], []).append(dict(case=l['case'], comp=l['comp'], cls=l['cls'], phase=l['phase'], ml=l['ml'],
                                                     size=size_bin(l['ml'])))
    with Pool(nproc) as p:
        R = [r for rows in p.map(_one_train, [(c, *REAL[c], rows) for c, rows in sorted(by.items())], chunksize=1) for r in rows]
    ok = [r for r in R if r.get('status') == 'ok']
    cells = {}
    for cls in sorted({r['cls'] for r in ok}) + ['all']:
        for sb in ('small', 'large', 'all'):
            g = [r for r in ok if (cls == 'all' or r['cls'] == cls) and (sb == 'all' or r['size'] == sb)]
            if len(g) < 5: continue
            cells['%s|%s' % (cls, sb)] = dict(n=len(g), **{k: dict(median=boot_med([r[k] for r in g]),
                                                                    q5_q25_q50_q75_q95=[float(x) for x in np.percentile([r[k] for r in g], [5, 25, 50, 75, 95])])
                                                         for k in KEYS})
    res = dict(n_lesions=len(R), n_ok=len(ok), n_err=sum('err' in r for r in R), cells=cells, rows=R, operator=__doc__.split('TRAIN reference')[0])
    Path(out).write_text(json.dumps(res, indent=1, default=float))
    L = ['ROUGHNESS TRAIN (ml >= 0.5): %d lesions, ok %d, err %d. median [95%% CI] | q5 / q50 / q95' % (len(R), len(ok), res['n_err'])]
    for c, d in cells.items():
        L.append('%-16s n %4d ' % (c, d['n']) + ' | '.join('%s %.3f [%.3f, %.3f] (%.3f / %.3f / %.3f)' % (
            k, d[k]['median']['median'], *d[k]['median']['ci95'], d[k]['q5_q25_q50_q75_q95'][0], d[k]['q5_q25_q50_q75_q95'][2],
            d[k]['q5_q25_q50_q75_q95'][4]) for k in KEYS))
    print('\n'.join(L)); Path(out).with_suffix('.txt').write_text('\n'.join(L))


def _cell(T, cls, ml):
    from fieldca.calib.attenuation import size_bin
    sb = size_bin(ml)
    k = '%s|%s' % (cls, sb)
    if k in T['cells'] and T['cells'][k]['n'] >= 10: return k
    return '%s|all' % cls if '%s|all' % cls in T['cells'] else 'all|all'


def _syn_one(item):
    from scipy import ndimage as ndi
    import nibabel as nib
    d, T = item
    d = Path(d)
    try:
        meta = json.loads((d / 'meta_v2.json').read_text()); s = meta['slot']
        li = nib.load(str(d / 'label_v2.nii.gz')); lab = np.asarray(li.dataobj).astype(np.int16)
        sp = tuple(float(x) for x in li.header.get_zooms()[:3])
        cc, n = ndi.label(lab == TUM, S26)
        m = cc == int(np.argmax(np.bincount(cc.ravel())[1:]) + 1)
        ml = float(m.sum() * np.prod(sp) / 1000)
        sl = _crop(m)
        r = dict(run=d.parent.parent.name, case=d.name, cls=s['att_class'], phase=s['phase'], ml=ml, n_components=int(n), **rough(m[sl], sp))
        if r.get('status') != 'ok': return r
        key = _cell(T, s['att_class'], ml); r['train_cell'] = key
        ref = [x for x in T['rows'] if x.get('status') == 'ok' and (key.startswith('all|') or x['cls'] == s['att_class'])
               and (key.endswith('|all') or x['size'] == key.split('|')[1])]
        for k in KEYS:
            v = np.asarray([x[k] for x in ref]); r['pit_' + k] = float(np.mean(v < r[k]))
            q = T['cells'][key][k]['q5_q25_q50_q75_q95']; r['outside_q5_q95_' + k] = bool(r[k] < q[0] or r[k] > q[4])
        r['below_train_0p5ml'] = ml < MIN_ML
        # attribution of prot / notch voxels
        hl = np.asarray(nib.load(str(meta['host_label'])).dataobj).astype(np.int16)[sl]
        hc = np.asarray(nib.load(str(meta['host_ct'])).dataobj).astype(np.float32)[sl]
        M = m[sl]; prot, notch, B, zi = parts(M)
        def loadidx(f):
            a = np.zeros(lab.shape, bool)
            if (d / f).exists(): a.flat[np.load(d / f)['idx']] = True
            return a[sl]
        ab, nar = loadidx('absorbed.npz'), loadidx('narrowed.npz')
        cnt = lambda a: {int(k): int(v) for k, v in zip(*np.unique(a, return_counts=True))}
        r['prot_host_labels'] = cnt(hl[prot]); r['notch_host_labels'] = cnt(hl[notch])
        r['prot_absorbed'] = int((prot & ab).sum()); r['prot_narrowed'] = int((prot & nar).sum())
        r['notch_hard_hu'] = int((notch & (hc > HARD_HU)).sum())
        r['notch_protected_vessel'] = int((notch & np.isin(hl, (3, 5, 22, 26, 27))).sum())
        # biggest protrusion removed by a 2-voxel in-plane opening (disk radius 2)
        D2 = np.zeros((5, 5, 1), bool); yy, xx = np.ogrid[-2:3, -2:3]; D2[:, :, 0] = yy ** 2 + xx ** 2 <= 4
        Mp = np.pad(M, ((3, 3), (3, 3), (0, 0)))
        P2 = (Mp & ~ndi.binary_opening(Mp, D2))[3:-3, 3:-3, :] & zi
        c2, n2 = ndi.label(P2, S26)
        if n2:
            big = int(np.argmax(np.bincount(c2.ravel())[1:]) + 1); pb = c2 == big
            r['largest_protrusion_r2'] = dict(vox=int(pb.sum()), ml=float(pb.sum() * np.prod(sp) / 1000), host_labels=cnt(hl[pb]),
                                              absorbed=int((pb & ab).sum()), narrowed=int((pb & nar).sum()),
                                              ct_median=float(np.median(hc[pb])),
                                              z_slices=sorted(int(z) + sl[2].start for z in np.unique(np.argwhere(pb)[:, 2])))
        return r
    except Exception as e:
        return dict(run=d.parent.parent.name, case=d.name, err=repr(e))


def syn(train_json, out, *runs):
    T = json.loads(Path(train_json).read_text())
    ds = [d for r in runs for d in sorted((Path(r) / 'cases').glob('S*')) if (d / 'label_v2.nii.gz').exists() and (d / 'meta_v2.json').exists()]
    with Pool(min(8, max(len(ds), 1))) as p:
        rows = p.map(_syn_one, [(d, T) for d in ds], chunksize=1)
    Path(out).write_text(json.dumps(dict(rows=rows), indent=1, default=float))
    for r in rows:
        if 'err' in r or r.get('status') != 'ok': print(r.get('run'), r.get('case'), r.get('err') or r.get('status')); continue
        print('%-22s %-21s %-5s %5.2f ml cc %d %-12s ' % (r['run'][:22], r['case'][:21], r['cls'], r['ml'], r['n_components'], r['train_cell']) +
              ' '.join('%s %.3f (PIT %.2f%s)' % (k, r[k], r['pit_' + k], ' OUT' if r['outside_q5_q95_' + k] else '') for k in KEYS) +
              ' | prot host %s abs %d nar %d | notch host %s hardHU %d vessel %d | biggest r2 %s' % (
                  r['prot_host_labels'], r['prot_absorbed'], r['prot_narrowed'], r['notch_host_labels'], r['notch_hard_hu'],
                  r['notch_protected_vessel'], json.dumps(r.get('largest_protrusion_r2'))))


if __name__ == '__main__':
    if sys.argv[1] == 'train': train(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 16)
    else: syn(sys.argv[2], sys.argv[3], *sys.argv[4:])
