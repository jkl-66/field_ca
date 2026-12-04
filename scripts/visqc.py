"""Visual QC panels of generated cases (read-only), ported from the lead's independent check (2026-12-04) with site-relative inputs.

Per case, one PNG (rows: axial slice of max lesion area, coronal through the lesion centroid, matched REAL TRAIN lesion):
  host original | synthetic W400/L40 | synthetic + label contour (lesion red) | synthetic narrow W150 / L = ring | synthetic - host
  matched REAL TRAIN lesion: same class x phase, same contact grade if any, nearest volume (log ml); W400 and narrow window.
Numbers per case (VISQC.json): lesion HU median, 1-voxel outside ring HU median, host HU in the lesion voxels, mean |syn - host|
inside / 1-4 voxels outside, max |syn - host| beyond 4 voxels, plus the follow-up checks: lesion and gland FOV margin (z),
3D / per-slice holes of the lesion label by host label (21 = duct), and the matched real lesion's HU and ring.
Optional --compare RUN_B: a second staging run rendered on the SAME masks (A/B), drawn as an extra row (same slice).
usage: python scripts/visqc.py RUN_DIR OUT_DIR [--compare RUN_B]"""
import json, sys
from pathlib import Path
import numpy as np
import nibabel as nib
from scipy import ndimage as ndi
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fieldca import site as _site            # noqa: E402

TUM = 28


def load(p):
    im = nib.as_closest_canonical(nib.load(str(p)))
    return np.asarray(im.dataobj), im.header.get_zooms()[:3]


def panel(ax, img, lab, win, title, contour=True):
    lo, hi = win[1] - win[0] / 2, win[1] + win[0] / 2
    ax.imshow(np.rot90(img), cmap='gray', vmin=lo, vmax=hi, interpolation='nearest')
    if contour and lab is not None and (lab == TUM).any():
        ax.contour(np.rot90((lab == TUM).astype(float)), [0.5], colors='r', linewidths=0.7)
    ax.set_title(title, fontsize=7); ax.axis('off')


def crop_box(m, pad):
    idx = np.argwhere(m)
    return np.maximum(idx.min(0) - pad, 0), idx.max(0) + pad + 1


def checks(lab, sp):
    """FOV margin (canonical RAS: axis 2 = z) and holes of the lesion label by host label."""
    t = lab == TUM; g = np.isin(lab, (17, 18, 19, 20, 21, 28)); n = lab.shape[2]
    tz = np.where(t.any((0, 1)))[0]; pz = np.where(g.any((0, 1)))[0]
    holes = ndi.binary_fill_holes(t) & ~t
    h3 = {int(k): int(v) for k, v in zip(*np.unique(lab[holes], return_counts=True))} if holes.any() else {}
    h2 = {}
    for z in tz:
        s = t[:, :, z]; hh = ndi.binary_fill_holes(s) & ~s
        for k, v in zip(*np.unique(lab[:, :, z][hh], return_counts=True)):
            h2[int(k)] = h2.get(int(k), 0) + int(v)
    return dict(nz=int(n), z_mm=float(sp[2]), tum_z=[int(tz.min()), int(tz.max())],
                tum_margin_z_mm=float(min(tz.min(), n - 1 - tz.max()) * sp[2]),
                panc_touches_z_face=bool(len(pz) and (pz.min() == 0 or pz.max() == n - 1)), holes3d=h3, holes2d_by_label=h2)


def real_match(LT, REAL, cls, ph, grade, ml):
    cand = [l for l in LT if l['cls'] == cls and l['phase'] == ph and l['case'] in REAL]
    g = [l for l in cand if l.get('grade') == grade]
    cand = g or cand
    return min(cand, key=lambda l: abs(np.log(max(l['ml'], 1e-3) / max(ml, 1e-3)))) if cand else None


def case_fig(cdir, out, LT, REAL, cmp_dir=None):
    meta = json.loads((cdir / 'meta_v2.json').read_text())
    if not (cdir / 'ct_v2.nii.gz').exists():
        return None
    syn, sp = load(cdir / 'ct_v2.nii.gz'); lab, _ = load(cdir / 'label_v2.nii.gz')
    host, _ = load(meta['host_ct'])
    syn = syn.astype(np.float32); host = host.astype(np.float32)
    m = lab == TUM
    if not m.any():
        return None
    slot = meta['slot']; cls = slot['att_class']; ph = slot['phase']
    grade = 'none' if slot['kind'] == 'small' else slot.get('depth')
    lo, hi = crop_box(m, int(round(25 / sp[0])))
    z = int(m.sum((0, 1)).argmax()); cy = int(np.argwhere(m).mean(0)[1])
    ring = ndi.binary_dilation(m) & ~m
    ring_HU = float(np.median(syn[ring]))
    diff = syn - host
    out2 = ndi.binary_dilation(m, iterations=4) & ~ndi.binary_dilation(m)
    nums = dict(case=cdir.name, cat=slot['cat'], cls=cls, phase=ph, ml=round(float(m.sum() * np.prod(sp) / 1000), 2),
                tum_HU=float(np.median(syn[m])), host_HU_same=float(np.median(host[m])), ring_HU=ring_HU,
                absdiff_out_1to4vox=float(np.mean(np.abs(diff[out2]))), absdiff_in=float(np.mean(np.abs(diff[m]))),
                max_absdiff_beyond4=float(np.abs(diff[~ndi.binary_dilation(m, iterations=4)]).max()))
    nums.update(checks(lab, sp))
    B = None
    if cmp_dir is not None and (cmp_dir / cdir.name / 'ct_v2.nii.gz').exists():
        B, _ = load(cmp_dir / cdir.name / 'ct_v2.nii.gz'); B = B.astype(np.float32)
        nums['B_tum_HU'] = float(np.median(B[m])); nums['B_ring_HU'] = float(np.median(B[ring]))
    sl = lambda a: a[lo[0]:hi[0], lo[1]:hi[1], z]
    slc = lambda a: a[lo[0]:hi[0], cy, :]
    nw = (150, ring_HU)
    nrow = 4 if B is not None else 3
    fig, axs = plt.subplots(nrow, 5, figsize=(15, 3 * nrow))
    for r, (f, tag) in enumerate([(sl, 'axial z=%d' % z), (slc, 'coronal')]):
        panel(axs[r, 0], f(host), None, (400, 40), 'host original ' + tag, False)
        panel(axs[r, 1], f(syn), None, (400, 40), 'synthetic W400', False)
        panel(axs[r, 2], f(syn), f(lab), (400, 40), 'synthetic + label', True)
        panel(axs[r, 3], f(syn), f(lab), nw, 'synthetic narrow W150 L%d' % ring_HU, True)
        d = f(diff); v = max(30, np.percentile(np.abs(d), 99.5))
        axs[r, 4].imshow(np.rot90(d), cmap='bwr', vmin=-v, vmax=v)
        axs[r, 4].contour(np.rot90((f(lab) == TUM).astype(float)), [0.5], colors='k', linewidths=0.5)
        axs[r, 4].set_title('syn - host (+-%d HU)' % v, fontsize=7); axs[r, 4].axis('off')
    rr = 2
    if B is not None:
        panel(axs[2, 0], sl(B), None, (400, 40), 'B (%s) W400' % cmp_dir.parent.name, False)
        panel(axs[2, 1], sl(B), sl(lab), (400, 40), 'B + label', True)
        panel(axs[2, 2], sl(B), sl(lab), nw, 'B narrow W150 L%d' % ring_HU, True)
        panel(axs[2, 3], sl(syn), sl(lab), nw, 'A narrow (same window)', True)
        db = sl(B - host); v = max(30, np.percentile(np.abs(db), 99.5))
        axs[2, 4].imshow(np.rot90(db), cmap='bwr', vmin=-v, vmax=v); axs[2, 4].set_title('B - host', fontsize=7); axs[2, 4].axis('off')
        rr = 3
    best = real_match(LT, REAL, cls, ph, grade, nums['ml'])
    if best:
        rc, rl = REAL[best['case']]
        rimg, rsp = load(rc); rlab, _ = load(rl)
        cc, n = ndi.label(rlab == TUM, np.ones((3, 3, 3)))
        comp = cc == best['comp'] if n >= best['comp'] else rlab == TUM
        rz = int(comp.sum((0, 1)).argmax()); rlo, rhi = crop_box(comp, int(round(25 / rsp[0])))
        rring = float(np.median(rimg[ndi.binary_dilation(comp) & ~comp]))
        f2 = lambda a: a[rlo[0]:rhi[0], rlo[1]:rhi[1], rz]
        panel(axs[rr, 0], f2(rimg), None, (400, 40), 'REAL %s %s %s %.2fml' % (best['case'], best['cls'], best.get('grade'), best['ml']), False)
        panel(axs[rr, 1], f2(rimg), f2(rlab), (400, 40), 'REAL + label', True)
        panel(axs[rr, 2], f2(rimg), f2(rlab), (150, rring), 'REAL narrow L%d' % rring, True)
        nums.update(real_match=best['case'], real_comp=best['comp'], real_ml=best['ml'], real_tum_HU=float(np.median(rimg[comp])),
                    real_ring_HU=rring)
    for a in axs[rr, 3:]:
        a.axis('off')
    axs[rr, 3].text(0, 0.5, '\n'.join('%s: %s' % (k, (round(v, 1) if isinstance(v, float) else v)) for k, v in nums.items()
                                     if k not in ('holes2d_by_label',)), fontsize=6, va='center')
    fig.suptitle('%s  %s  %s  %s' % (cdir.name, slot['cat'], cls, ph), fontsize=9)
    fig.tight_layout(); fig.savefig(out / (cdir.name + '.png'), dpi=110); plt.close(fig)
    return nums


def main(run, out, cmp_run=None):
    run, out = Path(run), Path(out); out.mkdir(parents=True, exist_ok=True)
    LT = json.loads(_site.inp('lesion_targets').read_text())['lesions']
    REAL = {r['case_id']: (r['ct'], r['label']) for r in json.loads(_site.inp('panvasc_manifest').read_text())['real_train']}
    res = []
    for c in sorted((run / 'cases').iterdir()):
        try:
            r = case_fig(c, out, LT, REAL, Path(cmp_run) / 'cases' if cmp_run else None)
            if r:
                res.append(r); print(json.dumps(r))
        except Exception as e:
            print('ERR', c.name, repr(e))
    (out / 'VISQC.json').write_text(json.dumps(res, indent=1))
    return res


if __name__ == '__main__':
    a = sys.argv[1:]
    cmp_run = a[a.index('--compare') + 1] if '--compare' in a else None
    main(a[0], a[1], cmp_run)
