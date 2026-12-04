"""P7 (stage C, 2026-12-04): upstream main-duct dilatation behind a lesion that obstructs the duct. Biological prior: a
tumour that contacts or crosses the main pancreatic duct obstructs it and the duct dilates upstream (tail-ward); no gland
atrophy (TRAIN shows none). Calibration: PanTS TRAIN only, fieldca.calib.support_train (SUPPORT_TRAIN2.json):
  eligibility  class x phase cell with >= 10 duct-contact TRAIN lesions (not report-only); otherwise nothing is done
  mechanism    only a lesion whose 26-shell contains host duct (label 21) can obstruct; non-contact lesions never dilate
  draw         obstruction with probability P(dilated | contact) of the cell; then ONE TRAIN donor (a dilated contact lesion of
               the same cell, uniform) gives the upstream calibre (duct_up_mm), the dilated-segment length and the lumen HU
               jointly (donor without a lumen HU: the cell's median lumen HU)
  geometry     path = host duct voxels outside the lesion, in the 26-connected duct components that touch the lesion,
               tail-ward of the lesion (head 19 -> tail 20 centroid axis, as iso_signs) within the drawn length; no
               bridging of gaps in the duct label (a component not touching the lesion is not dilated; logged)
               lumen = voxels within calibre / 2 of the path and inside the same upstream slab, inside the gland (17-21), outside the lesion, keeping >= 1
               voxel of gland between the lumen and the gland surface (6-connected erosion), plus the path itself
  label        lumen voxels -> 21 (duct); render: the lumen is set to the drawn HU through the scan's PSF (render_c7)
Returns (lumen bool crop | None, info)."""
import numpy as np

GLAND, DUCT = (17, 18, 19, 20), 21


def obstruct(mask, lab, sp, cls, phase, rng, cal):
    from scipy import ndimage as ndi
    cell = ((cal.get('duct') or {}).get(phase) or {}).get('classes', {}).get(cls)
    if cell is None or cell.get('report_only', True):
        return None, dict(applied=False, reason='no TRAIN cell or report-only (%s|%s)' % (cls, phase))
    duct = (lab == DUCT) & ~mask
    shell = ndi.binary_dilation(mask, np.ones((3, 3, 3), bool)) & ~mask
    if not (shell & duct).any():
        return None, dict(applied=False, reason='no duct contact')
    p = float(cell['p_dil_contact']['value']); u = float(rng.uniform())
    if u >= p:
        return None, dict(applied=False, reason='obstruction not drawn', p=p, u=u)
    head, tail = lab == 19, lab == 20
    if head.sum() < 20 or tail.sum() < 20:
        return None, dict(applied=False, reason='no head / tail axis', p=p, u=u)
    sp_ = np.asarray(sp)
    ax = np.argwhere(tail).mean(0) * sp_ - np.argwhere(head).mean(0) * sp_; ax = ax / max(np.linalg.norm(ax), 1e-6)
    donors = [l for l in cal['lesions'] if l.get('cls') == cls and l.get('phase') == phase and l.get('duct_contact')
              and l.get('dilated') and (l.get('seg_len_mm') or 0) > 0]
    if not donors:
        return None, dict(applied=False, reason='no TRAIN donor', p=p, u=u)
    dn = donors[int(rng.integers(len(donors)))]
    hus = [l['lumen_HU'] for l in donors if l.get('lumen_HU') is not None]
    hu = dn.get('lumen_HU') if dn.get('lumen_HU') is not None else (float(np.median(hus)) if hus else None)
    if hu is None:
        return None, dict(applied=False, reason='no TRAIN lumen HU', p=p, u=u)
    cal_mm, length = float(dn['duct_up_mm']), float(dn['seg_len_mm'])
    g = np.ogrid[tuple(slice(0, k) for k in lab.shape)]
    Pall = sum(gi * (s_ * a_) for gi, s_, a_ in zip(g, sp_, ax)).astype(np.float32)
    t_hi = float(Pall[mask].max())
    cc, n = ndi.label(duct, np.ones((3, 3, 3)))
    touch = np.unique(cc[shell & duct]); touch = touch[touch > 0]
    up = (Pall > t_hi) & (Pall <= t_hi + length)
    path = np.isin(cc, touch) & up
    other = duct & up & ~np.isin(cc, touch)
    if not path.any():
        return None, dict(applied=False, reason='no connected upstream duct', p=p, u=u, donor=dn.get('case'))
    gl = np.isin(lab, GLAND + (DUCT,))
    rim = ndi.binary_erosion(gl | mask, ndi.generate_binary_structure(3, 1))
    lumen = (ndi.distance_transform_edt(~path, sampling=sp) <= cal_mm / 2.0) & gl & rim & ~mask & up   # segment bounded to the drawn length
    lumen |= path
    ach = float(2 * ndi.distance_transform_edt(lumen, sampling=sp).max())
    return lumen, dict(applied=True, p=p, u=u, donor=dict(case=dn.get('case'), duct_up_mm=cal_mm, seg_len_mm=length, lumen_HU=dn.get('lumen_HU')),
                       lumen_HU=float(hu), calibre_drawn_mm=cal_mm, calibre_achieved_mm=ach, length_mm=length,
                       path_vox=int(path.sum()), lumen_vox=int(lumen.sum()), new_from_gland_vox=int((lumen & np.isin(lab, GLAND)).sum()),
                       upstream_duct_not_connected_vox=int(other.sum()))
