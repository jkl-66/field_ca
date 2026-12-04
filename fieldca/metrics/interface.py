"""Tumour-vessel interface metrics (interface_viz.py: contact_wall, metrics; verbatim).
band = non-vessel voxels within 5 mm of any GT vessel; tumour Dice/recall/precision inside the band and overall;
cw_recall = share of GT contact-wall voxels (GT vessel voxels 26-adjacent to GT tumour) with predicted tumour within 2 mm;
cw_false = share of predicted contact-wall voxels with no GT tumour within 2 mm.
metrics(labs, sp) scores every key of the module-level SRC dict (set SRC = {arm: anything} before calling)."""
import numpy as np
from scipy import ndimage as ndi
from fieldca.metrics import angle_metrics as am

SRC = {}


def contact_wall(lab, v=None):
    t = lab == am.TUMOR
    vs = (lab == v) if v else np.isin(lab, (1, 2, 3))
    return vs & ndi.binary_dilation(t, np.ones((3, 3, 3), bool))


def metrics(labs, sp):
    gt = labs['GT']
    gv = np.isin(gt, (1, 2, 3)); gt_t = gt == am.TUMOR
    band = (ndi.distance_transform_edt(~gv, sampling=sp) <= 5.0) & ~gv
    gcw = contact_wall(gt)
    d_gt_t = ndi.distance_transform_edt(~gt_t, sampling=sp) if gt_t.any() else None
    out = {'gt_tumour_ml': float(gt_t.sum() * np.prod(sp) / 1000), 'gt_band_ml': float((gt_t & band).sum() * np.prod(sp) / 1000),
           'gt_contact_wall_vox': int(gcw.sum())}
    for k in SRC:
        p = labs[k]; pt = p == am.TUMOR
        r = {}
        for nm, m in (('all', np.ones_like(band)), ('band', band)):
            a, b = gt_t & m, pt & m
            inter = (a & b).sum()
            r[nm] = dict(dice=float(2 * inter / max(a.sum() + b.sum(), 1)), recall=float(inter / max(a.sum(), 1)) if a.any() else None,
                         precision=float(inter / max(b.sum(), 1)) if b.any() else None)
        if gcw.any():
            d_p = ndi.distance_transform_edt(~pt, sampling=sp) if pt.any() else np.full(p.shape, 1e9)
            r['cw_recall'] = float((d_p[gcw] <= 2.0).mean())
        pcw = contact_wall(p)
        if pcw.any():
            r['cw_false'] = float((d_gt_t[pcw] > 2.0).mean()) if d_gt_t is not None else 1.0
        r['pred_contact_wall_vox'] = int(pcw.sum())
        out[k] = r
    return out
