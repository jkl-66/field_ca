"""Two label rules added after the visual QC of 2026-12-04 (docs/DESIGN.md 'Visual QC fixes'); shared by grow, QC and the TRAIN
measurement (fieldca.calib.visqc_targets), so all three use one operator.

FOV margin  the lesion bounding box must keep >= max(5 mm, 2 slices) per axis from every volume face. Physical reason: the render
            and its QC read the image outside the label (edge model: o falls to 1 % at x0 + 2.326 sigma = 3.3 mm outside the
            pancreas-side label surface; extent QC bins out to +4 mm; render ring 2-6 mm); a lesion at the face has no outside
            image there, and a lesion cut by the face is a truncated lesion, not a small one. Two slices: at least one whole
            slice beyond the partial-volume slice next to the lesion when the slice spacing is > 2.5 mm.
duct        duct voxels (21) ENCLOSED by the lesion (3D holes of the lesion label) become lesion (28), iterated until none is
            left: the duct ends at the lesion boundary (v4 obstruction logic) and the render fills those voxels as lesion (no
            lumen inside). TRAIN (VISQC_TARGETS.json, 873 REAL TRAIN lesions): enclosed duct in 2 / 873 = 0.2 % [0.0, 0.6]
            -> rare -> replaced. Duct voxels inside the 3 mm closing envelope but not enclosed (a duct in a groove or a tunnel
            open at both ends) occur in 62 / 873 = 7.1 % [5.4, 8.8] of TRAIN lesions, so they are NOT removed (removing them
            would push the synthetic share to 0 against a TRAIN 7 %); duct_envelope() reports them for the cohort comparison.
            Superseded for grow by the hole rule below (USER RULE 2026-12-03); absorb_duct is kept for older runs.
holes       USER RULE (2026-12-03, direct, highest priority): no holes inside the tumour label. close_label(): every voxel in a
            3D hole of the tumour (binary_fill_holes, 6-connected background) or in a per-axial-slice 2D hole (axis 2,
            4-connected background) becomes tumour, whatever its host label, iterated to a fixed point; the only exception
            are the protected vessels (VASC_PROTECT 3, 5, 22, 26, 27): an encased vessel passes through the tumour and may
            stay as a 2D hole, but a protected voxel in a 3D hole (a vessel fragment fully enclosed) is not physical and the
            attempt is rejected. The duct (21) inside the filled tumour therefore ends at the tumour boundary (v4 obstruction:
            PDAC obstructs the duct, no patent lumen through it); upstream duct handling is unchanged. Isolated tumour
            components are not allowed: only the largest 26-connected component is kept (islands dropped and counted).
            inpaint_mask() lists the absorbed voxels that are not soft tissue (host label not in 0 / 17-20, or HU > HARD_HU),
            dilated by one voxel inside the tumour (partial volume of the lumen wall); the render fills them as tumour tissue
            like the narrowed-vessel and fat in-painting. hole_stats() is the one operator for grow, QC and the TRAIN
            descriptor (fieldca.calib.label_holes)."""
import numpy as np

DUCT = 21


def fov_required_mm(sp):
    return [max(5.0, 2.0 * float(s)) for s in sp]


def fov_margin_mm(mask, sp):
    zz = np.argwhere(mask); lo, hi = zz.min(0), zz.max(0)
    return [float(min(lo[a], mask.shape[a] - 1 - hi[a]) * sp[a]) for a in range(3)]


def fov_ok(mask, sp):
    m, q = fov_margin_mm(mask, sp), fov_required_mm(sp)
    return bool(all(a >= b for a, b in zip(m, q))), dict(margin_mm=m, required_mm=q)


def seed_ok(idx, shape, sp, r_eq_mm=0.0):
    """Seed filter (necessary condition, full-volume voxel indices idx (n, 3)): >= required margin + r_eq from every face."""
    k = np.ceil((np.asarray(fov_required_mm(sp)) + float(r_eq_mm)) / np.asarray(sp)).astype(int)
    idx = np.asarray(idx)
    return np.all((idx >= k) & (idx <= np.asarray(shape) - 1 - k), axis=1)


def duct_in_extent(mask, lab, sp=None):
    """Duct voxels enclosed by the lesion (3D holes of the lesion label labelled 21)."""
    from scipy import ndimage as ndi
    return ndi.binary_fill_holes(mask) & ~mask & (lab == DUCT)


def duct_envelope(mask, lab, sp):
    """Duct voxels inside the 3 mm closing envelope of the lesion (fieldca.gen.grow_c7.occlusion operator); report only."""
    from fieldca.gen.grow_c7 import occlusion
    return occlusion(mask, lab, sp, DUCT)


def absorb_duct(mask, lab, sp, max_iter=5):
    """mask | enclosed duct voxels, iterated until none is left. Returns (mask, n_voxels_added, iterations)."""
    add = np.zeros(mask.shape, bool); it = 0
    for it in range(1, max_iter + 1):
        d = duct_in_extent(mask | add, lab, sp)
        if not d.any(): break
        add |= d
    return mask | add, int(add.sum()), it


PROTECT = (3, 5, 22, 26, 27)          # fieldca.place.params.VASC_PROTECT (asserted equal in tests)
HARD_HU = 300.0                       # fieldca.place.params.HARD_HU
SOFT = (0, 17, 18, 19, 20)


def holes_3d(mask):
    from scipy import ndimage as ndi
    return ndi.binary_fill_holes(mask) & ~mask


def holes_2d(mask, axis=2):
    """Per-slice (axial, axis 2) enclosed holes of the mask."""
    from scipy import ndimage as ndi
    out = np.zeros(mask.shape, bool)
    for z in np.where(mask.any(axis=tuple(a for a in range(3) if a != axis)))[0]:
        idx = [slice(None)] * 3; idx[axis] = z; idx = tuple(idx)
        out[idx] = ndi.binary_fill_holes(mask[idx]) & ~mask[idx]
    return out


def hole_stats(mask, lab, protect=PROTECT):
    """Counts with the one operator: 3D holes, per-slice 2D holes, their protected / non-protected parts, label make-up,
    26-connected components of the mask."""
    from scipy import ndimage as ndi
    h3, h2 = holes_3d(mask), holes_2d(mask)
    pr = np.isin(lab, protect)
    _, n = ndi.label(mask, np.ones((3, 3, 3)))
    lab_of = lambda h: {int(a): int(b) for a, b in zip(*np.unique(lab[h], return_counts=True))} if h.any() else {}
    return dict(holes3d_vox=int(h3.sum()), holes3d_protected_vox=int((h3 & pr).sum()), holes3d_labels=lab_of(h3),
                holes2d_vox=int(h2.sum()), holes2d_nonprotected_vox=int((h2 & ~pr).sum()), holes2d_labels=lab_of(h2),
                n_cc26=int(n))


def label_ok(st):
    """The hard gate: no 3D hole, 2D holes only protected vessel, one 26-connected component."""
    return bool(st['holes3d_vox'] == 0 and st['holes2d_nonprotected_vox'] == 0 and st['n_cc26'] == 1)


def close_label(mask, lab, protect=PROTECT, max_iter=20):
    """mask | every non-protected voxel in a 3D or per-slice 2D hole, to a fixed point; then the largest 26-connected
    component only. Returns (mask, info); info['reject'] is set when a protected voxel sits in a 3D hole."""
    from scipy import ndimage as ndi
    pr = np.isin(lab, protect)
    add = np.zeros(mask.shape, bool); it = 0
    for it in range(1, max_iter + 1):
        m = mask | add
        h = (holes_3d(m) | holes_2d(m)) & ~pr
        if not h.any(): break
        add |= h
    m = mask | add
    cc, n = ndi.label(m, np.ones((3, 3, 3)))
    dropped = 0
    if n > 1:
        keep = int(np.argmax(np.bincount(cc.ravel())[1:]) + 1)
        dropped = int((m & (cc != keep)).sum()); m = cc == keep
        add &= m
    st = hole_stats(m, lab, protect)
    info = dict(added_vox=int(add.sum()), added_labels={int(a): int(b) for a, b in zip(*np.unique(lab[add], return_counts=True))} if add.any() else {},
                iterations=it, islands_dropped_vox=dropped, islands_n=int(max(n - 1, 0)), after=st,
                reject=('protected vessel fragment enclosed in 3D (%d vox)' % st['holes3d_protected_vox']) if st['holes3d_protected_vox'] else None)
    return m, add, info


def inpaint_mask(mask, added, lab, ct, sp=None):
    """Absorbed voxels that are not soft tissue (host label outside 0 / 17-20, or HU > HARD_HU), dilated by one voxel inside
    the mask; the render fills them as tumour tissue."""
    from scipy import ndimage as ndi
    core = added & (~np.isin(lab, SOFT) | (ct > HARD_HU))
    if not core.any(): return core
    return ndi.binary_dilation(core, np.ones((3, 3, 3))) & mask
