"""Shared helpers for the npz cache written by R-Super's dataset_conversion (abdomenatlas_3d.py + nii2npz.py).

What that pipeline did to every case (verified in the R-Super source, see ../docs/DATA.md):
  reorient to RAI (array axes x -> Right, y -> Anterior, z -> Inferior), resample to 1 x 1 x 1 mm (in-plane B-spline, through-plane nearest neighbour), no cropping,
  clip HU to [-991, 500], z-score with the mean/std of the WHOLE clipped volume, zero-pad every axis shorter than 128,
  np.savez_compressed(<ID>.npz, image float32 (Z, Y, X)) and np.savez_compressed(<ID>_gt.npz, mask int8 (C, Z, Y, X)).
The mean and std are not stored. They are recovered here from the two clip bounds: in a clipped volume the smallest value
is exactly (-991 - mean) / std and the largest is exactly (500 - mean) / std, so
  HU = -991 + (v - v_min) * 1491 / (v_max - v_min)
whenever both bounds were hit (air below -991 HU and bone above 500 HU: true for abdominal CT; checked per case by
requiring many voxels to sit exactly on each bound - a volume that was not clipped has a unique extreme value).
"""
import csv, hashlib, os, re
from pathlib import Path

import numpy as np

CLIP_LO, CLIP_HI = -991.0, 500.0
MIN_AT_BOUND = 20                    # voxels that must sit exactly on each clip bound for the inversion to be trusted
PAD_TARGET = 128                     # nii2npz pads axes shorter than this (symmetric, constant 0 = the volume mean)
LESION_COL = re.compile(r'number of pancrea\w* lesion instances', re.I)
ID_COLS = ('BDMAP ID', 'BDMAP_ID', 'PanTS ID', 'PanTS_ID', 'case_id', 'case')


def load_npz(path):
    with np.load(str(path)) as z:
        key = 'arr_0' if 'arr_0' in z.files else z.files[0]
        return z[key]


def read_cases(csv_path):
    """[(case_id, lesion_count or None)] from a metadata CSV (id column: one of ID_COLS; lesion column optional)."""
    with open(csv_path, newline='', encoding='utf-8-sig') as f:
        r = csv.DictReader(f)
        idc = next((c for c in ID_COLS if c in (r.fieldnames or [])), None)
        if idc is None:
            raise ValueError('%s: no id column among %s' % (csv_path, ID_COLS))
        lc = next((c for c in r.fieldnames if LESION_COL.fullmatch(c.strip())), None)
        out = []
        for row in r:
            cid = (row.get(idc) or '').strip()
            if not cid: continue
            n = None
            if lc is not None:
                try: n = int(float(row[lc]))
                except (TypeError, ValueError): n = None
            out.append((cid, n))
    assert len({c for c, _ in out}) == len(out), 'duplicate ids in %s' % csv_path
    return out


def sha_order(ids):
    return sorted(ids, key=lambda c: hashlib.sha256(c.encode()).hexdigest())


def clip_stats(v):
    lo, hi = float(v.min()), float(v.max())
    n_lo, n_hi = int((v == lo).sum()), int((v == hi).sum())
    return dict(v_min=lo, v_max=hi, n_at_min=n_lo, n_at_max=n_hi,
                restorable=bool(hi > lo and n_lo >= MIN_AT_BOUND and n_hi >= MIN_AT_BOUND))


def restore_hu(v, st=None):
    """float z-scored volume -> int16 HU in [-991, 500]. Caller must check clip_stats(v)['restorable']."""
    st = st or clip_stats(v)
    hu = CLIP_LO + (v.astype(np.float64) - st['v_min']) * ((CLIP_HI - CLIP_LO) / (st['v_max'] - st['v_min']))
    return np.rint(hu).astype(np.int16)


def padding_slices(img, mask=None):
    """Slices that remove the constant-zero slabs added by nii2npz (only axes of length 128/129 can be padded; a padded
    slab is exactly 0.0 in the image and empty in every mask channel). Returns (slices, number of removed planes per axis)."""
    sl, removed = [], []
    for ax in range(3):
        n = img.shape[ax]; a = 0; b = n
        if n in (PAD_TARGET, PAD_TARGET + 1):
            other = tuple(i for i in range(3) if i != ax)
            zero = ~np.any(img != 0, axis=other)
            if mask is not None:
                zero &= ~np.any(mask != 0, axis=(0,) + tuple(i + 1 for i in other))
            while a < n and zero[a]: a += 1
            while b > a and zero[b - 1]: b -= 1
            if a != n - b or a == 0 or b <= a:        # nii2npz pads both sides by the same amount; otherwise leave untouched
                a, b = 0, n
        sl.append(slice(a, b)); removed.append(a + (n - b))
    return tuple(sl), removed


RAI_DIRECTION = (-1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, -1.0)


def atomic_write_image(arr_zyx, path):
    """Write a (Z, Y, X) array of the cache as NIfTI: 1 mm spacing, zero origin, direction diag(-1, -1, -1).

    R-Super reorients with SimpleITK's DICOMOrientImageFilter to 'RAI', which makes the array axes point to the patient's
    Right (x), Anterior (y) and Inferior (z); in SimpleITK/ITK (LPS) terms that is the direction matrix diag(-1, -1, -1).
    Writing an identity direction instead would declare the axes as Left/Posterior/Superior, i.e. a mirrored patient:
    readers that reorient by the header (nnU-Net's NibabelIOWithReorient, used by the official PanTS model, and R-Super's
    own inference) would then feed flipped anatomy to the network. The origin is not stored in the npz and is not needed."""
    import SimpleITK as sitk
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    img = sitk.GetImageFromArray(arr_zyx)
    img.SetSpacing((1.0, 1.0, 1.0)); img.SetOrigin((0.0, 0.0, 0.0)); img.SetDirection(RAI_DIRECTION)
    tmp = path.with_name('.tmp_%d_%s' % (os.getpid(), path.name))
    sitk.WriteImage(img, str(tmp), True)
    os.replace(tmp, path)
