"""Shared helpers for the npz cache written by R-Super's dataset_conversion (abdomenatlas_3d.py + nii2npz.py).

What that pipeline did to every case (verified in the R-Super source, see ../docs/DATA.md):
  reorient to RAI (array axes x -> Right, y -> Anterior, z -> Inferior), resample to 1 x 1 x 1 mm (in-plane B-spline, through-plane nearest neighbour), no cropping,
  clip HU to [-991, 500], z-score with the mean/std of the WHOLE clipped volume, zero-pad every axis shorter than 128,
  np.savez_compressed(<ID>.npz, image float32 (Z, Y, X)) and np.savez_compressed(<ID>_gt.npz, mask int8 (C, Z, Y, X)).
The mean and std are not stored. They are recovered here from the two clip bounds: in a clipped volume the smallest value
is exactly (-991 - mean) / std and the largest is exactly (500 - mean) / std, so
  HU = -991 + (v - v_min) * 1491 / (v_max - v_min)
whenever both bounds were hit (air below -991 HU and bone above 500 HU; 1900 of 1901 public PanTS CTs). When only one bound
was hit, the grey-value step gives the missing scale: the CTs are integer valued, so neighbouring values are 1 / std apart.
"""
import csv, hashlib, os, re, zipfile
from pathlib import Path

import numpy as np

CLIP_LO, CLIP_HI = -991.0, 500.0
MIN_AT_BOUND = 20                    # voxels that must sit exactly on each clip bound for the inversion to be trusted
csv.field_size_limit(10 ** 8)         # the metadata CSVs contain whole reports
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


def iter_channels(path):
    """(number of channels, spatial shape, generator of (Z, Y, X) channels) of a (C, Z, Y, X) npz, read one channel at a time:
    a whole-body case with 42 channels would need tens of GB when loaded at once."""
    z = zipfile.ZipFile(str(path)); names = z.namelist(); f = z.open('arr_0.npy' if 'arr_0.npy' in names else names[0])
    v = np.lib.format.read_magic(f)
    shape, fortran, dtype = (np.lib.format.read_array_header_1_0 if v == (1, 0) else np.lib.format.read_array_header_2_0)(f)
    if len(shape) != 4: raise ValueError('mask array has shape %s' % (shape,))

    def gen():
        if fortran:
            m = load_npz(path)
            for c in range(shape[0]): yield m[c]
        else:
            n = int(np.prod(shape[1:])) * dtype.itemsize
            for _ in range(shape[0]):
                buf = bytearray(n); view = memoryview(buf); got = 0
                while got < n:
                    k = f.readinto(view[got:])
                    if not k: raise ValueError('truncated file %s' % path)
                    got += k
                yield np.frombuffer(buf, dtype).reshape(shape[1:])
        f.close(); z.close()
    return shape[0], tuple(shape[1:]), gen()


def hu_scale(v):
    """(value at HU 0, HU per unit, method) of a z-scored volume, or ValueError when it cannot be recovered."""
    lo, hi = float(v.min()), float(v.max())
    if not np.isfinite(lo + hi) or hi <= lo: raise ValueError('image is constant or not finite')
    at_lo, at_hi = int(np.count_nonzero(v == v.min())) >= MIN_AT_BOUND, int(np.count_nonzero(v == v.max())) >= MIN_AT_BOUND
    if at_lo and at_hi:
        k = (CLIP_HI - CLIP_LO) / (hi - lo)
        return lo - CLIP_LO / k, k, 'both clip bounds'
    u = np.unique(v)
    d = np.diff(u.astype(np.float64)); step = float(np.median(d[d > 1e-6])) if len(u) > 50 else 0.0
    n = round((hi - lo) / step) if step else 0                       # HU range of the volume in integer steps
    if not (at_lo or at_hi) or not 100 <= n <= CLIP_HI - CLIP_LO or abs((hi - lo) / step - n) > 0.25:
        raise ValueError('HU cannot be recovered (no clip bound hit, or not integer valued)')
    k = n / (hi - lo)
    return (lo - CLIP_LO / k if at_lo else hi - CLIP_HI / k), k, 'one clip bound and the grey-value step'


def restore_hu(v, zero, k):
    """z-scored float32 volume -> int16 HU in [-991, 500], slice by slice."""
    out = np.empty(v.shape, np.int16)
    for i in range(v.shape[0]): out[i] = np.clip(np.rint((v[i].astype(np.float64) - zero) * k), CLIP_LO, CLIP_HI)
    return out


def padding_slices(img, lab):
    """Slices that remove the constant slabs added by nii2npz: only axes of length 128/129 can be padded, a padded plane is
    exactly 0.0 in the image and empty in the label map, and both sides have the same width."""
    sl = []
    for ax in range(3):
        n = img.shape[ax]; a, b = 0, n
        if n in (PAD_TARGET, PAD_TARGET + 1):
            other = tuple(i for i in range(3) if i != ax)
            zero = ~np.any(img != 0, axis=other) & ~np.any(lab != 0, axis=other)
            while a < n and zero[a]: a += 1
            while b > a and zero[b - 1]: b -= 1
            if a == 0 or a != n - b or b <= a: a, b = 0, n
        sl.append(slice(a, b))
    return tuple(sl)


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
    sitk.WriteImage(img, str(tmp), True, 1)                # fast gzip level
    os.replace(tmp, path)
