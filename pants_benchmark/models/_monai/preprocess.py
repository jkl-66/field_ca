#!/usr/bin/env python3
"""Deterministic part of the SuPreM / Universal Model input pipeline, done once and stored: orientation RAS, spacing 1.5 mm
(image linear, label nearest). Shared by suprem, genesis and universal, which differ only in the HU window applied later.
  $PB_WORK/cache15/<ID>_img.npy   int16 HU       <ID>_seg.npy   uint8 official ids       <ID>_idx.npz   candidate crop centres:
                                                                                         fg (label > 0), bg (label 0) with their HU,
                                                                                         bounding boxes of HU > each window's minimum
The .npy files are read through memory mapping during training, so only the 96^3 crop is loaded."""
import os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

OUT = Path(os.environ['PB_WORK']) / 'cache15'; NIF = Path(os.environ['PB_NIFTI']) / 'Tr'
WINDOW_MIN = (-1000, -250, -175)                 # Models Genesis, SuPreM, Universal Model


def half_steps(n):
    """Output voxel k of an axis with n voxels lies at input position 1.5 k: between two voxels for odd k."""
    p = 1.5 * np.arange(int((n - 1) / 1.5) + 1); return np.floor(p).astype(int), np.ceil(p).astype(int)


def one(cid):
    done = OUT / (cid + '_idx.npz')
    if done.exists(): return None
    try:
        import SimpleITK as sitk
        rd = lambda f: sitk.GetArrayFromImage(sitk.ReadImage(str(NIF / cid / f))).transpose(2, 1, 0)[:, :, ::-1]     # (z,y,x) R A I -> (x,y,z) R A S
        img, seg = rd('ct.nii.gz').astype(np.float32), rd('label.nii.gz')
        for ax in range(3):
            lo, hi = half_steps(img.shape[ax])
            img = (np.take(img, lo, ax) + np.take(img, hi, ax)) * 0.5; seg = np.take(seg, lo, ax)
        img = np.rint(img).astype(np.int16); seg = np.ascontiguousarray(seg); rng = np.random.default_rng(int(''.join(c for c in cid if c.isdigit())))
        pick = lambda flat, k: flat if len(flat) <= k else rng.choice(flat, k, replace=False)
        fg = pick(np.flatnonzero(seg), 20000)
        bg = rng.integers(0, seg.size, 60000); bg = bg[seg.ravel()[bg] == 0][:40000]
        box = []
        for t in WINDOW_MIN:
            m = img > t; b = []
            for ax in range(3):
                w = np.flatnonzero(m.any(axis=tuple(i for i in range(3) if i != ax))); b.append((w[0], w[-1] + 1) if len(w) else (0, img.shape[ax]))
            box.append(b)
        for f, a in (('_img.npy', img), ('_seg.npy', seg)):
            tmp = OUT / ('.%d_%s%s' % (os.getpid(), cid, f)); np.save(str(tmp), a); os.replace(str(tmp), str(OUT / (cid + f)))
        u = lambda flat: np.stack(np.unravel_index(flat, seg.shape), 1).astype(np.int16)
        tmp = OUT / ('.%d_%s_idx.npz' % (os.getpid(), cid)); np.savez(str(tmp), fg=u(fg), bg=u(bg), bg_hu=img.ravel()[bg], box=np.array(box))
        os.replace(str(tmp), str(done)); return None
    except Exception as e:
        return '%s: %r' % (cid, e)


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True); ids = (NIF.parent / 'Tr_ids.txt').read_text().split(); bad = []
    with ProcessPoolExecutor(int(os.environ.get('PB_CPUS', 8))) as ex:
        for i, r in enumerate(ex.map(one, ids), 1):
            if r: bad.append(r); print('FAILED', r, flush=True)
            if i % 200 == 0: print('%d / %d' % (i, len(ids)), flush=True)
    if bad: sys.exit('%d of %d cases failed' % (len(bad), len(ids)))
    print('cache15: %d cases' % len(ids))
