#!/usr/bin/env python3
"""Axial training slices for TransUNet, prepared as the repository describes (datasets/README.md): HU clipped to [-125, 275] and
scaled to [0, 1]. The training set has about four million slices, far more than the paper's 14,000 iterations x 24 slices can use,
so a uniform random sample of 400,000 slices is stored: $PB_WORK/transunet/slices/<ID>.h5 with image (uint16, HU + 125) and
label (uint8 official ids), one compressed chunk per slice."""
import json, os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np

NIF = Path(os.environ['PB_NIFTI']) / 'Tr'; OUT = Path(os.environ['PB_WORK']) / 'transunet' / 'slices'; TOTAL = 400000


def one(task):
    cid, share = task; f = OUT / (cid + '.h5')
    if f.exists():
        with h5py.File(str(f), 'r') as h: return cid, len(h['image'])
    import SimpleITK as sitk
    rd = lambda n: sitk.GetArrayFromImage(sitk.ReadImage(str(NIF / cid / n)))
    img, lab = rd('ct.nii.gz'), rd('label.nii.gz'); rng = np.random.default_rng(int(''.join(c for c in cid if c.isdigit())))
    z = np.sort(rng.choice(len(img), min(len(img), max(1, int(np.ceil(len(img) * share)))), replace=False))
    tmp = OUT / ('.%d_%s.h5' % (os.getpid(), cid))
    with h5py.File(str(tmp), 'w') as h:
        for n, a in (('image', (np.clip(img[z], -125, 275) + 125).astype(np.uint16)), ('label', lab[z])):
            h.create_dataset(n, data=a, chunks=(1,) + a.shape[1:], compression='gzip', compression_opts=1)
    os.replace(str(tmp), str(f)); return cid, len(z)


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True); ids = (NIF.parent / 'Tr_ids.txt').read_text().split()
    n = {c: json.loads((NIF / c / 'receipt.json').read_text())['shape'][0] for c in ids}; share = min(1.0, TOTAL / sum(n.values()))
    with ProcessPoolExecutor(int(os.environ.get('PB_CPUS', 8))) as ex: r = dict(ex.map(one, [(c, share) for c in ids]))
    (OUT.parent / 'slices.json').write_text(json.dumps(r)); print('%d of %d slices of %d cases' % (sum(r.values()), sum(n.values()), len(r)))
