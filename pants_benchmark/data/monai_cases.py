#!/usr/bin/env python3
"""Training cases for the MONAI based repositories (suprem, genesis, universal): orientation RAS, spacing 1.5 mm (image linear, label
nearest), the grid on which the SuPreM and Swin UNETR weights were pre-trained. Two folder layouts, exactly as the original loaders read them:

  <out>/suprem/<ID>/ct.nii.gz, segmentations/{pancreas,pdac,cyst,pnet}.nii.gz         and <out>/suprem_PanTS.txt
        SuPreM target_applications/pancreas_tumor_detection. `pdac` holds the PanTS lesion (label 2). PanTS does not tell tumour types
        apart, so `cyst` and `pnet`, which the loader also opens, are empty masks.
  <out>/universal/10_Decathlon/Task07_Pancreas/{imagesTr,labelsTr}/<ID>.nii.gz, post_labelsTr/<ID>.h5      and PanTS_{train,val,test}.txt
        CLIP-Driven-Universal-Model: template 10_07 is "pancreas and pancreas tumour" (labels 1 and 2). The .h5 is what the
        repository's label_transfer.py writes for this template: 32 channels, 11 = pancreas with tumour, 28 = tumour, the others -1.

usage: monai_cases.py suprem|universal        (output: $PB_WORK/3labels/cases15; can be interrupted and started again)"""
import os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from labels import pancreas_lesion  # noqa: E402

NIF = Path(os.environ['PB_NIFTI']) / 'Tr'; OUT = Path(os.environ['PB_WORK']) / '3labels' / 'cases15'
AFFINE = np.diag([1.5, 1.5, 1.5, 1.0]); TASK = '10_Decathlon/Task07_Pancreas'


def half_steps(n):
    """Output voxel k of an axis with n voxels lies at input position 1.5 k: between two voxels for odd k."""
    p = 1.5 * np.arange(int((n - 1) / 1.5) + 1); return np.floor(p).astype(int), np.ceil(p).astype(int)


def save(a, f):
    f.parent.mkdir(parents=True, exist_ok=True); tmp = f.parent / ('tmp_%d_%s' % (os.getpid(), f.name))
    nib.save(nib.Nifti1Image(a, AFFINE), str(tmp)); os.replace(str(tmp), str(f))


def load(cid):
    import SimpleITK as sitk
    rd = lambda f: sitk.GetArrayFromImage(sitk.ReadImage(str(NIF / cid / f))).transpose(2, 1, 0)[:, :, ::-1]     # (z,y,x) R A I -> (x,y,z) R A S
    img, seg = rd('ct.nii.gz').astype(np.float32), pancreas_lesion(rd('label.nii.gz'))
    for ax in range(3):
        lo, hi = half_steps(img.shape[ax])
        img = (np.take(img, lo, ax) + np.take(img, hi, ax)) * 0.5; seg = np.take(seg, lo, ax)
    return np.rint(img).astype(np.int16), np.ascontiguousarray(seg)


def suprem(cid):
    d = OUT / 'suprem' / cid
    if (d / 'ct.nii.gz').exists(): return                                                        # written last
    img, seg = load(cid)
    for name, m in (('pancreas', seg > 0), ('pdac', seg == 2), ('cyst', seg > 9), ('pnet', seg > 9)): save(m.astype(np.uint8), d / 'segmentations' / (name + '.nii.gz'))
    save(img, d / 'ct.nii.gz')


def universal(cid):
    import h5py
    d = OUT / 'universal' / TASK; f = d / 'imagesTr' / (cid + '.nii.gz')
    if f.exists(): return
    img, seg = load(cid); h = d / 'post_labelsTr' / (cid + '.h5'); h.parent.mkdir(parents=True, exist_ok=True); tmp = h.parent / ('tmp_%d_%s' % (os.getpid(), h.name))
    with h5py.File(str(tmp), 'w') as o:
        y = o.create_dataset('post_label', (1, 32) + seg.shape, np.uint8, chunks=(1, 1) + seg.shape, compression='gzip', compression_opts=1, fillvalue=255)
        y[0, 10] = seg > 0; y[0, 27] = seg == 2                                                   # unwritten channels read as 255, i.e. uint8(-1)
    os.replace(str(tmp), str(h)); save(seg, d / 'labelsTr' / (cid + '.nii.gz')); save(img, f)


def one(task):
    kind, cid = task
    try: globals()[kind](cid)
    except Exception as e: return '%s: %r' % (cid, e)


if __name__ == '__main__':
    kind = sys.argv[1]; ids = (NIF.parent / 'Tr_ids.txt').read_text().split(); bad = []
    with ProcessPoolExecutor(int(os.environ.get('PB_CPUS', 8))) as ex:
        for i, r in enumerate(ex.map(one, [(kind, c) for c in ids]), 1):
            if r: bad.append(r); print('FAILED', r, flush=True)
            if i % 200 == 0: print('%d / %d' % (i, len(ids)), flush=True)
    if bad: sys.exit('%d of %d cases failed' % (len(bad), len(ids)))
    if kind == 'suprem': (OUT / 'suprem_PanTS.txt').write_text(''.join(c + '\n' for c in ids))
    else:
        (OUT / 'universal' / 'PanTS_train.txt').write_text(''.join('%s/imagesTr/%s.nii.gz %s/labelsTr/%s.nii.gz\n' % (TASK, c, TASK, c) for c in ids))
        for s in ('val', 'test'): (OUT / 'universal' / ('PanTS_%s.txt' % s)).write_text('')          # opened by the loader, not used for training
    print('%s: %d cases' % (kind, len(ids)))
