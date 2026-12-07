"""Final evaluation with probabilities: 151 tumour patients (TEST_SET) + 150 tumour-free patients (NORMAL150).
infer TAG : no-TTA nnU-Net (tile 0.5, Gaussian; same as every earlier comparison) on all 301 CTs. Saves the hard
            segmentation (SimpleITK writer, original geometry) and the tumour probability p7 cropped to its p7 >= 0.02 box
            (uint8, p*255) in SimpleITK axis order (z, y, x), plus max p7 per patient.
            TAG = BASEA (baseline A, fold 0) or a fine-tune / soup tag (FTV5_<TAG>, fold 1).
usage: final_eval.py infer TAG"""
import json
import os
import sys
import time
from pathlib import Path
import numpy as np

from fieldca import site as _site
R8 = _site.opt('eval_root')     # optional legacy input
MF = 'Dataset875_PanVascAB/nnUNetTrainer__nnUNetPlans__3d_fullres'


def cases():
    # full PanTS test part: 151 tumour (TEST_SET) + every lesion-free remaining case (NORMAL_ALL); NORMAL150 is a subset
    t = [dict(c, set='tumour') for c in json.loads(_site.inp('test_set').read_text())['cases']]
    n = [dict(c, set='normal') for c in json.loads(_site.inp('normal_set').read_text())['cases']]
    return t + n


def done_ids(out):
    d = set()
    for f in out.glob('SUMMARY*.jsonl'):
        d |= {json.loads(l)['case_id'] for l in f.read_text().splitlines() if l.strip()}
    return d


def read_ct(io, path):
    """SimpleITK read; 2 PanTS test CTs (9812, 9871) have slightly non-orthonormal direction cosines that ITK refuses.
    Fallback: orthonormalise the rotation part of the affine (SVD, voxel data and spacing untouched), save to node-local /tmp,
    read that with the same SimpleITK reader, so the voxel grid is exactly the file's and matches the GT label."""
    try:
        return io.read_images([path]) + (False,)
    except RuntimeError:
        import tempfile
        import nibabel as nib
        img = nib.load(path)
        A = img.affine.copy()
        z = np.array(img.header.get_zooms()[:3], float)
        U, _, Vt = np.linalg.svd(A[:3, :3] / z)
        A[:3, :3] = (U @ Vt) * z
        d = Path(tempfile.mkdtemp(dir='/tmp'))
        f = d / 'ct.nii.gz'
        out = nib.Nifti1Image(np.asanyarray(img.dataobj), A, img.header.copy())
        out.set_qform(A, code=1)
        out.set_sform(A, code=1)
        nib.save(out, str(f))
        try:
            return io.read_images([str(f)]) + (True,)
        finally:
            f.unlink()
            d.rmdir()


def infer(tag, shard=0, nshard=1):
    sys.path.insert(0, str(_site.inp('nnunet_repo')))
    os.environ.setdefault('nnUNet_compile', 'false')
    import torch
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
    from nnunetv2.imageio.simpleitk_reader_writer import SimpleITKIO
    if tag == 'BASEA':
        mdir, fold = _site.inp('basea_results') / MF, 0
    elif (_site.inp('ft_root') / ('FTV5_' + tag) / 'results_A' / MF).exists():      # real-only controls (C0-C3) are arm A, fold 0
        mdir, fold = _site.inp('ft_root') / ('FTV5_' + tag) / 'results_A' / MF, 0
    else:
        mdir, fold = _site.inp('ft_root') / ('FTV5_' + tag) / 'results_B' / MF, 1
    assert (mdir / ('fold_%d' % fold) / 'checkpoint_final.pth').exists(), mdir
    out = R8 / ('EVAL_FINAL_' + tag)
    (out / 'seg').mkdir(parents=True, exist_ok=True)
    (out / 'p7').mkdir(exist_ok=True)
    pred = nnUNetPredictor(tile_step_size=0.5, use_gaussian=True, use_mirroring=False, perform_everything_on_device=True,
                           device=torch.device('cuda', 0), verbose=False, verbose_preprocessing=False, allow_tqdm=False)
    pred.initialize_from_trained_model_folder(str(mdir), use_folds=(fold,), checkpoint_name='checkpoint_final.pth')
    io = SimpleITKIO()
    summ_f = out / ('SUMMARY_s%d_of%d.jsonl' % (shard, nshard))
    done = done_ids(out)
    for k, c in enumerate(cases()):
        cid = c['case_id']
        if k % nshard != shard or cid in done:
            continue
        t0 = time.time()
        img, props, fixed = read_ct(io, c['ct'])
        seg, probs = pred.predict_single_npy_array(img, props, None, None, True)
        p7 = np.asarray(probs[7], dtype=np.float32)
        del probs
        io.write_seg(seg.astype(np.uint8), str(out / 'seg' / (cid + '.nii.gz')), props)
        m = p7 >= 0.02
        rec = dict(case_id=cid, set=c['set'], shape=list(p7.shape), spacing_zyx=[float(x) for x in props['spacing']],
                   max_p7=float(p7.max()), seg_tumour_vox=int((seg == 7).sum()), sec=round(time.time() - t0, 1), header_fixed=fixed)
        if m.any():
            idx = np.argwhere(m)
            lo, hi = idx.min(0), idx.max(0) + 1
            crop = p7[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
            np.savez_compressed(out / 'p7' / (cid + '.npz'), lo=lo, p=np.round(crop * 255).astype(np.uint8))
            rec['box'] = [lo.tolist(), hi.tolist()]
        with open(summ_f, 'a') as f:
            f.write(json.dumps(rec) + '\n')
        print(cid, c['set'], rec['max_p7'], rec['sec'], flush=True)
    print('FINAL_INFER_DONE', tag)


if __name__ == '__main__':
    if sys.argv[1] == 'infer':
        infer(sys.argv[2], *(int(x) for x in sys.argv[3:5]))
