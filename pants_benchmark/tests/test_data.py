"""Data-path tests on synthetic volumes that go through a literal copy of R-Super's nii2npz transform.
run: python pants_benchmark/tests/test_data.py     (or python -m pytest pants_benchmark/tests)"""
import math, sys, tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'data'))
import common as C  # noqa: E402
import labels as L  # noqa: E402


def nii2npz_transform(img, lab):
    """R-Super rsuper_train/dataset_conversion/nii2npz.py process_file(), CT branch: clip, z-score, pad to >= 128."""
    img = np.clip(img.astype(np.float32), -991, 500)
    mean = np.mean(img); std = np.std(img)
    img -= mean; img /= std
    z, y, x = img.shape
    if z < 128:
        d = int(math.ceil((128. - z) / 2)); img = np.pad(img, ((d, d), (0, 0), (0, 0))); lab = np.pad(lab, ((0, 0), (d, d), (0, 0), (0, 0)))
    if y < 128:
        d = int(math.ceil((128. - y) / 2)); img = np.pad(img, ((0, 0), (d, d), (0, 0))); lab = np.pad(lab, ((0, 0), (0, 0), (d, d), (0, 0)))
    if x < 128:
        d = int(math.ceil((128. - x) / 2)); img = np.pad(img, ((0, 0), (0, 0), (d, d))); lab = np.pad(lab, ((0, 0), (0, 0), (0, 0), (d, d)))
    return img.astype(np.float32), lab.astype(np.int8)


def phantom(shape, seed):
    rng = np.random.default_rng(seed)
    hu = rng.normal(40, 30, shape).round()
    hu[:, :6, :] = -1024                      # air below the clip bound
    hu[:, -5:, 10:20] = 900                   # bone above the clip bound
    names = L.NAMES_42
    lab = np.zeros((len(names),) + shape, np.int8)
    z, y, x = shape
    i = names.index
    lab[i('liver'), 2:z - 2, 10:30, 10:40] = 1
    lab[i('pancreas'), 4:10, 30:44, 20:50] = 1
    lab[i('pancreas_head'), 4:10, 30:44, 20:30] = 1
    lab[i('pancreas_body'), 4:10, 30:44, 30:40] = 1
    lab[i('pancreas_tail'), 4:10, 30:44, 40:48] = 1              # voxels 48:50 stay plain pancreas (id 17)
    lab[i('pancreatic_lesion'), 5:8, 34:40, 26:34] = 1           # overlaps head and body: must become id 28
    lab[i('celiac_trunk'), 3:5, 50:52, 20:24] = 1                # -> official celiac_artery (5)
    lab[i('rectum'), 0:3, 60:70, 60:70] = 1                      # not a PanTS class: must stay background
    return hu, lab


def expected_label(lab, names):
    i = names.index
    e = np.zeros(lab.shape[1:], np.uint8)
    e[lab[i('liver')] > 0] = 14; e[lab[i('celiac_trunk')] > 0] = 5
    e[lab[i('pancreas')] > 0] = 17; e[lab[i('pancreas_body')] > 0] = 18; e[lab[i('pancreas_head')] > 0] = 19
    e[lab[i('pancreas_tail')] > 0] = 20; e[lab[i('pancreatic_lesion')] > 0] = 28
    return e


def write(d, cid, img, msk):
    np.savez_compressed(d / (cid + '.npz'), img); np.savez_compressed(d / (cid + '_gt.npz'), msk)


def test_restore_and_labels():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        for shape in ((140, 150, 160), (40, 150, 160), (61, 150, 99)):
            hu, lab = phantom(shape, 1); img, msk = nii2npz_transform(hu, lab); write(d, 'x', img, msk)
            n, sh, ch = C.iter_channels(d / 'x_gt.npz')
            assert n == 42 and sh == img.shape
            lm, count = L.to_label_map(ch, L.NAMES_42, sh)
            assert count == [int(m.sum()) for m in msk]
            zero, k, how = C.hu_scale(img); assert how == 'both clip bounds'
            sl = C.padding_slices(img, lm)
            out = C.restore_hu(img[sl], zero, k)
            assert out.shape == shape and np.array_equal(out, np.clip(hu, -991, 500).astype(np.int16))
            assert np.array_equal(lm[sl], expected_label(lab, L.NAMES_42)) and set(np.unique(lm)) == {0, 5, 14, 17, 18, 19, 20, 28}


def test_one_bound_or_none():
    """Only one clip bound hit: exact through the integer grey-value step. No bound hit: refused."""
    rng = np.random.default_rng(0); hu = rng.normal(40, 60, (60, 130, 130)).round(); none = np.zeros((42,) + hu.shape, np.int8)
    for low in (True, False):
        h = hu.copy(); h[:, :6] = -1024 if low else 900
        img = nii2npz_transform(h, none)[0][34:94]
        zero, k, how = C.hu_scale(img); assert how.startswith('one clip bound')
        assert np.array_equal(C.restore_hu(img, zero, k), np.clip(h, -991, 500).astype(np.int16))
    try: C.hu_scale(nii2npz_transform(hu, none)[0][34:94]); raise AssertionError('must be refused')
    except ValueError: pass


def test_channel_mapping():
    ch = L.channel_of_official(L.NAMES_42)
    assert ch[28] == 33 and ch[5] == L.NAMES_42.index('celiac_trunk') and ch[21] is None and ch[14] == L.NAMES_42.index('liver')
    ch26 = L.channel_of_official(L.NAMES_26)
    assert ch26[28] == 19 and ch26[5] is None and ch26[21] is None
    assert L.WRITE_ORDER[-1] == 28 and L.WRITE_ORDER.index(17) < L.WRITE_ORDER.index(18)


def test_nifti_orientation():
    """The written header must describe the cache orientation: nibabel axis codes R, A, I; SimpleITK 'RAI'; and R-Super's
    own reorientation to 'RAI' must leave the array untouched (so NIfTI inference sees exactly the npz array)."""
    import SimpleITK as sitk, nibabel as nib
    a = np.arange(4 * 5 * 6, dtype=np.int16).reshape(4, 5, 6)
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / 'x.nii.gz'; C.atomic_write_image(a, f)
        img = sitk.ReadImage(str(f))
        assert sitk.DICOMOrientImageFilter().GetOrientationFromDirectionCosines(img.GetDirection()) == 'RAI'
        o = sitk.DICOMOrientImageFilter(); o.SetDesiredCoordinateOrientation('RAI')
        assert np.array_equal(sitk.GetArrayFromImage(o.Execute(img)), a) and np.array_equal(sitk.GetArrayFromImage(img), a)
        n = nib.load(str(f))
        assert nib.aff2axcodes(n.affine) == ('R', 'A', 'I') and n.header.get_zooms()[:3] == (1.0, 1.0, 1.0)
        assert np.array_equal(np.asanyarray(n.dataobj).transpose(2, 1, 0), a)


def test_prepare_and_dataset_folders():
    """data/prepare.py and build_nnunet_raw.py on a small cache: check, conversion, summary, refusal of a wrong channel order."""
    import csv, json, os, subprocess
    D = Path(__file__).resolve().parent.parent / 'data'
    with tempfile.TemporaryDirectory() as d:
        d = Path(d); npz = d / 'npz'; npz.mkdir(); rows = {'tr': [], 'te': []}; i = L.NAMES_42.index
        for k in range(8):
            cid = 'BDMAP_%08d' % (k + 1); z = 40 if k == 0 else 130
            hu, lab = phantom((z, 170, 170), k)
            def box(n, y0, y1, x0, x1, z0=0, z1=None): lab[i(n), z0:z1, y0:y1, x0:x1] = 1
            zz = 130 / z
            box('liver', 70, 150, 90, 165); box('pancreas', 30, 44, 20, 20 + int(30 * zz) if z > 50 else 80)
            box('spleen', 70, 100, 5, 5 + int(20 * zz)); box('kidney_left', 105, 135, 5, 5 + int(30 * min(zz, 2)), z // 2); box('lung_left', 105, 135, 5, 35, 0, 4)
            if k % 2: lab[i('pancreatic_lesion')] = 0
            write(npz, cid, *nii2npz_transform(hu, lab)); rows['tr' if k < 5 else 'te'].append({'BDMAP ID': cid, 'number of pancreatic lesion instances': '%.1f' % (k % 2 == 0)})
        rows['tr'].append({'BDMAP ID': 'BDMAP_00000099', 'number of pancreatic lesion instances': ''})          # not in the cache
        for s in rows:
            with open(d / (s + '.csv'), 'w', newline='') as f: w = csv.DictWriter(f, list(rows[s][0])); w.writeheader(); w.writerows(rows[s])
        env = dict(os.environ, PB_NPZ_DIR=str(npz), PB_TRAIN_CSV=str(d / 'tr.csv'), PB_TEST_CSV=str(d / 'te.csv'), PB_NIFTI=str(d / 'nifti'), PB_CPUS='2')
        (npz / 'list').mkdir(); names = list(L.NAMES_42); names[i('aorta')] = 'zzz'                      # shifts every later channel by one
        (npz / 'list' / 'label_names.yaml').write_text(''.join('- %s\n' % n for n in names))
        r = subprocess.run([sys.executable, str(D / 'prepare.py')], env=env, capture_output=True, text=True)
        assert r.returncode != 0 and 'CHECK FAILED' in r.stderr and not (d / 'nifti' / 'Tr').exists(), r.stdout + r.stderr
        (npz / 'list' / 'label_names.yaml').unlink()
        for _ in range(2):                                                                                       # the second run only skips
            r = subprocess.run([sys.executable, str(D / 'prepare.py')], env=env, capture_output=True, text=True); assert r.returncode == 0, r.stdout + r.stderr
        S = json.loads((d / 'nifti' / 'SUMMARY.json').read_text())
        assert S['Tr']['converted'] == 5 and S['Tr']['with_lesion'] == 3 and S['Tr']['not_in_cache'] == ['BDMAP_00000099'] and S['Te']['converted'] == 3, S
        for fmt in ('v2', 'v1'):
            r = subprocess.run([sys.executable, str(D / 'build_nnunet_raw.py'), '--format', fmt, '--nifti', str(d / 'nifti'), '--raw', str(d / fmt)], capture_output=True, text=True)
            if r.returncode and 'WinError 1314' in r.stderr: print('  (symbolic links not permitted here: dataset folders not tested)'); return
            assert r.returncode == 0, r.stderr
        dj = json.loads((d / 'v2' / 'Dataset901_PanTS' / 'dataset.json').read_text())
        assert dj['numTraining'] == 5 and dj['labels']['pancreas'] == [17, 18, 19, 20, 21, 28] and dj['labels']['pancreatic_lesion'] == 28
        d1 = json.loads((d / 'v1' / 'nnUNet_raw_data' / 'Task901_PanTS' / 'dataset.json').read_text())
        assert d1['labels']['28'] == 'pancreatic_lesion' and len(d1['training']) == 5 and len(d1['test']) == 3


if __name__ == '__main__':
    for n, f in sorted(globals().items()):
        if n.startswith('test_') and callable(f):
            f(); print('PASS', n)
