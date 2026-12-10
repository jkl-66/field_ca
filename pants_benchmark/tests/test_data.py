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


def test_restore_and_labels():
    for shape, padded in (((140, 150, 160), [0, 0, 0]), ((40, 150, 160), [88, 0, 0]), ((61, 150, 99), [68, 0, 30])):
        hu, lab = phantom(shape, 1)
        img, msk = nii2npz_transform(hu, lab)
        st = C.clip_stats(img)
        assert st['restorable'], st
        sl, removed = C.padding_slices(img, msk)
        assert removed == padded, (shape, removed)
        out = C.restore_hu(img[sl], st)
        assert out.shape == shape and out.dtype == np.int16
        assert np.array_equal(out, np.clip(hu, -991, 500).astype(np.int16)), np.abs(out - np.clip(hu, -991, 500)).max()
        lm = L.to_label_map(msk[(slice(None),) + sl], L.NAMES_42)
        assert np.array_equal(lm, expected_label(lab, L.NAMES_42))
        assert set(np.unique(lm)) == {0, 5, 14, 17, 18, 19, 20, 28}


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


def test_not_restorable_is_detected():
    rng = np.random.default_rng(0)
    hu = rng.normal(40, 30, (130, 130, 130))                      # never reaches a clip bound
    img, _ = nii2npz_transform(hu, np.zeros((42, 130, 130, 130), np.int8))
    assert not C.clip_stats(img)['restorable']


def test_channel_mapping():
    ch = L.channel_of_official(L.NAMES_42)
    assert ch[28] == 33 and ch[5] == L.NAMES_42.index('celiac_trunk') and ch[21] is None and ch[14] == L.NAMES_42.index('liver')
    ch26 = L.channel_of_official(L.NAMES_26)
    assert ch26[28] == 19 and ch26[5] is None and ch26[21] is None
    assert L.WRITE_ORDER[-1] == 28 and L.WRITE_ORDER.index(17) < L.WRITE_ORDER.index(18)


def test_end_to_end_scripts():
    """inspect -> convert -> summary -> nnU-Net raw folders, through the command-line scripts."""
    import csv, json, subprocess
    D = Path(__file__).resolve().parent.parent / 'data'
    with tempfile.TemporaryDirectory() as d:
        d = Path(d); npz = d / 'npz'; npz.mkdir()
        rows = {'Tr': [], 'Te': []}
        for k in range(8):
            cid = 'BDMAP_%08d' % (k + 1); split = 'Tr' if k < 5 else 'Te'
            hu, lab = phantom((40 if k == 0 else 130, 132, 134), k)
            hu[:] = np.where(hu > -900, hu + 0, hu)
            if k % 2: lab[L.NAMES_42.index('pancreatic_lesion')] = 0
            # anatomical volumes for the inspection gate (ml at 1 mm^3): enlarge organs
            z = hu.shape[0]
            lab[L.NAMES_42.index('liver'), :, 8:120, 8:124] = 1
            lab[L.NAMES_42.index('spleen'), : min(z, 30), 60:110, 70:124] = 0
            img, msk = nii2npz_transform(hu, lab)
            np.savez_compressed(npz / (cid + '.npz'), img); np.savez_compressed(npz / (cid + '_gt.npz'), msk)
            rows[split].append({'BDMAP ID': cid, 'number of pancreatic lesion instances': 0 if k % 2 else 1})
        for split, name in (('Tr', 'train.csv'), ('Te', 'test.csv')):
            with open(d / name, 'w', newline='') as f:
                w = csv.DictWriter(f, fieldnames=list(rows[split][0])); w.writeheader(); w.writerows(rows[split])
        r = subprocess.run([sys.executable, str(D / 'inspect_npz.py'), '--npz_dir', str(npz), '--train_csv', str(d / 'train.csv'),
                            '--test_csv', str(d / 'test.csv'), '--out', str(d / 'rep'), '--n', '8', '--workers', '2'], capture_output=True, text=True)
        rep = json.loads((d / 'rep' / 'NPZ_INSPECT.json').read_text())
        assert rep['gates']['lesion_channel_matches_csv'] and rep['gates']['hu_restorable'] and rep['gates']['mask_binary'], rep['gates']
        assert rep['lesion_channel']['index'] == 33 and rep['channel_names_source'].startswith('fallback')
        assert not rep['gates']['organ_volumes_anatomical'] and r.returncode == 1       # phantom organs are not anatomical: gate must fail
        for split, name in (('Tr', 'train.csv'), ('Te', 'test.csv')):
            base = [sys.executable, str(D / 'npz_to_nifti.py'), '--csv', str(d / name), '--split', split, '--out', str(d / 'nifti')]
            r = subprocess.run(base + ['--npz_dir', str(npz), '--report', str(d / 'rep'), '--workers', '2'], capture_output=True, text=True)
            assert r.returncode != 0 and 'not PASS' in (r.stderr + r.stdout)                # refuses without a PASS report
            r = subprocess.run(base + ['--npz_dir', str(npz), '--report', str(d / 'rep'), '--workers', '2', '--force'], capture_output=True, text=True)
            assert r.returncode == 0, r.stderr
            subprocess.run(base + ['--summary'], check=True, capture_output=True)
        s = json.loads((d / 'nifti' / 'Tr_SUMMARY.json').read_text())
        assert s['n_ok'] == 5 and s['n_failed'] == 0 and s['n_padding_removed'] == 1 and s['n_lesion_positive_by_mask'] == 3
        assert s['csv_positive_but_empty_mask'] == [] and s['mask_positive_but_csv_negative'] == []
        for fmt in ('v2', 'v1'):
            r = subprocess.run([sys.executable, str(D / 'build_nnunet_raw.py'), '--format', fmt, '--nifti', str(d / 'nifti'), '--raw', str(d / fmt)],
                               capture_output=True, text=True)
            if r.returncode != 0 and ('privilege' in r.stderr or 'WinError 1314' in r.stderr):
                print('  (symlinks not permitted on this machine: dataset-folder step skipped)'); return
            assert r.returncode == 0, r.stderr
        r = subprocess.run([sys.executable, str(D / 'build_nnunet_raw.py'), '--format', 'v2', '--nifti', str(d / 'nifti'), '--raw', str(d / 'v2s'),
                            '--id', '991', '--limit_tr', '4', '--limit_te', '2'], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        ds = d / 'v2s' / 'Dataset991_PanTS'
        tr4 = sorted(f.name[:-7] for f in (ds / 'labelsTr').iterdir())
        assert len(tr4) == 4 and len(list((ds / 'imagesTs').iterdir())) == 2
        kinds = [json.loads((d / 'nifti' / 'Tr' / c / 'receipt.json').read_text())['lesion_voxels'] > 0 for c in tr4]
        assert sum(kinds) == 2, kinds                                             # half with a lesion, half without
        dj = json.loads((d / 'v2' / 'Dataset901_PanTS' / 'dataset.json').read_text())
        assert dj['numTraining'] == 5 and dj['labels']['pancreas'] == [17, 18, 19, 20, 21, 28] and dj['labels']['pancreatic_lesion'] == 28
        d1 = json.loads((d / 'v1' / 'nnUNet_raw_data' / 'Task901_PanTS' / 'dataset.json').read_text())
        assert d1['labels']['28'] == 'pancreatic_lesion' and len(d1['training']) == 5 and len(d1['test']) == 3


if __name__ == '__main__':
    for n, f in sorted(globals().items()):
        if n.startswith('test_') and callable(f):
            f(); print('PASS', n)
