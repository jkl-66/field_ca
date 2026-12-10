#!/usr/bin/env python3
"""Step D2. Build nnU-Net raw dataset folders from the converted NIfTI tree (symlinks only, nothing is copied).

  --format v2   <raw>/Dataset<ID>_<NAME>/{imagesTr,labelsTr,imagesTs,labelsTs}/ + dataset.json
                dataset.json = the OFFICIAL PanTS nnU-Net dataset.json (assets/official_nnunet/dataset.json: 28 ids, 'pancreas'
                as the region [17,18,19,20,21,28], regions_class_order) with numTraining set. Used by: nnunet, lhunet.
  --format v1   <raw>/nnUNet_raw_data/Task<ID>_<NAME>/{imagesTr,labelsTr,imagesTs,labelsTs}/ + dataset.json (nnU-Net v1 layout,
                29-class softmax label map with the same ids). Used by: unetpp, mednext, uniseg, 3D-TransUNet.
Training cases = <nifti>/Tr_ids.txt, test cases = <nifti>/Te_ids.txt (written by `npz_to_nifti.py --summary`).
Refuses to build when a training id is also a test id. Existing dataset folders are completed, never emptied.

usage: python build_nnunet_raw.py --format v2|v1 --nifti NIFTI_ROOT --raw RAW_ROOT [--id 901] [--name PanTS] [--limit_tr K --limit_te K]
"""
import argparse, json, os, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import labels as L  # noqa: E402

ASSETS = Path(__file__).resolve().parent.parent / 'assets' / 'official_nnunet'


def link(src, dst):
    if dst.is_symlink() or dst.exists():
        if dst.is_symlink() and os.readlink(dst) == str(src): return
        dst.unlink()
    os.symlink(src, dst)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--format', required=True, choices=['v1', 'v2']); ap.add_argument('--nifti', required=True); ap.add_argument('--raw', required=True)
    ap.add_argument('--id', type=int, default=901); ap.add_argument('--name', default='PanTS')
    ap.add_argument('--limit_tr', type=int, default=0); ap.add_argument('--limit_te', type=int, default=0)
    a = ap.parse_args()
    nif = Path(a.nifti)
    tr = [x for x in (nif / 'Tr_ids.txt').read_text().split() if x]; te = [x for x in (nif / 'Te_ids.txt').read_text().split() if x]
    assert not set(tr) & set(te), 'train/test overlap: %s' % sorted(set(tr) & set(te))[:5]
    if a.limit_tr or a.limit_te:                    # smoke only: half lesion cases, half lesion-free cases (first ids of each kind)
        def pick(split, ids, k):
            pos, neg = [], []
            for c in sorted(ids):
                (pos if json.loads((nif / split / c / 'receipt.json').read_text())['lesion_voxels'] > 0 else neg).append(c)
                if len(pos) >= k // 2 and len(neg) >= k - k // 2: break
            return sorted(pos[:k // 2] + neg[:k - k // 2])
        if a.limit_tr: tr = pick('Tr', tr, a.limit_tr)
        if a.limit_te: te = pick('Te', te, a.limit_te)
    if a.format == 'v2':
        d = Path(a.raw) / ('Dataset%03d_%s' % (a.id, a.name))
    else:
        d = Path(a.raw) / 'nnUNet_raw_data' / ('Task%03d_%s' % (a.id, a.name))
    for s in ('imagesTr', 'labelsTr', 'imagesTs', 'labelsTs'): (d / s).mkdir(parents=True, exist_ok=True)
    for split, ids, im, lb in (('Tr', tr, 'imagesTr', 'labelsTr'), ('Te', te, 'imagesTs', 'labelsTs')):
        for c in ids:
            link(nif / split / c / 'ct.nii.gz', d / im / (c + '_0000.nii.gz'))
            link(nif / split / c / 'label.nii.gz', d / lb / (c + '.nii.gz'))
    if a.format == 'v2':
        dj = json.loads((ASSETS / 'dataset.json').read_text())
        assert {v for v in dj['labels'].values() if isinstance(v, int)} == set(L.OFFICIAL) - {17} | {0}
        dj.update(numTraining=len(tr), name=d.name, file_ending='.nii.gz')
    else:
        dj = dict(name=d.name, description='PanTS, converted from the npz cache (1 mm, HU restored)', tensorImageSize='3D',
                  reference='https://github.com/MrGiovanni/PanTS', licence='see PanTS', release='0', modality={'0': 'CT'},
                  labels={'0': 'background', **{str(i): n for i, n in sorted(L.OFFICIAL.items())}},
                  numTraining=len(tr), numTest=len(te),
                  training=[dict(image='./imagesTr/%s.nii.gz' % c, label='./labelsTr/%s.nii.gz' % c) for c in tr],
                  test=['./imagesTs/%s.nii.gz' % c for c in te])
    (d / 'dataset.json').write_text(json.dumps(dj, indent=1))
    (d / 'test_ids.txt').write_text('\n'.join(te) + '\n')
    print('BUILT', d, 'train', len(tr), 'test', len(te))


if __name__ == '__main__':
    main()
