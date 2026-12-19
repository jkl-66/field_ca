#!/usr/bin/env python3
"""Build nnU-Net raw dataset folders from the prepared cases (data/prepare.py). Images are linked, not copied.

  --format v2   <raw>/Dataset901_PanTS/                  (nnunet, lhunet)
  --format v1   <raw>/nnUNet_raw_data/Task901_PanTS/     (unetpp, mednext, uniseg, transunet3d)
  --labels pancreas_lesion   0 background, 1 pancreas, 2 pancreatic lesion (tumour). Used by every model except nnunet.
  --labels official          v2 only: the OFFICIAL PanTS nnU-Net dataset.json (28 ids, 'pancreas' as the region [17,18,19,20,21,28]),
                             for the official nnU-Net recipe.
Training cases = <nifti>/Tr_ids.txt, test cases = <nifti>/Te_ids.txt (written by prepare.py).
Refuses to build when a training id is also a test id. Existing dataset folders are completed, never emptied.

usage: python build_nnunet_raw.py --format v2|v1 --labels pancreas_lesion|official --nifti NIFTI_ROOT --raw RAW_ROOT
"""
import argparse, json, os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import labels as L  # noqa: E402

ASSETS = Path(__file__).resolve().parent.parent / 'assets' / 'official_nnunet'


def link(src, dst):
    if dst.is_symlink() or dst.exists():
        if dst.is_symlink() and os.readlink(dst) == str(src): return
        dst.unlink()
    os.symlink(src, dst)


def relabel(task):
    import SimpleITK as sitk
    src, dst = task
    if dst.exists() and not dst.is_symlink(): return
    img = sitk.ReadImage(str(src)); out = sitk.GetImageFromArray(L.pancreas_lesion(sitk.GetArrayFromImage(img))); out.CopyInformation(img)
    tmp = dst.parent.parent / ('tmp_%d_%s' % (os.getpid(), dst.name)); sitk.WriteImage(out, str(tmp), True); os.replace(str(tmp), str(dst))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--format', required=True, choices=['v1', 'v2']); ap.add_argument('--nifti', required=True); ap.add_argument('--raw', required=True)
    ap.add_argument('--id', type=int, default=901); ap.add_argument('--name', default='PanTS')
    ap.add_argument('--labels', required=True, choices=['pancreas_lesion', 'official'])
    a = ap.parse_args(); few = a.labels == 'pancreas_lesion'
    nif = Path(a.nifti)
    tr = [x for x in (nif / 'Tr_ids.txt').read_text().split() if x]; te = [x for x in (nif / 'Te_ids.txt').read_text().split() if x]
    assert not set(tr) & set(te), 'train/test overlap: %s' % sorted(set(tr) & set(te))[:5]
    if a.format == 'v2':
        d = Path(a.raw) / ('Dataset%03d_%s' % (a.id, a.name))
    else:
        d = Path(a.raw) / 'nnUNet_raw_data' / ('Task%03d_%s' % (a.id, a.name))
    for s in ('imagesTr', 'labelsTr', 'imagesTs', 'labelsTs'): (d / s).mkdir(parents=True, exist_ok=True)
    for split, ids, im, lb in (('Tr', tr, 'imagesTr', 'labelsTr'), ('Te', te, 'imagesTs', 'labelsTs')):
        for c in ids:
            link(nif / split / c / 'ct.nii.gz', d / im / (c + '_0000.nii.gz'))
            if not few: link(nif / split / c / 'label.nii.gz', d / lb / (c + '.nii.gz'))
    if few:
        with ProcessPoolExecutor(int(os.environ.get('PB_CPUS', 8))) as ex:
            list(ex.map(relabel, [(nif / s / c / 'label.nii.gz', d / lb / (c + '.nii.gz')) for s, ids, lb in
                                  (('Tr', tr, 'labelsTr'), ('Te', te, 'labelsTs')) for c in ids], chunksize=4))
    if a.format == 'v2':
        dj = json.loads((ASSETS / 'dataset.json').read_text())
        assert {v for v in dj['labels'].values() if isinstance(v, int)} == set(L.OFFICIAL) - {17} | {0}
        dj.update(numTraining=len(tr), name=d.name, file_ending='.nii.gz')
        if few: dj['labels'] = {'background': 0, 'pancreas': 1, 'pancreatic_lesion': 2}; dj.pop('regions_class_order')
    else:
        dj = dict(name=d.name, description='PanTS (PanTSMini)', tensorImageSize='3D',
                  reference='https://github.com/MrGiovanni/PanTS', licence='see PanTS', release='0', modality={'0': 'CT'},
                  labels=({'0': 'background', '1': 'pancreas', '2': 'pancreatic_lesion'} if few
                      else {'0': 'background', **{str(k): v for k, v in L.OFFICIAL.items()}}),
                  numTraining=len(tr), numTest=len(te),
                  training=[dict(image='./imagesTr/%s.nii.gz' % c, label='./labelsTr/%s.nii.gz' % c) for c in tr],
                  test=['./imagesTs/%s.nii.gz' % c for c in te])
    (d / 'dataset.json').write_text(json.dumps(dj, indent=1))
    (d / 'test_ids.txt').write_text('\n'.join(te) + '\n')
    print('BUILT', d, 'train', len(tr), 'test', len(te))


if __name__ == '__main__':
    main()
