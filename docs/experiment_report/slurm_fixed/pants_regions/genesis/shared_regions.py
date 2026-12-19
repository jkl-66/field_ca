"""Publish the reusable PanTS 1.5 mm label cache or train with it."""

import hashlib
import json
import math
import os
import sys
from pathlib import Path

import nibabel as nib

from labels import OFFICIAL, PANCREAS_REGION


BENCH = Path('/groups/bodymaps/hjin37/repro_fieldca/pants_benchmark')
WORK = BENCH.parent / 'models/genesis/work/28regions'
SHARED = BENCH / '3labels/cases15/pants28'
CT = BENCH / '3labels/cases15/suprem'
TRAIN_IDS = BENCH / '3labels/cases15/suprem_PanTS.txt'
CLASSES = tuple(sorted(OFFICIAL))


def manifest():
    raw_ids = TRAIN_IDS.read_bytes()
    ids = raw_ids.decode().split()
    if len(ids) != 9000 or len(set(ids)) != len(ids):
        raise ValueError('Expected the original 9,000 unique training IDs')
    label_dir = WORK / 'labels15'
    for cid in ids:
        if not (label_dir / f'{cid}.nii.gz').is_file() or not (CT / cid / 'ct.nii.gz').is_file():
            raise FileNotFoundError(f'Missing preprocessed inputs for {cid}')

    # MONAI caches image and label as float32. Leave room for transforms,
    # worker processes, framework memory and batch collation.
    budget = 64 * 2**30
    used = 0
    count = 0
    for cid in ids[:len(ids) // 10]:
        shape = nib.load(CT / cid / 'ct.nii.gz').shape
        used += 2 * 4 * math.prod(shape)
        if used > budget:
            break
        count += 1
    if count <= len(ids) * .005:
        raise RuntimeError(f'Unexpectedly small cache capacity: {count} cases')

    SHARED.mkdir(parents=True, exist_ok=True)
    target = SHARED / 'labels15'
    if not target.is_symlink() and not target.exists():
        target.symlink_to(label_dir, target_is_directory=True)
    if target.resolve() != label_dir.resolve():
        raise RuntimeError(f'Unexpected shared label path: {target}')
    record = dict(cases=len(ids), train_ids=str(TRAIN_IDS), ids_sha256=hashlib.sha256(raw_ids).hexdigest(),
                  ct_root=str(CT), label_root=str(target), spacing_mm=[1.5] * 3, orientation='RAS',
                  class_order=CLASSES, pancreas_region=PANCREAS_REGION, interpolation='nearest',
                  cache_cases=count, cache_rate=count / len(ids))
    tmp = SHARED / f'.manifest-{os.getpid()}.json'
    tmp.write_text(json.dumps(record, indent=2) + '\n')
    tmp.replace(SHARED / 'manifest.json')
    print(f'Published {len(ids)} cases; RAM cache: {count} cases ({count / len(ids):.2%})')


def run_training():
    import numpy as np
    import torch
    from torch.nn import functional as F

    import train as original
    from dataset import dataloader

    record = json.loads((SHARED / 'manifest.json').read_text())
    if (record['ids_sha256'] != hashlib.sha256(TRAIN_IDS.read_bytes()).hexdigest()
            or tuple(record['class_order']) != CLASSES
            or tuple(record['pancreas_region']) != PANCREAS_REGION):
        raise ValueError('Shared PanTS manifest does not match the training configuration')

    class LoadRegions(dataloader.LoadImaged_totoalseg):
        def label_transfer(self, lbl_dir, map_type, shape):
            cid = Path(lbl_dir).parent.name
            label, metadata = self._loader(str(Path(record['label_root']) / f'{cid}.nii.gz'))
            if label.shape != shape:
                raise ValueError(f'Cached label and CT do not align for {cid}')
            return label, metadata

    class PancreasCrop(dataloader.RandCropByPosNegLabeld):
        def __call__(self, data):
            # Keep the original three-class foreground sampling; crop all
            # 28 labels with the same coordinates selected from that mask.
            data = dict(data)
            data['_pancreas_sampling'] = np.isin(data['label'], PANCREAS_REGION)
            patches = super().__call__(data)
            for patch in patches:
                patch.pop('_pancreas_sampling', None)
            return patches

        def __init__(self, keys, label_key, **kwargs):
            super().__init__(keys, '_pancreas_sampling', **kwargs)

    def region_loss(logits, labels):
        labels = labels[:, 0]
        pancreas = torch.zeros_like(labels, dtype=torch.bool)
        for cid in PANCREAS_REGION:
            pancreas |= labels == cid
        target = torch.stack([pancreas if c == 17 else labels == c for c in CLASSES], dim=1).float()
        prob = logits.sigmoid()
        axes = (0, 2, 3, 4)
        intersection = (prob * target).sum(axes)
        size = prob.sum(axes) + target.sum(axes)
        return F.binary_cross_entropy_with_logits(logits, target) + 1 - ((2 * intersection + 1e-5) / (size + 1e-5)).mean()

    dataloader.LoadImaged_totoalseg = LoadRegions
    dataloader.RandCropByPosNegLabeld = PancreasCrop
    original.loss_function = region_loss

    out = WORK / 'original_trainer'
    out.mkdir(parents=True, exist_ok=True)
    os.chdir(out)
    latest = Path('Genesis_PanTS28/model.pth')
    resume = ['--resume', str(latest)] if latest.is_file() else []
    # Add a fraction of a case to avoid truncation due to floating-point rounding.
    cache_rate = (record['cache_cases'] + .01) / record['cases']
    sys.argv[1:] = [
        '--dist', '--local_rank', '0', '--model_backbone', 'unet',
        '--pretrain', str(BENCH / 'weights/Genesis_Chest_CT_for_suprem.pth'),
        '--num_class', str(len(CLASSES)), '--dataset_path', str(CT),
        '--data_txt_path', str(TRAIN_IDS.parent), '--dataset_list', 'suprem_PanTS',
        '--log_checkpoint_savepath', '.', '--log_name', 'Genesis_PanTS28',
        '--lr', '1e-3', '--batch_size', '2', '--num_samples', '2',
        '--a_min', '-1000', '--a_max', '1000', '--roi_x', '128', '--roi_y', '128', '--roi_z', '64',
        '--max_epoch', '200', '--num_workers', '14', '--cache_dataset', '--cache_rate', str(cache_rate),
        '--stage', 'train', *resume,
    ]
    original.main()


if __name__ == '__main__':
    if sys.argv[1:] == ['publish']:
        manifest()
    elif sys.argv[1:] == ['train']:
        run_training()
    else:
        raise SystemExit('Pass publish or train')