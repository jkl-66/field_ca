"""Models Genesis with PanTS's 28 overlapping foreground regions."""

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from monai.data import DataLoader, Dataset, list_data_collate
from monai.transforms import (
    AddChanneld, Compose, LoadImaged, Orientationd, RandCropByPosNegLabeld,
    RandFlipd, RandGaussianNoised, RandGaussianSmoothd, RandRotate90d,
    RandShiftIntensityd, ScaleIntensityRanged, Spacingd, SpatialPadd, ToTensord,
)
from monai.utils import set_determinism
from torch.nn import functional as F

from labels import OFFICIAL, PANCREAS_REGION
from model.unet3d import UNet3D
from optimizers.lr_scheduler import LinearWarmupCosineAnnealingLR


CLASSES = tuple(sorted(OFFICIAL))
ROI = (128, 128, 64)
KEYS = ('image', 'label')


def region_target(labels):
    pancreas = torch.zeros_like(labels, dtype=torch.bool)
    for label in PANCREAS_REGION:
        pancreas |= labels == label
    return torch.stack([pancreas if c == 17 else labels == c for c in CLASSES], dim=1)


def region_loss(logits, labels):
    target = region_target(labels[:, 0]).float()
    logits = logits.float()
    prob = logits.sigmoid()
    axes = (0, 2, 3, 4)
    intersection = (prob * target).sum(axes)
    size = prob.sum(axes) + target.sum(axes)
    return F.binary_cross_entropy_with_logits(logits, target) + 1 - ((2 * intersection + 1e-5) / (size + 1e-5)).mean()


def case_paths(bench, work, cid):
    return (bench / 'nifti/Tr' / cid / 'label.nii.gz',
            bench / '3labels/cases15/suprem' / cid / 'ct.nii.gz',
            work / 'labels15' / f'{cid}.nii.gz')


def prepare_case(paths):
    native, ct_path, dst = paths
    if dst.exists():
        return
    keys = ('label',)
    trans = Compose([LoadImaged(keys, reader='NibabelReader'), AddChanneld(keys),
                     Orientationd(keys, axcodes='RAS'), Spacingd(keys, pixdim=(1.5,) * 3, mode='nearest')])
    y = np.asarray(trans({'label': str(native)})['label'])[0]
    if not np.all(np.isin(np.unique(y), (0, *CLASSES))):
        raise ValueError(f'Unexpected labels in {native}')
    ct = nib.load(ct_path)
    if ct.shape != y.shape or not np.allclose(nib.affines.voxel_sizes(ct.affine), 1.5):
        raise ValueError(f'Label and existing CT grid differ: {native}, {y.shape} vs {ct.shape}')
    tmp = dst.with_name(f'.{dst.name}.{os.getpid()}.nii.gz')
    nib.save(nib.Nifti1Image(y.astype(np.uint8), ct.affine), tmp)
    os.replace(tmp, dst)


def crop_sampling_mask(data):
    # Keep pancreatic foreground sampling comparable to the three-class run.
    # The full label map is cropped alongside it and supervises all 28 channels.
    data['sampling'] = np.isin(data['label'], PANCREAS_REGION).astype(np.uint8)
    return data


def train_transforms():
    return Compose([
        LoadImaged(KEYS, reader='NibabelReader'), AddChanneld(KEYS),
        ScaleIntensityRanged(('image',), -1000, 1000, 0, 1, clip=True),
        RandRotate90d(KEYS, prob=.8, max_k=3), RandFlipd(KEYS, prob=.4, spatial_axis=None),
        SpatialPadd(KEYS, spatial_size=ROI, mode='constant'), crop_sampling_mask,
        RandCropByPosNegLabeld(KEYS, 'sampling', ROI, pos=3, neg=1, num_samples=2,
                             image_key='image', image_threshold=0),
        # Drop the full-size sampling map before collating cropped patches.
        drop_sampling_mask,
        RandShiftIntensityd(('image',), offsets=.10, prob=.5),
        RandGaussianSmoothd(('image',), sigma_x=(.5, 1.15), sigma_y=(.5, 1.15), sigma_z=(.5, 1.15), prob=.2),
        RandGaussianNoised(('image',), mean=0, std=.01, prob=.2), ToTensord(KEYS),
    ])


def drop_sampling_mask(data):
    data.pop('sampling', None)
    return data


def check_targets():
    raw = torch.arange(29).reshape(1, 29, 1, 1)
    y = region_target(raw)[0, :, :, 0, 0]
    assert tuple(torch.where(y[16])[0].tolist()) == PANCREAS_REGION
    for cls in CLASSES:
        if cls != 17:
            assert tuple(torch.where(y[cls - 1])[0].tolist()) == (cls,)
    assert not y[:, 0].any() and y[16, 28] and y[27, 28]
    logits = torch.zeros((1, 28, 29, 1, 1), requires_grad=True)
    loss = region_loss(logits, raw.unsqueeze(1))
    loss.backward()
    assert torch.isfinite(logits.grad).all()
    print(f'Label check passed: {len(CLASSES)} foreground channels; pancreas union={PANCREAS_REGION}')


def initialize_model(bench):
    model = UNet3D(n_class=len(CLASSES))
    weights = torch.load(bench / 'weights/Genesis_Chest_CT_for_suprem.pth', map_location='cpu', weights_only=True)['net']
    weights = {k.removeprefix('module.backbone.'): v for k, v in weights.items()}
    missing, unexpected = model.load_state_dict(weights, strict=False)
    expected = {k for k in model.state_dict() if k.startswith('out_tr.')}
    assert set(missing) == expected and not unexpected, (missing, unexpected)
    print('Loaded Genesis pretrained backbone; initialized a new 28-channel head')
    return model


def save_checkpoint(path, payload):
    tmp = path.with_suffix('.tmp')
    torch.save(payload, tmp)
    os.replace(tmp, path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('stage', choices=('check', 'prepare', 'smoke', 'train'))
    p.add_argument('--bench', type=Path, required=True)
    p.add_argument('--work', type=Path, required=True)
    p.add_argument('--workers', type=int, default=8)
    a = p.parse_args()
    torch.set_num_threads(1)
    set_determinism(seed=317)
    ids = (a.bench / 'nifti/Tr_ids.txt').read_text().split()
    assert len(ids) == len(set(ids)) == 9000
    paths = [case_paths(a.bench, a.work, cid) for cid in ids]
    if a.stage == 'prepare':
        (a.work / 'labels15').mkdir(parents=True, exist_ok=True)
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            for i, _ in enumerate(pool.map(prepare_case, paths, chunksize=4), 1):
                if i % 200 == 0:
                    print(f'Labels ready: {i}/{len(paths)}')
        return

    check_targets()
    model = initialize_model(a.bench)
    if a.stage in {'check', 'smoke'}:
        paths = paths[:2]
        labels = a.work / 'smoke_labels15'
        labels.mkdir(parents=True, exist_ok=True)
        paths = [(native, ct, labels / mask.name) for native, ct, mask in paths]
        for path in paths:
            prepare_case(path)
    else:
        if not all(ct.is_file() and label.is_file() for _, ct, label in paths):
            raise RuntimeError('Missing prepared training CT or label')
    rows = [{'image': str(ct), 'label': str(label)} for _, ct, label in paths]
    dataset = Dataset(rows, transform=train_transforms())
    if a.stage == 'check':
        batch = list_data_collate(dataset[0])
        assert batch['image'].shape == batch['label'].shape == (2, 1, *ROI)
        print('Native-label resampling, aligned CT and real cropped batch verified on CPU')
        return

    smoke = a.stage == 'smoke'
    workers = 0 if smoke else a.workers
    loader = DataLoader(dataset, batch_size=2, shuffle=not smoke, num_workers=workers,
                        collate_fn=list_data_collate, pin_memory=True, persistent_workers=workers > 0)
    model.cuda().train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
    scheduler = LinearWarmupCosineAnnealingLR(optimizer, warmup_epochs=20, max_epochs=200)
    out = a.work / 'results'
    start = 0
    latest = out / 'model.pth'
    if not smoke:
        out.mkdir(parents=True, exist_ok=True)
        if latest.exists():
            c = torch.load(latest, map_location='cpu', weights_only=True)
            assert tuple(c['class_order']) == CLASSES and tuple(c['pancreas_region']) == PANCREAS_REGION
            model.load_state_dict(c['net'])
            optimizer.load_state_dict(c['optimizer'])
            scheduler.load_state_dict(c['scheduler'])
            start = c['epoch'] + 1
            del c
    for epoch in range(start, 1 if smoke else 201):
        running = torch.zeros((), device='cuda')
        for i, batch in enumerate(loader, 1):
            x = batch['image'].cuda(non_blocking=True)
            y = batch['label'].cuda(non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                logits = model(x)
            assert logits.shape[:2] == (x.shape[0], len(CLASSES))
            loss = region_loss(logits, y)
            loss.backward()
            optimizer.step()
            running += loss.detach()
            if smoke or i % 100 == 0 or i == len(loader):
                value = (running / i).item()
                if not np.isfinite(value):
                    raise FloatingPointError(f'Non-finite training loss at epoch {epoch}, step {i}')
                print(f'Epoch={epoch} step={i}/{len(loader)} mean_loss={value:.6f} lr={optimizer.param_groups[0]["lr"]:.6g}')
            if smoke:
                print(f'GPU smoke passed; peak allocated {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB')
                return
        scheduler.step()
        payload = {'net': model.state_dict(), 'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
                   'epoch': epoch, 'class_order': CLASSES, 'pancreas_region': PANCREAS_REGION}
        save_checkpoint(latest, payload)
        if epoch % 50 == 0:
            save_checkpoint(out / f'checkpoint_epoch_{epoch}.pth', payload)


if __name__ == '__main__':
    main()