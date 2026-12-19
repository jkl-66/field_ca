"""Fine-tune SuPreM on the 28 overlapping PanTS foreground regions."""

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F
from monai.utils import set_determinism

from dataset import dataloader
from labels import OFFICIAL, PANCREAS_REGION
from model.SwinUNETR import SwinUNETR


CLASSES = tuple(sorted(OFFICIAL))
ROI = (96, 96, 96)
EPOCHS = 100
WARMUP = 5
LR = 5e-4


def region_target(labels):
    pancreas = torch.zeros_like(labels, dtype=torch.bool)
    for value in PANCREAS_REGION:
        pancreas |= labels == value
    return torch.stack([pancreas if value == 17 else labels == value for value in CLASSES], dim=1)


def region_loss(logits, labels):
    target = region_target(labels[:, 0]).float()
    logits = logits.float()
    probs = logits.sigmoid()
    axes = (0, 2, 3, 4)
    overlap = (probs * target).sum(axes)
    size = probs.sum(axes) + target.sum(axes)
    return F.binary_cross_entropy_with_logits(logits, target) + 1 - ((2 * overlap + 1e-5) / (size + 1e-5)).mean()


def load_shared(bench):
    m = json.loads((bench / '3labels/cases15/pants28/manifest.json').read_text())
    ids = Path(m['train_ids'])
    raw = ids.read_bytes()
    if (len(set(raw.split())) != 9000 or len(raw.split()) != 9000
            or hashlib.sha256(raw).hexdigest() != m['ids_sha256']
            or tuple(m['class_order']) != CLASSES or tuple(m['pancreas_region']) != PANCREAS_REGION
            or m['spacing_mm'] != [1.5] * 3 or m['orientation'] != 'RAS'):
        raise ValueError('Unexpected shared data or region manifest')
    return m, ids


def training_loader(m, ids, workers):
    label_root = Path(m['label_root'])

    class LoadRegions(dataloader.LoadImaged_totoalseg):
        def label_transfer(self, lbl_dir, map_type, shape):
            cid = Path(lbl_dir).parent.name
            label, meta = self._loader(str(label_root / f'{cid}.nii.gz'))
            if label.shape != shape:
                raise ValueError(f'CT/label shape mismatch: {cid}')
            return label, meta

    class PancreasCrop(dataloader.RandCropByPosNegLabeld):
        def __init__(self, keys, label_key, **kwargs):
            super().__init__(keys, '_sampling', **kwargs)

        def __call__(self, data):
            data = dict(data)
            data['_sampling'] = np.isin(data['label'], PANCREAS_REGION)
            patches = super().__call__(data)
            for patch in patches:
                patch.pop('_sampling', None)
            return patches

    # Keep SuPreM's HU window, augmentation, patch geometry and pancreas sampling.
    dataloader.LoadImaged_totoalseg = LoadRegions
    dataloader.RandCropByPosNegLabeld = PancreasCrop
    args = SimpleNamespace(stage='train', map_type='jhh', dataset_list=[ids.stem], data_txt_path=str(ids.parent),
                           dataset_path=m['ct_root'], a_min=-100, a_max=200, b_min=0, b_max=1,
                           roi_x=ROI[0], roi_y=ROI[1], roi_z=ROI[2], num_samples=2, batch_size=2,
                           num_workers=workers, cache_dataset=True, cache_rate=(m['cache_cases'] + .01) / 9000,
                           dist=False)
    loader, _ = dataloader.get_loader(args)
    if len(loader) != 4500:
        raise ValueError(f'Expected 4,500 batches per epoch, got {len(loader)}')
    return loader


def pretrained_model(bench):
    model = SwinUNETR(img_size=ROI, in_channels=1, out_channels=len(CLASSES), feature_size=48,
                     drop_rate=0., attn_drop_rate=0., dropout_path_rate=0., use_checkpoint=False)
    state = torch.load(bench / 'weights/supervised_suprem_swinunetr_2100.pth',
                       map_location='cpu', weights_only=True)['net']
    target = model.state_dict()
    weights = {}
    for key, value in state.items():
        parts = key.split('.')
        if len(parts) >= 3 and parts[1] == 'backbone':
            name = '.'.join(parts[2:])
            if name in target and not name.startswith('out.') and target[name].shape == value.shape:
                weights[name] = value
    missing, _ = model.load_state_dict(weights, strict=False)
    if set(missing) != {name for name in target if name.startswith('out.')}:
        raise ValueError(f'Unexpected missing pretrained tensors: {missing}')
    print(f'Loaded {len(weights)} SuPreM tensors; initialized new 28-channel output head')
    return model


def save(path, value):
    tmp = path.with_suffix('.tmp')
    torch.save(value, tmp)
    tmp.replace(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bench', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--workers', type=int, default=14)
    ap.add_argument('--check', action='store_true')
    a = ap.parse_args()
    torch.set_num_threads(1)
    set_determinism(seed=317)
    torch.multiprocessing.set_sharing_strategy('file_system')
    m, ids = load_shared(a.bench)
    model = pretrained_model(a.bench)
    if a.check:
        assert tuple(torch.where(region_target(torch.arange(29).reshape(1, 29, 1, 1))[0, 16, :, 0, 0])[0].tolist()) == PANCREAS_REGION
        print('Shared manifest, anatomy mapping and pretrained weights checked')
        return

    a.out.mkdir(parents=True, exist_ok=True)
    latest = a.out / 'model.pth'
    model.cuda().train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-5)
    start = 1
    if latest.exists():
        c = torch.load(latest, map_location='cpu', weights_only=True)
        if tuple(c['class_order']) != CLASSES or tuple(c['pancreas_region']) != PANCREAS_REGION or c['ids_sha256'] != m['ids_sha256']:
            raise ValueError('Checkpoint does not match the region/data configuration')
        model.load_state_dict(c['net'])
        optimizer.load_state_dict(c['optimizer'])
        start = c['epoch'] + 1
        del c
        print(f'Resuming at epoch {start}')
    if start > EPOCHS:
        return
    print(f'{m["cases"]} cases; RAM cache {m["cache_cases"]} cases; target {EPOCHS} full epochs')
    loader = training_loader(m, ids, a.workers)
    for epoch in range(start, EPOCHS + 1):
        lr = LR * (epoch / WARMUP if epoch <= WARMUP else (1 - (epoch - WARMUP - 1) / (EPOCHS - WARMUP)) ** .9)
        for group in optimizer.param_groups:
            group['lr'] = lr
        total = torch.zeros((), device='cuda')
        for step, batch in enumerate(loader, 1):
            x, y = batch['image'].cuda(), batch['label'].cuda()
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                logits = model(x)
            loss = region_loss(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 12, error_if_nonfinite=True)
            optimizer.step()
            total += loss.detach()
            if step % 100 == 0 or step == len(loader):
                print(f'Epoch={epoch}/{EPOCHS} step={step}/{len(loader)} loss={float(total / step):.6f} lr={lr:.6g}')
        checkpoint = dict(net=model.state_dict(), optimizer=optimizer.state_dict(), epoch=epoch,
                          class_order=CLASSES, pancreas_region=PANCREAS_REGION, ids_sha256=m['ids_sha256'])
        save(latest, checkpoint)
        if epoch % 25 == 0:
            save(a.out / f'checkpoint_epoch_{epoch}.pth', checkpoint)


if __name__ == '__main__':
    main()