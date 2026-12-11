#!/usr/bin/env python3
"""TransUNet on PanTS: network, augmentation and loss from Beckschen/TransUNet, training loop of its trainer.py: R50-ViT-B_16 with
ImageNet-21k weights, 224 x 224, batch 24, SGD 0.01 (momentum 0.9, wd 1e-4), poly 0.9 per iteration, 0.5 CE + 0.5 Dice, seed 1234.
Continues from latest.pth. Output: $PB_WORK/transunet/results/final.pth"""
import argparse, json, os, random, sys, time
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(os.environ['PB_THIRD']) / 'TransUNet'))
from datasets.dataset_synapse import RandomGenerator  # noqa: E402
from networks.vit_seg_modeling import CONFIGS, VisionTransformer  # noqa: E402
from utils import DiceLoss  # noqa: E402

ROOT = Path(os.environ['PB_WORK']) / 'transunet'; OUT = ROOT / 'results'; NC, SIZE, BATCH, LR, SEED = 29, 224, 24, 0.01, 1234


class Slices(Dataset):
    def __init__(self, total, done):
        n = json.loads((ROOT / 'slices.json').read_text()); allz = [(c, i) for c in sorted(n) for i in range(n[c])]
        rng = np.random.default_rng(SEED); order = []
        while len(order) < total: order += list(rng.permutation(len(allz)))                  # shuffled passes over all slices
        self.items = [allz[i] for i in order[done:total]]; self.aug = RandomGenerator([SIZE, SIZE])

    def __len__(self): return len(self.items)

    def __getitem__(self, i):
        c, z = self.items[i]
        with h5py.File(str(ROOT / 'slices' / (c + '.h5')), 'r') as h: x, y = h['image'][z].astype(np.float32) / 400.0, h['label'][z]
        s = self.aug({'image': x, 'label': y}); return s['image'], s['label']


def seed_worker(_): s = torch.initial_seed() % 2 ** 32; random.seed(s); np.random.seed(s)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--iterations', type=int, required=True); N = ap.parse_args().iterations
    OUT.mkdir(parents=True, exist_ok=True); final = OUT / 'final.pth'
    if final.exists(): print('TRAINING ALREADY FINISHED:', final); return
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    cfg = CONFIGS['R50-ViT-B_16']; cfg.n_classes = NC; cfg.n_skip = 3; cfg.patches.grid = (SIZE // 16, SIZE // 16)
    net = VisionTransformer(cfg, img_size=SIZE, num_classes=NC); net.load_from(weights=np.load(str(Path(os.environ['PB_WEIGHTS']) / 'R50+ViT-B_16.npz'))); net = net.cuda().train()
    opt = torch.optim.SGD(net.parameters(), lr=LR, momentum=0.9, weight_decay=0.0001); it = 0; ce = torch.nn.CrossEntropyLoss(); dice = DiceLoss(NC)
    if (OUT / 'latest.pth').exists():
        ck = torch.load(str(OUT / 'latest.pth'), map_location='cpu', weights_only=False); net.load_state_dict(ck['net']); opt.load_state_dict(ck['optimizer']); it = ck['iteration']
        torch.manual_seed(SEED + it); print('CONTINUED at iteration', it)
    dl = DataLoader(Slices(N * BATCH, it * BATCH), batch_size=BATCH, num_workers=max(2, int(os.environ.get('PB_CPUS', 8)) - 2), pin_memory=True, worker_init_fn=seed_worker)
    print('TransUNet: %d iterations, batch %d, lr %g' % (N, BATCH, LR), flush=True); t0 = time.time(); run = []

    def save(p): torch.save(dict(net=net.state_dict(), optimizer=opt.state_dict(), iteration=it), str(p) + '.tmp'); os.replace(str(p) + '.tmp', str(p))
    for x, y in dl:
        x, y = x.cuda(non_blocking=True), y.cuda(non_blocking=True); o = net(x)
        loss = 0.5 * ce(o, y.long()) + 0.5 * dice(o, y, softmax=True); opt.zero_grad(); loss.backward(); opt.step()
        for g in opt.param_groups: g['lr'] = LR * (1.0 - it / N) ** 0.9
        it += 1; run.append(float(loss))
        if not np.isfinite(run[-1]): raise SystemExit('loss is not finite at iteration %d' % it)
        if it % 100 == 0: print('iteration %d / %d  loss %.4f  %.2f s/iteration' % (it, N, np.mean(run), (time.time() - t0) / len(run)), flush=True); t0 = time.time(); run = []
        if it % 1000 == 0: save(OUT / 'latest.pth')
    save(final); print('TRAINING FINISHED: %s (peak GPU memory %.1f GB)' % (final, torch.cuda.max_memory_reserved() / 2 ** 30))


if __name__ == '__main__':
    main()
