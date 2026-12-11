"""Random part of the training pipeline, with the operations and probabilities of the original dataloaders (SuPreM
target_applications/totalsegmentator/dataset/dataloader.py and CLIP-Driven-Universal-Model/dataset/dataloader.py):
ScaleIntensityRange to [0, 1] with clipping, CropForeground, SpatialPad, RandCropByPosNegLabel (pos 2 : neg 1), RandRotate90
(p 0.10), RandShiftIntensity (0.10, p 0.20)."""
import hashlib, os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from preprocess import WINDOW_MIN

CACHE = Path(os.environ['PB_WORK']) / 'cache15'


def split(n_val=40):
    """Training cases and a fixed validation subset of the official TRAINING set (first n_val ids by sha256; at most a tenth)."""
    ids = sorted((Path(os.environ['PB_NIFTI']) / 'Tr_ids.txt').read_text().split(), key=lambda c: hashlib.sha256(c.encode()).hexdigest())
    n = max(1, min(n_val, len(ids) // 10)); return ids[n:], ids[:n]


class Volume:
    def __init__(self, cid, window):
        self.img = np.load(str(CACHE / (cid + '_img.npy')), mmap_mode='r'); self.seg = np.load(str(CACHE / (cid + '_seg.npy')), mmap_mode='r')
        z = np.load(str(CACHE / (cid + '_idx.npz'))); self.lo, self.hi = window
        self.fg = z['fg']; self.bg = z['bg'][z['bg_hu'] > self.lo]; self.box = z['box'][WINDOW_MIN.index(self.lo)]

    def scale(self, a): return np.clip((np.asarray(a, np.float32) - self.lo) / (self.hi - self.lo), 0, 1)

    def crop(self, size, rng):
        pts = self.fg if (rng.random() < 2 / 3 and len(self.fg)) or not len(self.bg) else self.bg
        c = pts[rng.integers(len(pts))] if len(pts) else self.box.mean(1).astype(int)
        x = np.zeros(size, np.float32); y = np.zeros(size, np.uint8); src, dst = [], []
        for i, n in enumerate(size):
            a, b = (int(v) for v in self.box[i])                       # foreground box of this axis; shorter boxes are padded
            s = min(max(int(c[i]) - n // 2, a), b - n) if b - a >= n else a - (n - (b - a)) // 2
            l, h = max(s, a), min(s + n, b); src.append(slice(l, h)); dst.append(slice(l - s, h - s))
        x[tuple(dst)] = self.scale(self.img[tuple(src)]); y[tuple(dst)] = self.seg[tuple(src)]
        return x, y


class Crops(Dataset):
    """One item = `num_samples` random crops of one volume."""
    def __init__(self, ids, window, size, num_samples=1, augment=True, fixed=False):
        self.ids, self.window, self.size, self.k, self.augment, self.fixed = ids, window, size, num_samples, augment, fixed

    def __len__(self): return len(self.ids)

    def __getitem__(self, i):
        rng = np.random.default_rng(i if self.fixed else torch.randint(2 ** 62, (1,)).item())
        v = Volume(self.ids[i], self.window); X, Y = [], []
        for _ in range(self.k):
            x, y = v.crop(self.size, rng)
            if self.augment:
                if rng.random() < 0.10: k = int(rng.integers(1, 4)); x, y = np.rot90(x, k, (0, 1)), np.rot90(y, k, (0, 1))
                if rng.random() < 0.20: x = x + np.float32(rng.uniform(-0.10, 0.10))
            X.append(torch.from_numpy(np.ascontiguousarray(x))[None]); Y.append(torch.from_numpy(np.ascontiguousarray(y))[None])
        return torch.stack(X), torch.stack(Y)


def whole(cid, window):
    """Foreground-cropped whole volume for validation."""
    v = Volume(cid, window); s = tuple(slice(int(a), int(b)) for a, b in v.box)
    return torch.from_numpy(v.scale(v.img[s]))[None, None], torch.from_numpy(np.array(v.seg[s]))
