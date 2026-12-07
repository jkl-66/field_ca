"""Automatic staging of the AbdomenAtlas/PanTS NPZ cache into nnU-Net NIfTI files.

This module is intentionally independent of GPU memory: it performs one-time CPU staging.
The source NPZ files are never modified.
"""
from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

import numpy as np
import SimpleITK as sitk


def load_npz(path: Path) -> np.ndarray:
    with np.load(str(path), allow_pickle=True) as z:
        key = "arr_0" if "arr_0" in z.files else z.files[0]
        return z[key]


def volume3d(a: np.ndarray) -> np.ndarray:
    if a.ndim == 3:
        return a
    if a.ndim == 4:
        if a.shape[0] == 1:
            return a[0]
        if a.shape[-1] == 1:
            return a[..., 0]
        return a[0]
    a = np.squeeze(a)
    if a.ndim != 3:
        raise ValueError("Cannot interpret array shape %s as a 3D volume" % (a.shape,))
    return a


def ensure_channel_first(a: np.ndarray) -> np.ndarray:
    if a.ndim != 4:
        raise ValueError("Expected 4D mask, got %s" % (a.shape,))
    if a.shape[0] in (27, 42):
        return a
    if a.shape[-1] in (27, 42):
        return np.moveaxis(a, -1, 0)
    return a


def write_nifti(a: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = sitk.GetImageFromArray(np.asarray(a))
    img.SetSpacing((1.0, 1.0, 1.0))
    sitk.WriteImage(img, str(path))


def combined_from_channels(ch: np.ndarray) -> np.ndarray:
    """Create the repository's 28-class lesion map for PanTS staging.

    AbdomenAtlas PanTS masks are 42-channel. Channels 15-18 are the pancreas group,
    while the pancreatic-lesion channel is 19 in the documented alphabetic 27-name subset.
    This helper is a fallback for the NPZ cache and remains deterministic.
    """
    out = np.zeros(ch.shape[1:], dtype=np.uint16)
    if ch.shape[0] >= 42:
        out[ch[2] > 0] = 3
        out[ch[25] > 0] = 17
        out[ch[26] > 0] = 18
        out[ch[27] > 0] = 19
        out[ch[28] > 0] = 20
        out[ch[34] > 0] = 26
        out[ch[36] > 0] = 27
        out[ch[37] > 0] = 28
    return out


def convert_case(src: Path, case_id: str, image_out: Path, label_out: Path) -> bool:
    ct_npz = src / (case_id + ".npz")
    gt_npz = src / (case_id + "_gt.npz")
    if not ct_npz.exists() or not gt_npz.exists():
        return False
    ct = volume3d(load_npz(ct_npz)).astype(np.float32)
    gt = ensure_channel_first(load_npz(gt_npz))
    if ct.shape != gt.shape[1:]:
        raise ValueError("Shape mismatch for %s: CT %s, mask %s" % (case_id, ct.shape, gt.shape))
    write_nifti(ct, image_out / case_id / "ct.nii.gz")
    write_nifti(combined_from_channels(gt).astype(np.uint16), label_out / case_id / "combined_labels.nii.gz")
    return True


def train_ids(csv_path: Path) -> list[str]:
    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        return [str(r["BDMAP ID"]).strip() for r in csv.DictReader(f) if r.get("BDMAP ID")]


def stage(src: Path, train_csv: Path, out: Path, split: str = "train", workers: int = 1, overwrite: bool = False) -> tuple[int, Path, Path]:
    suffix = "Te" if split == "test" else "Tr"
    image_out = out / ("Image" + suffix)
    label_out = out / ("Label" + suffix)
    ids = train_ids(train_csv)
    pending = ids if overwrite else [cid for cid in ids
               if not (image_out / cid / "ct.nii.gz").exists()
               or not (label_out / cid / "combined_labels.nii.gz").exists()]
    converted = 0
    if pending and workers > 1:
        from concurrent.futures import ProcessPoolExecutor, as_completed
        with ProcessPoolExecutor(max_workers=workers) as ex:
            fs = {ex.submit(convert_case, src, cid, image_out, label_out): cid for cid in pending}
            for f in as_completed(fs):
                try:
                    converted += int(f.result())
                except Exception as exc:
                    print("[WARN] %s: %s" % (fs[f], exc), flush=True)
    else:
        for cid in pending:
            try:
                converted += int(convert_case(src, cid, image_out, label_out))
            except Exception as exc:
                print("[WARN] %s: %s" % (cid, exc), flush=True)
    return converted, image_out, label_out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=["train", "stage"])
    ap.add_argument("--src", required=True)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", choices=["train", "test", "all"], default="train")
    ap.add_argument("--case_id")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    if a.case_id:
        out = Path(a.out)
        suffix = "Te" if a.split == "test" else "Tr"
        ok = convert_case(Path(a.src), a.case_id, out / ("Image" + suffix), out / ("Label" + suffix))
        print("STAGED", a.case_id, ok)
        raise SystemExit(0 if ok else 1)
    if a.split == "all":
        train_n, ti, tl = stage(Path(a.src), Path(a.csv), Path(a.out), split="train", workers=a.workers, overwrite=a.overwrite)
        test_csv = Path(a.csv).parent / "PanTS_test.csv"
        test_n, ei, el = stage(Path(a.src), test_csv, Path(a.out), split="test", workers=a.workers, overwrite=a.overwrite)
        marker = Path(a.out) / ".complete"
        missing_train = sum(not (ti/c/"ct.nii.gz").exists() or not (tl/c/"combined_labels.nii.gz").exists()
                            for c in train_ids(Path(a.csv)))
        missing_test = sum(not (ei/c/"ct.nii.gz").exists() or not (el/c/"combined_labels.nii.gz").exists()
                           for c in train_ids(test_csv))
        if missing_train or missing_test:
            marker.unlink(missing_ok=True)
        else:
            marker.write_text("train=%d test=%d missing_train=0 missing_test=0\n" %
                              (len(train_ids(Path(a.csv))), len(train_ids(test_csv))))
        print("STAGED_TRAIN", train_n, ti, tl)
        print("STAGED_TEST", test_n, ei, el)
        raise SystemExit(0)
    n, image_out, label_out = stage(Path(a.src), Path(a.csv), Path(a.out), split=a.split, workers=a.workers, overwrite=a.overwrite)
    print("STAGED", n, "cases")
    print("IMAGES", image_out)
    print("LABELS", label_out)


if __name__ == "__main__":
    main()
