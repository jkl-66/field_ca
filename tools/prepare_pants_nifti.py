#!/usr/bin/env python3
"""Rebuild PanTS test/train ct.nii.gz folders from the normalized AbdomenAtlas NPZ CT cache.

This wrapper is intended for R-Super-style inference layout:
  output/ImageTr|ImageTe/<BDMAP_ID>/ct.nii.gz

Important: source .npz CT arrays are already normalized by the upstream AbdomenAtlas
preprocessing pipeline. They are not raw HU. The generated NIfTI files preserve the
normalized NPZ values; NIfTI inference will apply R-Super preprocessing according to
predict_abdomenatlas.py. Affine/direction metadata is unavailable in the NPZ cache,
so this staging operation writes identity direction plus 1 mm spacing as a container.
"""
from __future__ import annotations

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import SimpleITK as sitk


def load_volume(path: Path) -> np.ndarray:
    with np.load(str(path), allow_pickle=True) as z:
        key = "arr_0" if "arr_0" in z.files else z.files[0]
        a = z[key]
    if a.ndim == 4:
        if a.shape[0] == 1:
            a = a[0]
        elif a.shape[-1] == 1:
            a = a[..., 0]
        else:
            a = a[0]
    a = np.squeeze(a)
    if a.ndim != 3:
        raise ValueError("Cannot interpret CT shape %s as Z,Y,X" % (a.shape,))
    return np.asarray(a, dtype=np.float32)


def write_case(src: Path, case_id: str, out_root: Path) -> tuple[str, bool]:
    ct_npz = src / (case_id + ".npz")
    if not ct_npz.exists():
        return case_id, False
    out = out_root / case_id / "ct.nii.gz"
    out.parent.mkdir(parents=True, exist_ok=True)
    volume = load_volume(ct_npz)
    img = sitk.GetImageFromArray(volume)
    img.SetSpacing((1.0, 1.0, 1.0))
    img.SetOrigin((0.0, 0.0, 0.0))
    img.SetDirection((1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0))
    sitk.WriteImage(img, str(out))
    return case_id, True


def read_ids(csv_path: Path) -> list[str]:
    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        id_col = "BDMAP ID" if "BDMAP ID" in (reader.fieldnames or []) else "PanTS ID"
        return [str(r[id_col]).strip() for r in reader if r.get(id_col)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", required=True)
    ap.add_argument("--train_csv", required=True)
    ap.add_argument("--test_csv", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    src = Path(a.src)
    out = Path(a.out)

    splits = (
        ("ImageTr", a.train_csv),
        ("ImageTe", a.test_csv),
    )
    total_ok = 0
    for split_name, csv_path in splits:
        ids = read_ids(Path(csv_path))
        if a.limit:
            ids = ids[:a.limit]
        out_root = out / split_name
        ok = 0
        with ProcessPoolExecutor(max_workers=a.workers) as ex:
            fs = [ex.submit(write_case, src, cid, out_root) for cid in ids]
            for f in as_completed(fs):
                cid, success = f.result()
                if success:
                    ok += 1
                else:
                    print("[missing]", cid, flush=True)
        total_ok += ok
        print("STAGED", split_name, ok, "of", len(ids), flush=True)

    print("STAGED_TOTAL", total_ok, flush=True)


if __name__ == "__main__":
    main()
