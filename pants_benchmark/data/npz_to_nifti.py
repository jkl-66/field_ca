#!/usr/bin/env python3
"""Step D1. Convert the npz cache to NIfTI: HU image + single-label map with the official PanTS ids.

For every id of the CSV that has <ID>.npz and <ID>_gt.npz:
  <out>/<split>/<ID>/ct.nii.gz      int16 HU in [-991, 500], 1 mm isotropic, array order Z, Y, X = npz, direction
                                    diag(-1, -1, -1) = the 'RAI' orientation of the cache (see common.atomic_write_image)
  <out>/<split>/<ID>/label.nii.gz   uint8, official ids 0..28 (labels.py: lesion written last, id 28)
  <out>/<split>/<ID>/receipt.json   clip statistics, removed padding, voxels per label, lesion voxels
A case whose HU cannot be restored (a clip bound was not hit) is NOT written; it gets receipt.json with status FAILED and
is listed in the summary. Existing complete cases are skipped (safe to re-run; use --overwrite to redo).
Run inspect_npz.py first; this script refuses to start without a PASS report unless --force is given.

usage:
  python npz_to_nifti.py --npz_dir DIR --csv CSV --split Tr|Te --out NIFTI_ROOT --report REPORT_DIR [--workers 16]
                         [--shard I/N] [--limit K]
  python npz_to_nifti.py --summary --csv CSV --split Tr|Te --out NIFTI_ROOT      # writes <out>/<split>_SUMMARY.json + ids
"""
import argparse, json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import labels as L  # noqa: E402


def convert(task):
    npz_dir, cid, out_dir, names, overwrite = task
    d = Path(out_dir) / cid
    rec = d / 'receipt.json'
    if rec.exists() and not overwrite:
        try:
            r = json.loads(rec.read_text())
            if r.get('status') == 'OK' and (d / 'ct.nii.gz').exists() and (d / 'label.nii.gz').exists(): return r
        except ValueError:
            pass
    r = dict(case=cid, status='FAILED')
    try:
        img = C.load_npz(Path(npz_dir) / (cid + '.npz')); msk = C.load_npz(Path(npz_dir) / (cid + '_gt.npz'))
        if img.ndim != 3 or msk.ndim != 4 or tuple(msk.shape[1:]) != tuple(img.shape) or msk.shape[0] != len(names):
            raise ValueError('shapes image %s mask %s, %d channel names' % (img.shape, msk.shape, len(names)))
        st = C.clip_stats(img); r.update(st, npz_shape=list(img.shape))
        if not st['restorable']:
            raise ValueError('HU not restorable: a clip bound was not hit')
        sl, removed = C.padding_slices(img, msk)
        img = img[sl]; msk = msk[(slice(None),) + sl]
        hu = C.restore_hu(img, st)
        lab = L.to_label_map(msk, names)
        d.mkdir(parents=True, exist_ok=True)
        C.atomic_write_image(hu, d / 'ct.nii.gz'); C.atomic_write_image(lab, d / 'label.nii.gz')
        cnt = np.bincount(lab.ravel(), minlength=29)
        r.update(status='OK', shape=list(hu.shape), pad_removed=removed, label_voxels={str(i): int(c) for i, c in enumerate(cnt) if c and i},
                 lesion_voxels=int(cnt[L.LESION_ID]), lesion_channel_voxels=int((msk[names.index('pancreatic_lesion')] > 0).sum()),
                 hu_mean=float(hu.mean()))
    except Exception as e:
        r['error'] = repr(e)
    d.mkdir(parents=True, exist_ok=True)
    rec.write_text(json.dumps(r))
    return r


def summary(a):
    ids = [c for c, _ in C.read_cases(a.csv)]; les = dict(C.read_cases(a.csv))
    root = Path(a.out) / a.split
    ok, failed, absent = [], [], []
    for c in ids:
        f = root / c / 'receipt.json'
        if not f.exists(): absent.append(c); continue
        r = json.loads(f.read_text())
        (ok if r.get('status') == 'OK' else failed).append(r)
    pos_mask = [r['case'] for r in ok if r['lesion_voxels'] > 0]
    pos_csv = [c for c in ids if (les[c] or 0) > 0]
    okset = {r['case'] for r in ok}
    s = dict(split=a.split, n_csv=len(ids), n_ok=len(ok), n_failed=len(failed), n_not_converted=len(absent),
             failed=[dict(case=r['case'], error=r.get('error')) for r in failed], not_converted=absent,
             n_lesion_positive_by_mask=len(pos_mask), n_lesion_positive_by_csv=len(pos_csv),
             csv_positive_but_empty_mask=sorted(set(pos_csv) & okset - set(pos_mask)),
             mask_positive_but_csv_negative=sorted(set(pos_mask) - set(pos_csv)),
             n_padding_removed=sum(1 for r in ok if any(r['pad_removed'])),
             voxels_total=int(sum(int(np.prod(r['shape'])) for r in ok)),
             shape_zyx_median=[int(x) for x in np.median(np.array([r['shape'] for r in ok]), 0)] if ok else None)
    (Path(a.out) / ('%s_SUMMARY.json' % a.split)).write_text(json.dumps(s, indent=1))
    (Path(a.out) / ('%s_ids.txt' % a.split)).write_text('\n'.join(sorted(okset)) + '\n')
    print(json.dumps({k: (v if not isinstance(v, list) or len(v) < 12 else v[:12] + ['... %d in total' % len(v)]) for k, v in s.items()}, indent=1))
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--npz_dir'); ap.add_argument('--csv', required=True); ap.add_argument('--split', required=True, choices=['Tr', 'Te'])
    ap.add_argument('--out', required=True); ap.add_argument('--report'); ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--shard', default='0/1'); ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--overwrite', action='store_true'); ap.add_argument('--force', action='store_true'); ap.add_argument('--summary', action='store_true')
    a = ap.parse_args()
    if a.summary:
        summary(a); return
    rep = Path(a.report or '') / 'NPZ_INSPECT.json'
    if rep.exists():
        R = json.loads(rep.read_text())
        if not R.get('PASS') and not a.force: sys.exit('inspection report %s is not PASS (gates %s); fix it or use --force' % (rep, R.get('gates')))
        names = R['channel_names']
    elif a.force:
        first = next(Path(a.npz_dir).glob('*_gt.npz')); names, _ = L.channel_names(a.npz_dir, C.load_npz(first).shape[0])
    else:
        sys.exit('no inspection report at %s: run inspect_npz.py first (or --force)' % rep)
    have = {p.name[:-7] for p in Path(a.npz_dir).glob('*_gt.npz')}
    ids = [c for c, _ in C.read_cases(a.csv) if c in have]
    i, n = (int(x) for x in a.shard.split('/')); ids = ids[i::n]
    if a.limit: ids = ids[:a.limit]
    out = Path(a.out) / a.split; out.mkdir(parents=True, exist_ok=True)
    tasks = [(a.npz_dir, c, str(out), names, a.overwrite) for c in ids]
    n_ok = n_fail = 0
    with ProcessPoolExecutor(a.workers) as ex:
        for k, r in enumerate(ex.map(convert, tasks, chunksize=2), 1):
            if r.get('status') == 'OK': n_ok += 1
            else: n_fail += 1; print('[FAILED]', r['case'], r.get('error'), flush=True)
            if k % 200 == 0: print('converted %d / %d (failed %d)' % (k, len(tasks), n_fail), flush=True)
    print('DONE split %s shard %s: ok %d failed %d of %d' % (a.split, a.shard, n_ok, n_fail, len(tasks)), flush=True)


if __name__ == '__main__':
    main()
