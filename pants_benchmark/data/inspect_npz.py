#!/usr/bin/env python3
"""Step D0. Inspect the npz cache BEFORE converting anything. Read-only on the cache; writes one report.

Answers, with measurements on a deterministic sample of cases:
  1. coverage      how many ids of the train / test CSV have both <ID>.npz and <ID>_gt.npz; the missing ids are listed
  2. arrays        dtype, shape, value range of image and mask; mask values must be {0, 1}; shapes must agree
  3. channel names where they come from (list/label_names.yaml or the R-Super fallback) and whether they are RIGHT:
                   - the named pancreatic_lesion channel must be non-empty exactly for the CSV lesion-positive cases
                     (agreement >= 0.90 required; the channel with the best agreement is reported)
                   - organ volumes of the named channels must be anatomical (liver, spleen, kidneys, pancreas)
                   - head + body + tail must lie inside the pancreas channel
  4. intensities   whether HU can be restored from the z-scored image (both clip bounds hit, see common.py)
  5. geometry      the arrays are 'RAI' as R-Super writes them: x grows to the patient's right (liver at higher x than
                   the spleen), z grows to inferior (lungs at lower z than the kidneys); the NIfTI header relies on it
  6. padding       cases with an axis of 128/129 voxels (zero-padded by nii2npz)
Exit code 0 only if every gate passes (GATES in the report). Do not run the conversion on a failed gate: fix the cause
(usually the channel-name list) and inspect again.

usage: python inspect_npz.py --npz_dir DIR --train_csv CSV --test_csv CSV --out REPORT_DIR [--n 60] [--workers 8]
"""
import argparse, json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import labels as L  # noqa: E402

def dumps(o, **k):
    return json.dumps(o, default=lambda x: x.item() if hasattr(x, 'item') else str(x), **k)


ORGAN_ML = {'liver': (700, 3500), 'spleen': (50, 1200), 'kidney_left': (60, 400), 'kidney_right': (60, 400), 'pancreas': (20, 250)}


def one(task):
    npz_dir, cid = task
    try:
        img = C.load_npz(Path(npz_dir) / (cid + '.npz')); msk = C.load_npz(Path(npz_dir) / (cid + '_gt.npz'))
        r = dict(case=cid, img_shape=list(img.shape), img_dtype=str(img.dtype), mask_shape=list(msk.shape), mask_dtype=str(msk.dtype))
        if img.ndim != 3 or msk.ndim != 4 or tuple(msk.shape[1:]) != tuple(img.shape):
            r['error'] = 'unexpected shapes'; return r
        r.update(C.clip_stats(img)); r['img_mean'] = float(img.mean()); r['img_std'] = float(img.std())
        r['mask_values'] = [int(x) for x in np.unique(msk)][:6]
        r['channel_voxels'] = [int(x) for x in msk.reshape(msk.shape[0], -1).astype(bool).sum(1)]
        _, removed = C.padding_slices(img, msk); r['pad_removed'] = removed
        cen = {}
        for c in range(msk.shape[0]):
            if r['channel_voxels'][c]:
                idx = np.nonzero(msk[c]); cen[c] = [float(i.mean()) for i in idx]
        r['centroids_zyx'] = cen
        return r
    except Exception as e:
        return dict(case=cid, error=repr(e))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--npz_dir', required=True); ap.add_argument('--train_csv', required=True); ap.add_argument('--test_csv', required=True)
    ap.add_argument('--out', required=True); ap.add_argument('--n', type=int, default=60); ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    npz = Path(a.npz_dir); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    have = {p.name[:-7] for p in npz.glob('*_gt.npz')} & {p.name[:-4] for p in npz.glob('*.npz') if not p.name.endswith('_gt.npz')}
    rep = dict(n_pairs_in_cache=len(have), gates={}, coverage={})
    sample = []
    for split, f in (('train', a.train_csv), ('test', a.test_csv)):
        cases = C.read_cases(f); ids = [c for c, _ in cases]; les = dict(cases)
        miss = sorted(set(ids) - have)
        rep['coverage'][split] = dict(n_csv=len(ids), n_present=len(ids) - len(miss), n_missing=len(miss),
                                      n_csv_lesion_positive=sum(1 for c in ids if (les[c] or 0) > 0),
                                      n_present_lesion_positive=sum(1 for c in ids if c in have and (les[c] or 0) > 0),
                                      lesion_column_found=any(v is not None for v in les.values()))
        (out / ('missing_%s.txt' % split)).write_text('\n'.join(miss) + ('\n' if miss else ''))
        pres = [c for c in C.sha_order(ids) if c in have]
        k = a.n // 2 if split == 'train' else a.n - a.n // 2
        pos = [c for c in pres if (les[c] or 0) > 0][:k // 2]
        neg = [c for c in pres if not (les[c] or 0) > 0][:k - len(pos)]
        sample += [(c, split, les[c]) for c in pos + neg]
    rep['train_test_overlap'] = len({c for c, _ in C.read_cases(a.train_csv)} & {c for c, _ in C.read_cases(a.test_csv)})
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(one, [(str(npz), c) for c, _, _ in sample]))
    bad = [r for r in rows if r.get('error')]
    ok = [(r, s, n) for r, (_, s, n) in zip(rows, sample) if not r.get('error')]
    rep['n_sampled'] = len(rows); rep['sample_errors'] = bad[:10]
    if not ok:
        rep['gates']['arrays_readable'] = False
        (out / 'NPZ_INSPECT.json').write_text(dumps(rep, indent=1)); print(dumps(rep, indent=1)); sys.exit(1)
    nch = {r['mask_shape'][0] for r, _, _ in ok}
    rep['n_channels'] = sorted(nch); rep['img_dtypes'] = sorted({r['img_dtype'] for r, _, _ in ok}); rep['mask_dtypes'] = sorted({r['mask_dtype'] for r, _, _ in ok})
    rep['gates']['arrays_readable'] = not bad and len(nch) == 1
    rep['gates']['mask_binary'] = all(set(r['mask_values']) <= {0, 1} for r, _, _ in ok)
    names, src = L.channel_names(npz, min(nch)) if len(nch) == 1 else ([], 'n/a')
    rep['channel_names'] = names; rep['channel_names_source'] = src
    ch = L.channel_of_official(names) if names else {}
    rep['official_id_to_channel'] = {str(i): ch.get(i) for i in L.OFFICIAL}
    rep['official_classes_without_channel'] = [L.OFFICIAL[i] for i in L.OFFICIAL if ch.get(i) is None]
    V = np.array([r['channel_voxels'] for r, _, _ in ok], float) / 1000.0          # ml (1 mm^3 voxels)
    rep['channel_volume_ml'] = {n: dict(median=float(np.median(V[:, i])), p10=float(np.percentile(V[:, i], 10)), p90=float(np.percentile(V[:, i], 90)),
                                        nonempty=float((V[:, i] > 0).mean())) for i, n in enumerate(names)}
    # lesion channel against the CSV
    csv_known = np.array([n is not None for _, _, n in ok]); csv_pos = np.array([(n or 0) > 0 for _, _, n in ok])
    if names and 'pancreatic_lesion' in names and csv_known.any():
        agree = [float(((V[csv_known, i] > 0) == csv_pos[csv_known]).mean()) for i in range(len(names))]
        li = names.index('pancreatic_lesion'); best = int(np.argmax(agree))
        rep['lesion_channel'] = dict(index=li, agreement_with_csv=agree[li], best_channel=names[best], best_agreement=agree[best],
                                     n_csv_positive_in_sample=int(csv_pos.sum()), n_sample=int(csv_known.sum()))
        rep['gates']['lesion_channel_matches_csv'] = agree[li] >= 0.90
    else:
        rep['gates']['lesion_channel_matches_csv'] = False
    organ = {}
    for n, (lo, hi) in ORGAN_ML.items():
        if n in names:
            med = float(np.median(V[:, names.index(n)][V[:, names.index(n)] > 0])) if (V[:, names.index(n)] > 0).any() else 0.0
            organ[n] = dict(median_ml_nonempty=med, expected=[lo, hi], ok=bool(lo <= med <= hi))
    rep['organ_volume_check'] = organ; rep['gates']['organ_volumes_anatomical'] = bool(organ) and all(v['ok'] for v in organ.values())
    if all(n in names for n in ('pancreas', 'pancreas_head', 'pancreas_body', 'pancreas_tail')):
        i = names.index
        parts = V[:, i('pancreas_head')] + V[:, i('pancreas_body')] + V[:, i('pancreas_tail')]
        rep['pancreas_parts_over_pancreas'] = float(np.median(parts[V[:, i('pancreas')] > 0] / V[:, i('pancreas')][V[:, i('pancreas')] > 0])) if (V[:, i('pancreas')] > 0).any() else None
    # intensities
    rest = [r['restorable'] for r, _, _ in ok]
    rep['hu_restorable_fraction'] = float(np.mean(rest)); rep['not_restorable_examples'] = [r['case'] for r, _, _ in ok if not r['restorable']][:10]
    rep['image_value_range'] = [float(min(r['v_min'] for r, _, _ in ok)), float(max(r['v_max'] for r, _, _ in ok))]
    rep['gates']['hu_restorable'] = float(np.mean(rest)) >= 0.99
    # orientation
    def cz(r, n): return r['centroids_zyx'].get(names.index(n)) if n in names else None
    lr = [cz(r, 'liver')[2] < cz(r, 'spleen')[2] for r, _, _ in ok if cz(r, 'liver') and cz(r, 'spleen')]
    si = [cz(r, 'lung_left')[0] > cz(r, 'kidney_left')[0] for r, _, _ in ok if cz(r, 'lung_left') and cz(r, 'kidney_left')]
    rep['orientation'] = dict(liver_x_below_spleen_x=float(np.mean(lr)) if lr else None, n_lr=len(lr),
                              lung_z_above_kidney_z=float(np.mean(si)) if si else None, n_si=len(si))
    # R-Super's 'RAI' arrays: x index grows to the patient's Right (liver at HIGHER x than spleen), z index grows to
    # Inferior (lungs at LOWER z than kidneys). npz_to_nifti.py writes the NIfTI direction for exactly this layout.
    rep['gates']['orientation_is_RAI'] = bool(lr) and np.mean(lr) <= 0.03 and (not si or np.mean(si) <= 0.03)
    rep['padded_cases_in_sample'] = [r['case'] for r, _, _ in ok if any(r['pad_removed'])]
    shp = np.array([r['img_shape'] for r, _, _ in ok]); rep['shape_zyx_median'] = [int(x) for x in np.median(shp, 0)]
    rep['voxels_per_case_median'] = float(np.median(shp.prod(1)))
    rep['PASS'] = all(rep['gates'].values())
    (out / 'NPZ_INSPECT.json').write_text(dumps(rep, indent=1))
    (out / 'NPZ_INSPECT_cases.json').write_text(dumps([dict(r, split=s, csv_lesions=n) for r, s, n in ok], indent=0))
    print(dumps({k: v for k, v in rep.items() if k != 'channel_volume_ml'}, indent=1))
    print('channel volumes (ml, median [p10, p90], share non-empty):')
    for n, v in rep.get('channel_volume_ml', {}).items():
        print('  %-30s %9.1f [%8.1f, %8.1f]  %.2f' % (n, v['median'], v['p10'], v['p90'], v['nonempty']))
    print('PASS' if rep['PASS'] else 'FAIL: ' + ', '.join(k for k, v in rep['gates'].items() if not v))
    sys.exit(0 if rep['PASS'] else 1)


if __name__ == '__main__':
    main()
