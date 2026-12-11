#!/usr/bin/env python3
"""bodymaps npz cache -> NIfTI (HU image + label map with the official PanTS ids 0..28). Shared by all models, run once.

  input    $PB_NPZ_DIR/<ID>.npz, <ID>_gt.npz for the ids of $PB_TRAIN_CSV (-> Tr) and $PB_TEST_CSV (-> Te)
  output   $PB_NIFTI/{Tr,Te}/<ID>/ct.nii.gz      int16 HU in [-991, 500], 1 mm, orientation R A I (that of the cache)
           $PB_NIFTI/{Tr,Te}/<ID>/label.nii.gz   uint8, official ids (28 = pancreatic_lesion)
           $PB_NIFTI/{Tr,Te}_ids.txt             converted cases;  $PB_NIFTI/SUMMARY.json  counts, missing and failed cases
First a sample of cases is checked (channel order against the lesion counts of the CSV, organ volumes, orientation): with a
wrong channel order nothing is converted. Finished cases are skipped, so an interrupted run can simply be started again.
"""
import json, os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import labels as L  # noqa: E402

NPZ = Path(os.environ['PB_NPZ_DIR']); OUT = Path(os.environ['PB_NIFTI']); NP = int(os.environ.get('PB_CPUS', 8))


def check_one(cid):
    """Voxels per channel and centres of a few organs, reading one mask channel at a time."""
    try:
        n, shape, ch = C.iter_channels(NPZ / (cid + '_gt.npz')); names, _ = L.channel_names(NPZ, n)
        r = dict(case=cid, n=n, vox={}, cen={})
        for name, m in zip(names, ch):
            r['vox'][name] = int(np.count_nonzero(m))
            if name in ('liver', 'spleen', 'lung_left', 'kidney_left') and r['vox'][name]:
                r['cen'][name] = [float(np.average(np.arange(shape[a]), weights=np.count_nonzero(m, axis=tuple(x for x in range(3) if x != a)))) for a in range(3)]
        return r
    except Exception as e:
        return dict(case=cid, error=repr(e))


def check(cases, have):
    """Stops the job when the cache does not look as expected."""
    ids = [c for c in C.sha_order([c for c, _ in cases]) if c in have]; les = dict(cases)
    pos = [c for c in ids if (les[c] or 0) > 0][:24]; neg = [c for c in ids if les[c] == 0][:24]
    with ProcessPoolExecutor(min(NP, 16)) as ex: rows = list(ex.map(check_one, (pos + neg) or ids[:48]))
    R = [r for r in rows if 'error' not in r]
    if len(R) < 0.9 * len(rows): sys.exit('CHECK FAILED: unreadable mask files: %s' % [r for r in rows if 'error' in r][:5])
    print('mask channels: %d, names from %s' % (R[0]['n'], L.channel_names(NPZ, R[0]['n'])[1]))
    bad = []
    if pos and neg:
        ag = {k: float(np.mean([(r['vox'][k] > 0) == ((les[r['case']] or 0) > 0) for r in R])) for k in R[0]['vox']}
        print('pancreatic_lesion channel non-empty exactly for the lesion cases of the CSV: %.0f%% of %d cases' % (100 * ag['pancreatic_lesion'], len(R)))
        if ag['pancreatic_lesion'] < 0.8 or ag['pancreatic_lesion'] < max(ag.values()) - 1e-9: bad.append('lesion channel (best match: %s)' % max(ag, key=ag.get))
    else: print('no lesion counts in the CSV: the lesion channel is taken by name only')
    for k, lo, hi in (('liver', 500, 4000), ('spleen', 40, 1500), ('kidney_left', 50, 500), ('pancreas', 15, 300)):
        v = [r['vox'][k] / 1000.0 for r in R if r['vox'].get(k)]; m = float(np.median(v)) if v else 0.0
        print('median %s volume: %.0f ml' % (k, m))
        if not lo <= m <= hi: bad.append('%s volume' % k)
    lr = [r['cen']['liver'][2] > r['cen']['spleen'][2] for r in R if 'liver' in r['cen'] and 'spleen' in r['cen']]
    si = [r['cen']['lung_left'][0] < r['cen']['kidney_left'][0] for r in R if 'lung_left' in r['cen'] and 'kidney_left' in r['cen']]
    print('liver right of spleen: %d/%d, lung above kidney: %d/%d' % (sum(lr), len(lr), sum(si), len(si)))
    if not lr or np.mean(lr) < 0.9 or (si and np.mean(si) < 0.9): bad.append('orientation')
    if bad: sys.exit('CHECK FAILED: ' + ', '.join(bad) + '. Nothing was converted.')
    print('CHECK PASSED', flush=True)


def convert(task):
    split, cid = task; d = OUT / split / cid; rec = d / 'receipt.json'
    try:
        r = json.loads(rec.read_text())
        if r.get('status') == 'OK': return r
    except (OSError, ValueError): pass
    r = dict(case=cid, split=split, status='FAILED')
    try:
        img = C.load_npz(NPZ / (cid + '.npz')); n, shape, ch = C.iter_channels(NPZ / (cid + '_gt.npz')); names, _ = L.channel_names(NPZ, n)
        if img.ndim != 3 or tuple(img.shape) != shape: raise ValueError('image %s, mask %s' % (img.shape, shape))
        zero, k, how = C.hu_scale(img)
        lab, count = L.to_label_map(ch, names, shape); sl = C.padding_slices(img, lab)
        hu = C.restore_hu(img[sl], zero, k); lab = lab[sl]; del img
        C.atomic_write_image(hu, d / 'ct.nii.gz'); C.atomic_write_image(lab, d / 'label.nii.gz')
        r.update(status='OK', shape=list(hu.shape), hu=how, lesion_voxels=int(np.count_nonzero(lab == L.LESION_ID)))
    except Exception as e:
        r['error'] = repr(e)
    d.mkdir(parents=True, exist_ok=True); tmp = d / 'receipt.tmp'; tmp.write_text(json.dumps(r)); os.replace(str(tmp), str(rec))
    return r


def main():
    cases = {'Tr': C.read_cases(os.environ['PB_TRAIN_CSV']), 'Te': C.read_cases(os.environ['PB_TEST_CSV'])}
    both = {c for c, _ in cases['Tr']} & {c for c, _ in cases['Te']}
    assert not both, 'cases in both CSVs: %s' % sorted(both)[:5]
    files = {f.name for f in os.scandir(str(NPZ)) if f.name.endswith('.npz')}
    have = {f[:-7] for f in files if f.endswith('_gt.npz') and f[:-7] + '.npz' in files}
    check(cases['Tr'] + cases['Te'], have)
    tasks = [(s, c) for s in ('Te', 'Tr') for c, _ in cases[s] if c in have]; done = []
    with ProcessPoolExecutor(NP) as ex:
        for i, r in enumerate(ex.map(convert, tasks), 1):
            done.append(r)
            if r['status'] != 'OK': print('FAILED', r['case'], r['error'], flush=True)
            if i % 100 == 0: print('%d / %d cases' % (i, len(tasks)), flush=True)
    S = {}
    for s in ('Tr', 'Te'):
        ok = [r for r in done if r['split'] == s and r['status'] == 'OK']
        S[s] = dict(in_csv=len(cases[s]), converted=len(ok), with_lesion=sum(r['lesion_voxels'] > 0 for r in ok),
                    not_in_cache=sorted(c for c, _ in cases[s] if c not in have), failed=[r['case'] for r in done if r['split'] == s and r['status'] != 'OK'])
        (OUT / (s + '_ids.txt')).write_text('\n'.join(sorted(r['case'] for r in ok)) + '\n')
        print('%s: %d cases in the CSV, %d converted (%d with a lesion), %d not in the cache, %d failed' % (
            s, S[s]['in_csv'], len(ok), S[s]['with_lesion'], len(S[s]['not_in_cache']), len(S[s]['failed'])))
    (OUT / 'SUMMARY.json').write_text(json.dumps(S, indent=1))
    nf = sum(len(x['failed']) for x in S.values())
    if not S['Tr']['converted'] or nf > 0.02 * len(tasks): sys.exit('too many failed cases (%d)' % nf)


if __name__ == '__main__':
    main()
