#!/usr/bin/env python3
"""PanTSMini -> one clean copy that every model reads. Shared by all models, run once. Nothing in the data folder is changed.

  input    $PB_DATA_DIR         PanTS_<ID>/ct.nii.gz in any sub-folder, or the PanTSMini_Image*.tar.gz files as downloaded
           labels               PanTS_<ID>/combined_labels.nii.gz in the data folder, or PanTSMini_Label.tar.gz (data/get_labels.sh)
  output   $PB_NIFTI/{Tr,Te}/<ID>/ct.nii.gz (int16 HU), label.nii.gz (uint8, official ids, 28 = pancreatic lesion)
           $PB_NIFTI/{Tr,Te}_ids.txt, SUMMARY.json

Voxels and spacing stay as they are. What is cleaned, because the public files differ in it:
  * orientation: the files come in five axis orders (RAS, LAS, LPS, LAI, IPL). All are stored as RAS, by flipping and swapping axes only.
  * header: image and label have the same voxel array, but in about 1 % of the cases contradicting headers. The header of the image is
    used for both. The new header has axis-parallel directions, so that SimpleITK can read every case (0.3 % of the originals it cannot).
Split: the official one, PanTS_00000001..9000 for training and PanTS_00009001..9901 for testing.
Finished cases are skipped, so an interrupted run can simply be started again."""
import csv, glob, json, os, re, sys, tarfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from labels import LESION_ID  # noqa: E402

DATA = Path(os.environ['PB_DATA_DIR']); OUT = Path(os.environ['PB_NIFTI']); SRC = Path(os.environ['PB_WORK']) / 'source'; NP = int(os.environ.get('PB_CPUS', 8))
CASE = re.compile(r'PanTS_\d{8}$'); EXPECT = {'Tr': 9000, 'Te': 901}; LESIONS = {'Tr': 926, 'Te': 151}        # official counts
split = lambda c: 'Tr' if int(c[-8:]) <= EXPECT['Tr'] else 'Te'


def scan(root, name, depth=5):
    """{case id: path of <case id>/<name>} below root, without looking inside the case folders."""
    found = {}; level = [str(root)]
    for _ in range(depth):
        nxt = []
        for d in level:
            try: sub = [e for e in os.scandir(d) if e.is_dir()]
            except OSError: continue
            for e in sub:
                if CASE.match(e.name): found.setdefault(e.name, e.path)
                else: nxt.append(e.path)
        level = nxt
    with ProcessPoolExecutor(NP) as ex: ok = list(ex.map(os.path.isfile, [p + '/' + name for p in found.values()], chunksize=100))
    return {c: p + '/' + name for (c, p), k in zip(found.items(), ok) if k}


def archives(pattern): return sorted({os.path.realpath(f): f for r in (DATA, SRC) for f in glob.glob(str(r / '**' / pattern), recursive=True)}.values())


def extract(task):
    """Unpacks the files called `name` of one archive into dst (marker file when complete)."""
    tar, name, dst = task; done = Path(dst) / '.done'
    if done.exists(): return tar, 0
    Path(dst).mkdir(parents=True, exist_ok=True); n = 0
    with tarfile.open(tar, 'r|gz') as t:
        for m in t:
            p = m.name.split('/')
            if not m.isfile() or p[-1] != name or len(p) < 2 or not CASE.match(p[-2]): continue
            f = Path(dst) / p[-2] / name; n += 1
            if f.exists() and f.stat().st_size == m.size: continue
            f.parent.mkdir(exist_ok=True); tmp = f.parent / 'part'
            with open(str(tmp), 'wb') as o:
                s = t.extractfile(m)
                for b in iter(lambda: s.read(1 << 22), b''): o.write(b)
            os.replace(str(tmp), str(f))
    done.write_text(str(n)); return tar, n


def locate():
    img = scan(DATA, 'ct.nii.gz'); print('images in the data folder: %d cases' % len(img), flush=True)
    if len(img) < sum(EXPECT.values()):
        todo = []
        for f in archives('PanTSMini_Image*.tar.gz'):
            a, b = [int(x) for x in re.findall(r'\d{8}', os.path.basename(f))[:2]]
            if any('PanTS_%08d' % i not in img for i in range(a, b + 1)): todo.append((f, 'ct.nii.gz', str(SRC / 'images' / os.path.basename(f)[:-7])))
        if todo: print('unpacking %d image archives into %s' % (len(todo), SRC / 'images'), flush=True)
        with ProcessPoolExecutor(max(1, min(NP, 10))) as ex:
            for f, n in ex.map(extract, todo): print('  unpacked', os.path.basename(f), n, flush=True)
        img = {**scan(SRC / 'images', 'ct.nii.gz'), **img}
    lab = scan(DATA, 'combined_labels.nii.gz')
    if any(c not in lab for c in img):
        for f in archives('PanTSMini_Label.tar.gz')[:1]:
            print('unpacking the labels', flush=True); extract((f, 'combined_labels.nii.gz', str(SRC / 'labels')))
        lab = {**scan(SRC / 'labels', 'combined_labels.nii.gz'), **lab}
    print('images: %d cases, labels: %d cases' % (len(img), len(lab)), flush=True); return img, lab


def to_ras(a, A):
    """Array and affine -> array with axes R, A, S and an axis-parallel affine with the same spacing."""
    o = nib.orientations.io_orientation(A); B = A @ nib.orientations.inv_ornt_aff(o, a.shape); z = np.linalg.norm(A[:3, :3], axis=0)
    new = np.eye(4); s = np.empty(3)
    for i in range(3): s[int(o[i, 0])] = z[i]
    new[:3, :3] = np.diag(s); new[:3, 3] = B[:3, 3]; return nib.orientations.apply_orientation(a, o), new


def save(a, A, f):
    x = nib.Nifti1Image(a, A); x.set_qform(A, 1); x.set_sform(A, 1); x.header.set_xyzt_units('mm'); f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.parent / ('tmp_' + f.name); nib.save(x, str(tmp)); os.replace(str(tmp), str(f))


def read(ct, lb):
    i, l = nib.load(ct), nib.load(lb); a, b = np.asanyarray(i.dataobj), np.asanyarray(l.dataobj)
    if a.ndim != 3 or a.shape != b.shape: raise ValueError('image %s, label %s' % (a.shape, b.shape))
    if not np.isfinite(i.affine).all() or abs(np.linalg.det(i.affine)) < 1e-6: raise ValueError('unusable affine')
    if b.min() < 0 or b.max() > 28 or (b.dtype.kind == 'f' and (b != np.rint(b)).any()): raise ValueError('label values %s to %s' % (b.min(), b.max()))
    if a.dtype != np.int16: a = np.clip(np.rint(a), -32768, 32767).astype(np.int16)
    (a, A), (b, _) = to_ras(a, i.affine), to_ras(b.astype(np.uint8), i.affine); return a, b, A


def check_one(t):
    try:
        a, b, A = read(*t); a, b = a[::2, ::2, ::2], b[::2, ::2, ::2]; m = {k: np.isin(b, v) for k, v in (('lung', (15, 16)), ('liver', (14,)), ('spleen', (24,)), ('kidney', (12, 13)))}
        cen = {k: [float(np.average(np.arange(v.shape[x]), weights=v.sum(tuple(y for y in range(3) if y != x)))) for x in range(3)] for k, v in m.items() if v.sum() > 200}
        return dict(cen=cen, hu={k: float(np.median(a[m[k]])) for k in cen})
    except Exception as e: return dict(error=repr(e))


def check(pairs):
    """Stops the job when images and labels do not fit together or the orientation is not as expected."""
    with ProcessPoolExecutor(min(NP, 16)) as ex: R = list(ex.map(check_one, pairs))
    E = [r for r in R if 'error' in r]; R = [r for r in R if 'error' not in r]; bad = []
    if len(E) > 0.05 * len(pairs): sys.exit('CHECK FAILED: unreadable cases: %s' % E[:5])
    for k, lo, hi in (('lung', -1000, -500), ('liver', 0, 200), ('spleen', 0, 250)):
        v = [r['hu'][k] for r in R if k in r['hu']]; m = float(np.median(v)) if v else float('nan'); print('median HU in the %s label: %.0f (%d cases)' % (k, m, len(v)))
        if not lo <= m <= hi: bad.append('HU in the %s label' % k)
    for p, q, x, n in (('liver', 'spleen', 0, 'liver right of spleen'), ('lung', 'kidney', 2, 'lungs above kidneys')):
        v = [r['cen'][p][x] > r['cen'][q][x] for r in R if p in r['cen'] and q in r['cen']]; print('%s: %d/%d' % (n, sum(v), len(v)))
        if not v or np.mean(v) < 0.9: bad.append(n)
    if bad: sys.exit('CHECK FAILED: ' + ', '.join(bad) + '. Nothing was converted.')
    print('CHECK PASSED', flush=True)


def convert(t):
    c, ct, lb = t; d = OUT / split(c) / c; rec = d / 'receipt.json'
    try:
        r = json.loads(rec.read_text())
        if r.get('status') == 'OK': return r
    except (OSError, ValueError): pass
    r = dict(case=c, status='FAILED')
    try:
        a, b, A = read(ct, lb); save(a, A, d / 'ct.nii.gz'); save(b, A, d / 'label.nii.gz')
        r.update(status='OK', shape=list(a.shape), spacing=[round(float(x), 4) for x in np.diag(A)[:3]], lesion_voxels=int(np.count_nonzero(b == LESION_ID)))
    except Exception as e: r['error'] = repr(e)
    d.mkdir(parents=True, exist_ok=True); tmp = d / 'receipt.tmp'; tmp.write_text(json.dumps(r)); os.replace(str(tmp), str(rec)); return r


def csv_ids(f):
    """PanTS ids of a split CSV; None when the file is missing or uses another numbering."""
    if not f or not os.path.isfile(f): return None
    csv.field_size_limit(10 ** 8)
    with open(f, encoding='utf-8-sig', newline='') as h: ids = {str(v).strip() for r in csv.DictReader(h) for k, v in r.items() if k in ('PanTS ID', 'BDMAP ID')}
    return ids if ids and all(CASE.match(x) for x in ids) else None


def main():
    img, lab = locate(); use = sorted(c for c in img if c in lab and 1 <= int(c[-8:]) <= sum(EXPECT.values()))
    if not use: sys.exit('no case with image and label below %s and %s' % (DATA, SRC))
    tr, te = csv_ids(os.environ.get('PB_TRAIN_CSV')), csv_ids(os.environ.get('PB_TEST_CSV'))
    if tr and te:
        wrong = [c for c in use if (split(c) == 'Tr' and c in te) or (split(c) == 'Te' and c in tr)]
        if wrong: sys.exit('the split CSVs contradict the official split: %s' % wrong[:5])
        print('split: official numbering, confirmed by the CSV files')
    else: print('split: official numbering (the CSV files do not list PanTS_ ids)')
    k = max(1, len(use) // 60); check([(img[c], lab[c]) for c in use[::k]]); done = []
    with ProcessPoolExecutor(NP) as ex:
        for i, r in enumerate(ex.map(convert, [(c, img[c], lab[c]) for c in use]), 1):
            done.append(r)
            if r['status'] != 'OK': print('FAILED', r['case'], r['error'], flush=True)
            if i % 100 == 0: print('%d / %d cases' % (i, len(use)), flush=True)
    S = {}
    for s in ('Tr', 'Te'):
        ok = [r for r in done if split(r['case']) == s and r['status'] == 'OK']; first = 1 if s == 'Tr' else EXPECT['Tr'] + 1
        S[s] = dict(expected=EXPECT[s], converted=len(ok), with_lesion=sum(r['lesion_voxels'] > 0 for r in ok), failed=[r['case'] for r in done if split(r['case']) == s and r['status'] != 'OK'],
                    missing=[c for c in ('PanTS_%08d' % n for n in range(first, first + EXPECT[s])) if c not in img or c not in lab])
        (OUT / (s + '_ids.txt')).write_text('\n'.join(sorted(r['case'] for r in ok)) + '\n')
        print('%s: %d of %d cases converted, %d with a lesion (official: %d), %d missing, %d failed' % (s, len(ok), EXPECT[s], S[s]['with_lesion'], LESIONS[s], len(S[s]['missing']), len(S[s]['failed'])))
    (OUT / 'SUMMARY.json').write_text(json.dumps(S, indent=1))
    if sum(len(x['failed']) for x in S.values()) > 0.02 * len(use): sys.exit('too many failed cases')
    if os.environ.get('PB_ALLOW_INCOMPLETE') != '1' and (S['Tr']['converted'] < 0.98 * EXPECT['Tr'] or S['Te']['converted'] < 0.98 * EXPECT['Te']):
        sys.exit('PanTSMini is not complete (see above, SUMMARY.json lists the missing cases). When the download is finished, run the same script again.')


if __name__ == '__main__':
    main()
