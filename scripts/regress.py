"""Refactor regression: the package must reproduce the legacy C6 outputs exactly. Reads legacy runs (never writes into them).
  edge N OUT       re-render N final95 cases with fieldca.render.edge from the legacy grow/render outputs (inputs.reg_full) with the
                   C6 edge parameters (2.1 -1.6 0.6 0.5); compare ct_v2 (sha256, max |dHU|), label_v2 (equality) and the
                   calibration/qc receipts with the legacy final95 run (inputs.reg_final95)
  qc OUT           run the package QC chain (psf_measure, extent2, vessel_fat, accept) on the legacy final95 cases (read through
                   symlinks inside OUT) and compare every ACCEPT test value with the legacy ACCEPT.json
  grow OUT CASE    re-grow one legacy slot from its PLAN.json with fieldca.place.grow and compare the label map
  contact PRED OUT run scripts/eval_contact.py logic on a prediction dir (BASEA_notta: expect cw_recall 0.272, tol 0.480)
All results -> OUT/REGRESSION_<mode>.json"""
import hashlib, json, os, shutil, sys
from pathlib import Path
import numpy as np
import nibabel as nib

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fieldca import site  # noqa: E402

C6_EDGES = dict(pan=(2.1, -1.6), fat=(0.6, 0.5))


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def pick(n):
    """n final95 cases, one per target vessel first (CA, SMA, vein), in name order."""
    fin = site.inp('reg_final95') / 'cases'
    names = sorted(d.name for d in fin.glob('S*') if (d / 'ct_v2.nii.gz').exists())
    by = {}
    for nm in names:
        t = json.loads((fin / nm / 'meta_v2.json').read_text())['slot']['target']
        by.setdefault(t, []).append(nm)
    out = []
    while len(out) < n:
        for t in ('CA', 'SMA', 'vein'):
            if by.get(t) and len(out) < n:
                out.append(by[t].pop(0))
    return out


def edge(n, out):
    from fieldca.render import edge as E
    fin, full = site.inp('reg_final95') / 'cases', site.inp('reg_full') / 'cases'
    run = out / 'edge_run'
    rows = {}
    for nm in pick(n):
        name, status = E.one((str(full / nm), str(run), C6_EDGES))
        a, b = run / 'cases' / nm, fin / nm
        r = dict(status=status)
        if status == 'RENDERED':
            x = np.asarray(nib.load(str(a / 'ct_v2.nii.gz')).dataobj).astype(np.int32)
            y = np.asarray(nib.load(str(b / 'ct_v2.nii.gz')).dataobj).astype(np.int32)
            la = np.asarray(nib.load(str(a / 'label_v2.nii.gz')).dataobj); lb = np.asarray(nib.load(str(b / 'label_v2.nii.gz')).dataobj)
            ra, rb = json.loads((a / 'render_v2.json').read_text()), json.loads((b / 'render_v2.json').read_text())
            r.update(ct_sha_equal=sha(a / 'ct_v2.nii.gz') == sha(b / 'ct_v2.nii.gz'), ct_max_abs_dHU=int(np.abs(x - y).max()),
                     ct_voxels_differ=int((x != y).sum()), label_equal=bool(np.array_equal(la, lb)),
                     calibration_equal=ra.get('calibration') == rb.get('calibration'), qc_equal=ra.get('qc') == rb.get('qc'),
                     receipt_ct_sha_equal=ra.get('ct_v2_sha256') == rb.get('ct_v2_sha256'))
        rows[nm] = r
    ok = all(v.get('ct_max_abs_dHU') == 0 and v.get('label_equal') and v.get('calibration_equal') and v.get('qc_equal') for v in rows.values())
    return dict(mode='edge', edges=C6_EDGES, cases=rows, all_identical=bool(ok))


def qc(out):
    from multiprocessing import Pool
    import subprocess
    run = out / 'qc_run'
    (run / 'cases').mkdir(parents=True, exist_ok=False)
    fin = site.inp('reg_final95')
    for d in sorted((fin / 'cases').glob('S*')):
        os.symlink(d, run / 'cases' / d.name)
    py, here = sys.executable, Path(__file__).resolve().parent.parent
    env = dict(os.environ, PYTHONPATH=str(here))
    for args in (['-m', 'fieldca.qc.psf_measure', str(run)],
                 ['-m', 'fieldca.qc.extent2', str(run / 'QA_EXTENT2.json'), str(run)],
                 ['-m', 'fieldca.qc.vessel_fat', str(run / 'VESSEL_FAT.json'), str(run)],
                 ['-m', 'fieldca.qc.accept', str(run)]):
        subprocess.check_call([py, '-B'] + args, env=env, stdout=subprocess.DEVNULL)
    new = json.loads((run / 'ACCEPT.json').read_text()); old = json.loads((fin / 'ACCEPT.json').read_text())
    cmp = {k: dict(legacy=old['tests'].get(k), package=v, identical=old['tests'].get(k) == v) for k, v in new['tests'].items()}
    for k in old['tests']:
        if k not in new['tests']:
            cmp[k] = dict(legacy=old['tests'][k], package=None, identical=False)
    return dict(mode='qc', legacy_all_pass=old['all_pass'], package_all_pass=new['all_pass'], tests=cmp,
                all_identical=all(v['identical'] for v in cmp.values()))


def grow(out, case):
    from fieldca.place.grow import grow_slot
    full = site.inp('reg_full')
    plan = json.loads((full / 'PLAN.json').read_text())
    meta = json.loads((full / 'cases' / case / 'meta_v2.json').read_text())
    slot = next(s for s in plan['slots'] if s['slot'] == meta['slot']['slot'])
    run = out / 'grow_run'
    r = grow_slot(plan, slot, run)
    new = run / 'cases' / case
    res = dict(mode='grow', case=case, status=r['status'], n_attempts_legacy=len(meta['attempts']), n_attempts_package=len(r.get('attempts', [])))
    if (new / 'label_v2.nii.gz').exists():
        a = np.asarray(nib.load(str(new / 'label_v2.nii.gz')).dataobj); b = np.asarray(nib.load(str(full / 'cases' / case / 'label_v2.nii.gz')).dataobj)
        res.update(label_equal=bool(np.array_equal(a, b)), voxels_differ=int((a != b).sum()),
                   attempts_equal=r['attempts'] == meta['attempts'])
        # the legacy recompose step may have filled label holes after growth (meta 'holes_filled_voxels'); report it
        res['legacy_holes_filled_voxels'] = meta.get('holes_filled_voxels', 0)
    return res


def contact(pred, out):
    import subprocess
    here = Path(__file__).resolve().parent
    f = out / 'contact_eval.json'
    subprocess.check_call([sys.executable, '-B', str(here / 'eval_contact.py'), str(pred), str(f), '16'])
    s = json.loads(f.read_text())['summary']
    return dict(mode='contact', pred=str(pred), summary=s,
                expected=dict(cw_recall=0.272, cw_recall_tol=0.480),
                match_3dp=bool(round(s['cw_recall'][0], 3) == 0.272 and round(s['cw_recall_tol'][0], 3) == 0.480))


if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == 'edge':
        out = Path(sys.argv[3]); out.mkdir(parents=True, exist_ok=True); res = edge(int(sys.argv[2]), out)
    elif mode == 'qc':
        out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True); res = qc(out)
    elif mode == 'grow':
        out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True); res = grow(out, sys.argv[3])
    else:
        out = Path(sys.argv[3]); out.mkdir(parents=True, exist_ok=True); res = contact(Path(sys.argv[2]), out)
    (out / ('REGRESSION_%s.json' % mode)).write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(res, indent=1, default=str))
