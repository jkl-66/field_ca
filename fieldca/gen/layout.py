"""Organised dataset tree for generated cases (export from a staging run; the staging run keeps the legacy layout that the
QC chain reads, cases/S####_<host>/{ct_v2,label_v2,meta_v2,render_v2}).

  <dataset>/
    {category}/{subcategory}/{case_id}/ct.nii.gz | label.nii.gz | meta.json     category = geometry cell (e.g. abut_SMA),
                                                                                  subcategory = attenuation class (hypo ...)
    MANIFEST.csv, MANIFEST.json      one row per exported case (+ host list, host use counts and cap, weights, hashes)
    qc/{category}/{case_id}.json     per-case QC (fieldca.gen.qc_c7.case_qc)
    rejected/{slot}.json             metadata only (grow rejections and QC failures; no images)
    logs/                            job logs
case_id = SYN_<category>-<subcategory>_<PanTS_000xxxxx>_<k>  (k = 0, 1, ... per category and host)
meta.json: host id + phase, slot (all parameters, rng seed), measured contact, calibration file hashes, render settings,
code git hash, staging source. ROI option (--roi): CT and label cropped to the pancreas (17-21, 28) bounding box + 40 mm;
meta.json keeps the crop offset (voxels), the original shape and affine, and the cropped affine is written to the NIfTI.
Files are copied (never moved); the staging run is left untouched.
Exports carry host IDs only: no absolute path is written into any exported JSON (staging_case is '<run>/cases/<case>');
every JSON written by export() goes through no_abs_paths(), which raises on a string that looks like an absolute path."""
import csv, hashlib, json, math, re, shutil
from pathlib import Path
import numpy as np
import nibabel as nib

from fieldca import site as _site

ROI_MARGIN_MM = 40.0
GLAND = (17, 18, 19, 20, 21, 28)


_ABS = re.compile(r'^(/|[A-Za-z]:[\\/]|\\\\)')


def no_abs_paths(obj, where=''):
    """Raise ValueError if any string in obj (keys included) is an absolute path (POSIX, drive letter or UNC)."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            no_abs_paths(k, where + '/' + str(k)); no_abs_paths(v, where + '/' + str(k))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj): no_abs_paths(v, '%s[%d]' % (where, i))
    elif isinstance(obj, str) and _ABS.match(obj):
        raise ValueError('absolute path in export at %s: %s' % (where or '/', obj[:60]))
    return obj


def _write_json(path, obj):
    path.write_text(json.dumps(no_abs_paths(json.loads(json.dumps(obj, default=float))), indent=1))


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 23), b''): h.update(b)
    return h.hexdigest()


def roi_crop(ct_p, lab_p, out_ct, out_lab):
    li, ci = nib.load(str(lab_p)), nib.load(str(ct_p))
    lab = np.asarray(li.dataobj); sp = np.asarray(li.header.get_zooms()[:3], float)
    zz = np.argwhere(np.isin(lab, GLAND)); m = np.ceil(ROI_MARGIN_MM / sp).astype(int)
    lo = np.maximum(zz.min(0) - m, 0); hi = np.minimum(zz.max(0) + 1 + m, lab.shape)
    sl = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
    aff = li.affine.copy(); aff[:3, 3] = li.affine[:3, :3] @ lo + li.affine[:3, 3]
    for img, arr, p, dt in ((ci, np.asarray(ci.dataobj)[sl], out_ct, np.int16), (li, lab[sl], out_lab, np.uint8)):
        o = nib.Nifti1Image(arr.astype(dt), aff, img.header.copy()); o.set_data_dtype(dt)
        if dt is np.int16: o.header.set_slope_inter(1.0, 0.0)
        nib.save(o, str(p))
    return dict(offset_vox=[int(x) for x in lo], crop_shape=[int(b - a) for a, b in zip(lo, hi)], original_shape=list(lab.shape),
                original_affine=li.affine.tolist(), margin_mm=ROI_MARGIN_MM)


def export(staging, dataset, plan, qc_rows, roi=False):
    staging, dataset = Path(staging), Path(dataset)
    for sub in ('qc', 'rejected', 'logs'): (dataset / sub).mkdir(parents=True, exist_ok=True)
    calib = plan.get('calibration', {})
    git = _site.git_hash()
    counter, rows, use = {}, [], {}
    slots = {s['slot']: s for s in plan['slots']}
    for q in sorted(qc_rows, key=lambda r: r['case']):
        d = staging / 'cases' / q['case']
        meta = json.loads((d / 'meta_v2.json').read_text()); rend = json.loads((d / 'render_v2.json').read_text())
        slot = meta['slot']; host = meta['host']
        cat, sub = slot['cat'], slot['att_class']
        if not q['pass'] or use.get(host, 0) >= plan['host_cap']:
            why = 'qc' if not q['pass'] else 'host cap %d reached' % plan['host_cap']
            _write_json(dataset / 'rejected' / ('S%04d.json' % slot['slot']), dict(slot=slot, reason=why, qc=q))
            continue
        use[host] = use.get(host, 0) + 1
        k = counter.get((cat, sub, host), 0); counter[(cat, sub, host)] = k + 1
        cid = 'SYN_%s-%s_%s_%d' % (cat, sub, host, k)
        out = dataset / cat / sub / cid; out.mkdir(parents=True, exist_ok=False)
        crop = None
        if roi:
            crop = roi_crop(d / 'ct_v2.nii.gz', d / 'label_v2.nii.gz', out / 'ct.nii.gz', out / 'label.nii.gz')
        else:
            shutil.copyfile(d / 'ct_v2.nii.gz', out / 'ct.nii.gz'); shutil.copyfile(d / 'label_v2.nii.gz', out / 'label.nii.gz')
        m = dict(case_id=cid, category=cat, subcategory=sub, host_id=host, host_phase=meta.get('host_phase'),
                 phase=slot.get('phase'), attenuation_class=slot.get('att_class'),
                 seed=slot['rng_seed'], slot=slot, measured=meta.get('measured_final'), cuff_gate=meta.get('cuff_gate'),
                 render=dict(settings=rend.get('settings'), calibration=rend.get('calibration'), qc=rend.get('qc'),
                             difftumor=rend.get('difftumor'), interior=rend.get('interior')),
                 calibration_sha256=calib, plan_config_sha256=plan.get('config_sha256'), code_git=git,
                 staging_case='%s/cases/%s' % (staging.name, d.name), roi=crop, sampling_weight=slot.get('sampling_weight'),
                 files=dict(ct_sha256=sha(out / 'ct.nii.gz'), label_sha256=sha(out / 'label.nii.gz')))
        _write_json(out / 'meta.json', m)
        (dataset / 'qc' / cat).mkdir(parents=True, exist_ok=True)
        _write_json(dataset / 'qc' / cat / (cid + '.json'), q)
        rows.append(dict(case_id=cid, category=cat, subcategory=sub, host_id=host, host_phase=meta.get('host_phase'),
                         phase=slot.get('phase'), attenuation_class=slot.get('att_class'),
                         volume_ml=(meta.get('shape') or {}).get('volume_ml'), target=slot.get('target'), depth=slot.get('depth'),
                         delta_after=rend['calibration'].get('delta_after'), sampling_weight=slot.get('sampling_weight'),
                         ct=str((out / 'ct.nii.gz').relative_to(dataset)), label=str((out / 'label.nii.gz').relative_to(dataset)),
                         roi=bool(roi)))
    for f in sorted((staging / 'rejected').glob('S*.json')) if (staging / 'rejected').exists() else []:
        _write_json(dataset / 'rejected' / f.name, json.loads(f.read_text()))
    keys = list(rows[0].keys()) if rows else ['case_id']
    with open(dataset / 'MANIFEST.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    _write_json(dataset / 'MANIFEST.json', dict(
        schema='fieldca-dataset-v1', n=len(rows), cases=rows, host_cap=plan['host_cap'], host_use=use,
        hosts=sorted(plan['hosts']), plan_version=plan.get('version'), calibration_sha256=calib, code_git=git, roi=bool(roi),
        categories=plan.get('categories')))
    return rows
