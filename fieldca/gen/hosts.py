"""Host list for the C7 generator: healthy (tumour-free) cases of the OFFICIAL PanTS TRAIN split only.

Selection (in this order; every exclusion is counted in the output):
  1. official metadata (inputs.pants_metadata): 'tumor?' == 0 and case number <= 9000 (PanTS-tr). Test ids 9001-9901 are
     never read. Image-only cases (no combined_labels.nii.gz under inputs.pants_labels) are listed as image_only and not
     used: no label is invented.
  2. label checks on the 28-class map: no lesion voxel (28), gland (17-20) present, CA (5), SMA (26), veins (27) and
     aorta (3) present (needed by the contact categories and the phase measurement), CT and label on the same grid.
  3. descriptors (host_phase operators): metadata phase, aorta HU, pancreas HU, pancreas fat fraction (< -20 HU),
     slice thickness, gland volume.
  4. phase check: the metadata 'ct phase' is the phase; a host whose aorta HU disagrees with it
     (pants_metadata.hu_phase_flag) is listed as PHASE_HU_DISAGREES and not used (every calibration is phase-conditioned).
The generator then applies the C6 host rules (MAX_HOST_PANC_FAT etc.) per slot; this list only records facts.
usage: python -m fieldca.gen.hosts OUT.json [NPROC] [LIMIT]"""
import json, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import nibabel as nib

from fieldca import site as _site
from fieldca.io import pants_metadata as M

NEED = {'aorta': 3, 'CA': 5, 'SMA': 26, 'veins': 27}


def describe(item):
    cid, ctp, lbp, phase = item
    try:
        li, ci = nib.load(lbp), nib.load(ctp)
        if li.shape != ci.shape or not np.allclose(li.affine, ci.affine, atol=1e-3):
            return dict(case_id=cid, status='GRID_MISMATCH')
        lab = np.asarray(li.dataobj).astype(np.int16)
        if (lab == 28).any():
            return dict(case_id=cid, status='HAS_LESION_LABEL', lesion_vox=int((lab == 28).sum()))
        p = np.isin(lab, (17, 18, 19, 20))
        miss = [k for k, v in NEED.items() if not (lab == v).any()]
        if not p.any() or miss:
            return dict(case_id=cid, status='MISSING_STRUCTURE', missing=(['gland'] if not p.any() else []) + miss)
        ct = np.asarray(ci.dataobj).astype(np.float32)
        sp = [float(s) for s in li.header.get_zooms()[:3]]
        a = lab == 3
        ahu = float(np.median(ct[a])) if a.sum() > 100 else None
        flag = M.hu_phase_flag(phase, ahu)
        return dict(case_id=cid, status='PHASE_HU_DISAGREES' if flag else 'ELIGIBLE', ct=str(ctp), label=str(lbp), phase=phase,
                    phase_hu_flag=flag, spacing_mm=sp, z_mm=sp[2], aorta_HU=ahu, pancreas_HU=float(np.median(ct[p])),
                    pancreas_fat=float((ct[p] < -20).mean()), gland_ml=float(p.sum() * np.prod(sp) / 1000),
                    vessel_vox={k: int((lab == v).sum()) for k, v in NEED.items()})
    except Exception as e:
        return dict(case_id=cid, status='ERROR', error=repr(e))


def build(out, nproc=16, limit=None):
    rows = M.load(_site.inp('pants_metadata'))
    img, labd = _site.inp('pants_images'), _site.inp('pants_labels')
    keep, image_only = M.healthy_train_hosts(rows, labd, img)
    ph = {r['case_id']: r['phase'] for r in rows}
    assert not any(M.is_test(c) for c in keep)
    items = [(c, str(img / c / 'ct.nii.gz'), str(labd / c / 'combined_labels.nii.gz'), ph[c]) for c in sorted(keep)]
    if limit: items = items[:limit]
    with Pool(nproc) as p:
        res = list(p.imap(describe, items, chunksize=2))
    st = {}
    for r in res: st[r['status']] = st.get(r['status'], 0) + 1
    elig = [r for r in res if r['status'] == 'ELIGIBLE']
    mix = {ph: sum(1 for r in elig if r['phase'] == ph) for ph in ('Non-contrast', 'Arterial', 'Venous', 'Delay')}
    doc = dict(schema='fieldca-hosts-v1', metadata=_site.inp('pants_metadata').name, eligible_phase_mix=mix,
               rule='official TRAIN (PanTS_00000001-00009000), metadata tumor?==0, labelled, no lesion voxel, gland+aorta+CA+SMA+veins present',
               counts=dict(metadata_rows=len(rows), train_tumour_free=sum(1 for r in rows if r['tumor'] is False and not M.is_test(r['case_id'])),
                           labelled_with_ct=len(keep), image_only_or_missing=len(image_only), checked=len(res), status=st),
               rows=res)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(doc, indent=1))
    print(json.dumps(doc['counts']))
    return doc


if __name__ == '__main__':
    build(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 16, int(sys.argv[3]) if len(sys.argv) > 3 else None)
