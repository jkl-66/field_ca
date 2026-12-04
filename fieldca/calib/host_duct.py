"""Stage C (2026-12-05): which ELIGIBLE hosts have a duct label usable for duct-aware placement (P7). Measurement only.
Per host: duct voxels (label 21), 26-connected components, and the longest component's extent along the head (19) -> tail
(20) centroid axis (mm; the P7 / iso_signs axis). A host is usable when that extent >= MIN_PATH_MM (params.P7_MIN_DUCT_PATH_MM).
usage: python -m fieldca.calib.host_duct OUT.json [NPROC]"""
import json, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np

from fieldca import site as _site


def _host(h):
    import nibabel as nib
    from scipy import ndimage as ndi
    try:
        img = nib.load(h['label']); lab = np.asarray(img.dataobj).astype(np.uint8); sp = np.asarray(img.header.get_zooms()[:3], float)
        d = lab == 21
        r = dict(case_id=h['case_id'], phase=h['phase'], duct_vox=int(d.sum()), n_comp=0, path_mm=0.0)
        head, tail = lab == 19, lab == 20
        if not d.any() or head.sum() < 20 or tail.sum() < 20: return r
        ax = np.argwhere(tail).mean(0) * sp - np.argwhere(head).mean(0) * sp; ax /= max(np.linalg.norm(ax), 1e-6)
        cc, n = ndi.label(d, np.ones((3, 3, 3))); r['n_comp'] = int(n)
        best = 0.0
        for i in range(1, n + 1):
            p = (np.argwhere(cc == i) * sp) @ ax
            best = max(best, float(p.max() - p.min()))
        r['path_mm'] = best
        return r
    except Exception as e:
        return dict(case_id=h['case_id'], error=repr(e))


def main(out, nproc=16):
    H = [h for h in json.loads(Path(_site.work('hosts', 'HOSTS.json')).read_text())['rows'] if h['status'] == 'ELIGIBLE']
    with Pool(nproc) as p:
        R = p.map(_host, H, chunksize=4)
    ok = [r for r in R if 'error' not in r]
    pm = np.array([r['path_mm'] for r in ok])
    res = dict(method=__doc__.split('usage')[0], n=len(ok), errors=[r for r in R if 'error' in r], rows=R,
               duct_vox_q=[float(np.percentile([r['duct_vox'] for r in ok], q)) for q in (5, 25, 50, 75, 95)],
               path_mm_q=[float(np.percentile(pm, q)) for q in (5, 25, 50, 75, 95)],
               usable_at={str(t): int((pm >= t).sum()) for t in (5, 10, 20, 30, 40)})
    Path(out).parent.mkdir(parents=True, exist_ok=True); Path(out).write_text(json.dumps(res, indent=1))
    print('hosts', len(ok), 'no duct', sum(r['duct_vox'] == 0 for r in ok), 'duct vox q5..q95', res['duct_vox_q'], 'path mm q5..q95', res['path_mm_q'])
    print('usable at path >= t mm', res['usable_at'])
    for ph in ('Non-contrast', 'Arterial', 'Venous'):
        pp = np.array([r['path_mm'] for r in ok if r['phase'] == ph])
        print(ph, 'n', len(pp), {t: int((pp >= t).sum()) for t in (10, 20, 30)})


if __name__ == '__main__':
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 16)
