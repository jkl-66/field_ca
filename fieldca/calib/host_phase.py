"""Per-host phase / fat / slice measurements (HOST_PHASE.json). usage: python -m fieldca.calib.host_phase OUT.json"""
import json
from pathlib import Path
from multiprocessing import Pool
import numpy as np, nibabel as nib
import sys
from fieldca import site as _site
def one(r):
    try:
        lab = np.asarray(nib.load(r['label']).dataobj).astype(np.int16); ct = np.asarray(nib.load(r['ct']).dataobj).astype(np.float32)
        sp = nib.load(r['label']).header.get_zooms()[:3]
        a = lab == 3; p = np.isin(lab, (17, 18, 19, 20))
        return dict(case=r['case_id'], manifest_phase=r.get('phase'), aorta_HU=float(np.median(ct[a])) if a.sum() > 100 else None,
                    pancreas_HU=float(np.median(ct[p])) if p.any() else None, pancreas_fat=float((ct[p] < -20).mean()) if p.any() else None, z_mm=float(sp[2]))
    except Exception as e:
        return dict(case=r['case_id'], error=repr(e))


def main(out, nproc=16):
    rows = json.loads(_site.inp('host_manifest').read_text())['rows']
    with Pool(nproc) as pool: res = pool.map(one, rows, chunksize=2)
    Path(out).write_text(json.dumps(res, indent=1)); print('DONE', len(res), sum('error' in r for r in res))
    return res


if __name__ == '__main__':
    main(sys.argv[1])
