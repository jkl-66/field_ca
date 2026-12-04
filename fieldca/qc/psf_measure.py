"""Edge spread of synthetic lesions at the tumour|pancreas (and tumour|fat) interface, measured exactly as on real TRAIN (psf_fit_v8.edge).
usage: psf_measure_syn.py RUN_DIR [RUN_DIR ...]   -> prints per run: n, median sigma, median x0 (and writes RUN/PSF_MEASURE.json)"""
import importlib.util, json, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import nibabel as nib

from fieldca.calib import psf_fit as PF


def one(d):
    try:
        li = nib.load(str(d / 'label_v2.nii.gz')); lab = np.asarray(li.dataobj).astype(np.int16)
        sp = tuple(float(s) for s in li.header.get_zooms()[:3])
        ct = np.asarray(nib.load(str(d / 'ct_v2.nii.gz')).dataobj).astype(np.float32)
        r = PF.edge(ct, lab, lab == 28, np.isin(lab, PF.PANC), sp, 3.0)
        f = PF.edge(ct, lab, lab == 28, lab == 0, sp, 3.0, need_fat=True)
        out = dict(r, z=sp[2]) if r else {}
        out['fat'] = f
        return d.name, out
    except Exception as e:
        return d.name, dict(error=repr(e))


if __name__ == '__main__':
    for run in sys.argv[1:]:
        ds = sorted(p for p in Path(run).glob('cases/S*') if (p / 'ct_v2.nii.gz').exists())
        with Pool(8) as pool:
            res = dict(pool.map(one, ds))
        f = [v for v in res.values() if v and 'sigma' in v and v['rms'] < 0.2]
        ff = [v['fat'] for v in res.values() if v and v.get('fat') and v['fat']['rms'] < 0.2]
        s = dict(run=run, n=len(f), n_cases=len(ds), sigma_median=float(np.median([v['sigma'] for v in f])) if f else None,
                 sigma_q25_q75=[float(x) for x in np.percentile([v['sigma'] for v in f], [25, 75])] if f else None,
                 x0_median=float(np.median([v['x0'] for v in f])) if f else None,
                 fat_n=len(ff), fat_sigma_median=float(np.median([v['sigma'] for v in ff])) if ff else None,
                 fat_x0_median=float(np.median([v['x0'] for v in ff])) if ff else None)
        (Path(run) / 'PSF_MEASURE.json').write_text(json.dumps(dict(summary=s, cases=res), indent=1))
        print(json.dumps(s), flush=True)
