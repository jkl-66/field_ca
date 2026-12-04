"""Contact-interface metrics of one prediction directory vs the 151-case TEST GT (8-class remap of PanTS labels).
Per case: interface.metrics (band Dice, cw_recall, cw_false; 2 mm) + contact_tol.contact_metrics (1.5 mm wall-to-wall tolerance)
+ tumour Dice. Summary = mean over cases where each metric is defined (cw_recall*: GT contact wall present; cw_false*:
predicted contact wall present) with a 2000-sample bootstrap CI.
Predictions must be 8-class label maps on the GT grid (CA 1, SMA 2, veins 3, tumour 7), <case_id>.nii.gz.
usage: eval_contact.py PRED_DIR OUT.json [NPROC] [--labels28]   (--labels28: predictions are 28-class PanTS labels -> remapped)"""
import json, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import nibabel as nib

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fieldca import site  # noqa: E402
from fieldca.metrics import angle_metrics as am  # noqa: E402
from fieldca.metrics import interface as IV  # noqa: E402
from fieldca.metrics import contact_tol as CT  # noqa: E402

PRED = None
L28 = False


def one(c):
    cid = c['case_id']
    try:
        native, zooms, _, aff = am.load_label(c['label'])
        sp = np.asarray(zooms, float); gt = am.remap_native(native)
        pi = nib.load(str(PRED / (cid + '.nii.gz')))
        grid = None
        if c.get('ct'):                         # CT grid is the reference (fieldca.io.grid rules; nothing dropped silently)
            from fieldca.io.grid import on_ct_grid
            p, _, grid = on_ct_grid(pi, nib.load(c['label']), nib.load(c['ct']))
            p = np.asarray(p).astype(np.int16)
        else:
            assert pi.shape == gt.shape and np.allclose(pi.affine, aff, atol=1e-3), 'geometry'
            p = np.asarray(pi.dataobj).astype(np.int16)
        if L28:
            p = am.remap_native(p)
        IV.SRC = {'X': None}
        iv = IV.metrics({'GT': gt, 'X': p}, sp)
        x = iv['X']
        return cid, dict(status='OK', grid=grid, gt_contact_wall_vox=iv['gt_contact_wall_vox'], cw_recall=x.get('cw_recall'),
                         cw_false=x.get('cw_false'), band_dice=x['band']['dice'] if iv['gt_contact_wall_vox'] > 0 else None,
                         t_dice=x['all']['dice'], **{k: v for k, v in CT.contact_metrics(gt, p, sp).items() if k.endswith('_tol')})
    except Exception as e:
        return cid, dict(status='ERROR', error=repr(e))


def boot(x, rng, n=2000):
    x = np.asarray([v for v in x if v is not None], float)
    if len(x) < 2: return None
    b = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)]
    return [float(x.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5)), int(len(x))]


if __name__ == '__main__':
    PRED, out = Path(sys.argv[1]), Path(sys.argv[2])
    nproc = int(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[3].isdigit() else 8
    L28 = '--labels28' in sys.argv
    cases = json.loads(site.inp('test_set').read_text())['cases']
    with Pool(nproc) as p:
        res = dict(p.imap_unordered(one, cases, chunksize=1))
    rng = np.random.default_rng(0)
    ok = [v for v in res.values() if v['status'] == 'OK']
    summ = {m: boot([v.get(m) for v in ok], rng) for m in ('cw_recall', 'cw_false', 'cw_recall_tol', 'cw_false_tol', 'band_dice', 't_dice')}
    summ['n_ok'], summ['n_error'] = len(ok), len(res) - len(ok)
    out.write_text(json.dumps(dict(pred_dir=str(PRED), summary=summ, cases=res), default=float))
    print(json.dumps(summ))
