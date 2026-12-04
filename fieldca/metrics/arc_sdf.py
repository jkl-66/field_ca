"""151 test cases: encasement angles with angle_sdf.py (shape-based SDF surfaces, re-centred + smoothed centreline, first exit,
resolution band) for GT and each prediction arm. Per vessel and tau: E_max total, E_max of the longest continuous arc,
E_max_lo / E_max_hi (half-voxel band), longitudinal extent > 180 deg, station of E_max.
usage: arc_sdf.py OUT_JSON NPROC ARM=PRED_DIR [...] [--opt sdf=1,recentre=1,smooth=1] [--smoke]"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np

from fieldca.metrics import angle_metrics as am
from fieldca.metrics import angle_sdf as AS
from fieldca.metrics.arc_ray import runs_circular, longest_station_run
from fieldca import site as _site

TE = _site.inp('test_set').parent
TAUS = [1.0, 2.0]
OPT = {}
NO_GT = False


def vessel(tm, vm, zooms):
    m, err = AS.vessel_angles(tm, vm, zooms, TAUS, OPT, return_detail=True)
    if m is None:
        return {'error': err}
    det = m.pop('_detail')
    out = dict(n_stations=m['n_stations'], n_branches=m['n_branches'], excluded=m['excluded_stations'])
    for k in ('%.1f' % t for t in TAUS):
        a, c = m[k]['A'], m[k]['contact']
        con = np.array([2.0 * max(runs_circular(r)) if r.any() else 0.0 for r in c])
        i = int(np.argmax(a))
        out[k] = dict(emax=m[k]['emax'], emax_lo=m[k]['emax_lo'], emax_hi=m[k]['emax_hi'], emax_contig=float(con.max()),
                      auec=m[k]['auec'], long_gt180_mm=longest_station_run(a > 180, det['groups'], det['ds']),
                      long_contact_mm=longest_station_run(a > 0, det['groups'], det['ds']),
                      at_vox=[round(float(x), 1) for x in det['stations'][i] / np.asarray(zooms)] if a.max() > 0 else None)
    return out


def one(args):
    c, arms = args
    cid = c['case_id']
    try:
        g, zooms, units, aff = am.load_label(c['label'])
        g = am.remap_native(g)
        src = [] if NO_GT else [('GT', g)]
        for arm, d in arms:
            p, pz, pu, paff = am.load_label(Path(d) / (cid + '.nii.gz'))
            if tuple(pz) != tuple(zooms) or not np.allclose(paff, aff, atol=1e-4):
                raise RuntimeError('geometry mismatch ' + arm)
            src.append((arm, p))
        out = {'zooms': list(zooms)}
        for arm, arr in src:
            tm = arr == am.TUMOR
            out[arm] = {name: vessel(tm, arr == lab, zooms) for lab, name in am.VESSELS.items()}
        return cid, dict(status='OK', **out)
    except Exception as e:
        import traceback
        return cid, dict(status='ERROR', error=repr(e), tb=traceback.format_exc()[-800:])


def main():
    global OPT, NO_GT
    NO_GT = '--no-gt' in sys.argv
    out_f, nproc = Path(sys.argv[1]), int(sys.argv[2])
    arms = [(a.split('=', 1)[0], a.split('=', 1)[1]) for a in sys.argv[3:] if '=' in a and not a.startswith('--')]
    for a in sys.argv:
        if a.startswith('--opt='):
            OPT = {kv.split('=')[0]: (bool(int(kv.split('=')[1])) if kv.split('=')[1].isdigit() else kv.split('=')[1]) for kv in a[6:].split(',')}
    cases = json.loads(_site.inp('test_set').read_text())['cases']
    if '--smoke' in sys.argv:
        cases = cases[:3]
    with Pool(nproc) as pool:
        res = dict(pool.imap_unordered(one, [(c, arms) for c in cases], chunksize=1))
    out_f.write_text(json.dumps(dict(method='angle_sdf', opt=dict(AS.DEFAULT, **OPT), taus=TAUS,
                                     arms=([] if NO_GT else ['GT']) + [a for a, _ in arms], cases=res)))
    print('ARCSDF_DONE', len(res), sum(1 for v in res.values() if v['status'] != 'OK'))


if __name__ == '__main__':
    main()
