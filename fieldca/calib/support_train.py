"""Stage C (2026-12-04): TRAIN measurements behind the growth-support rules and the duct-obstruction model (P7). PanTS TRAIN
lesion cases only (attenuation.train_rows; label anomaly targets_table.LABEL_ANOMALIES excluded). Measurement only.

Per case (crop: pancreas 17-21 + lesions, +30 mm): S = 1 mm Gaussian-smoothed HU (the build_fields smoothing).
  parenchyma  17-20, >= 2 mm inside the gland, >= 10 mm from any lesion: S quantiles q1 / q5 (the host's own lower tail)
  duct        label 21: share of S below the case's parenchyma q5 / q1
Per lesion (26-connected component of 28):
  tumour S    up to 3000 random voxels (solid classes -> pooled per phase q1 / q99 = the soft-tissue range)
  surface     outside face-neighbour shell (6-connected dilation minus lesion): label shares; for label-0 shell voxels the
              S distribution and the shares above 0 HU and within -160..0 HU
  cyst core   voxels >= 1.5 mm deep: share of S below the case's parenchyma q5 / q1
  duct (hypo, iso)  head (19) -> tail (20) centroid axis as iso_signs.sign_ops; upstream = tail-ward. Calibre profile = 2 x
              max EDT of label 21 per 2.5 mm axial bin from the lesion's tail-ward end to +60 mm (and head-ward for the
              down side); duct_up_mm = max over 5-40 mm (the iso_signs operator); contact = label 21 in the lesion's
              26-dilation shell; lumen HU = median raw HU of upstream duct voxels with EDT >= 1 mm (centre of the lumen).
Aggregation: dilated = duct_up_mm > the TRAIN null pseudo-lesion q95 of the same phase (ISO_SIGNS_TRAIN null rows, same
operator); P(dilated | contact) and P(dilated | no contact) per class x phase with bootstrap CI; calibre and segment length
(consecutive bins from the lesion with calibre > the null q95) of dilated contact lesions; lumen HU per phase.
usage: python -m fieldca.calib.support_train OUT.json ISO_SIGNS_TRAIN.json [NPROC]"""
import json, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np

from fieldca import site as _site

PANC, DUCT, TUM = (17, 18, 19, 20), 21, 28
PHASES = ('Non-contrast', 'Arterial', 'Venous')
BIN_MM, PROF_MM = 2.5, 60.0


def _case(item):
    from scipy import ndimage as ndi
    from fieldca.calib import lesion_signs as LS
    cid, ctp, lbp, comps = item
    try:
        ct, lab, sp = LS.load(ctp, lbp)
        roi = np.isin(lab, PANC + (DUCT, TUM)); z = np.argwhere(roi); m = np.ceil(30 / np.asarray(sp)).astype(int)
        lo = np.maximum(z.min(0) - m, 0); hi = np.minimum(z.max(0) + 1 + m, lab.shape)
        sl = tuple(slice(a, b) for a, b in zip(lo, hi))
        C, L = ct[sl].astype(np.float32), lab[sl]
        S = ndi.gaussian_filter(C, [1.0 / x for x in sp])
        g = np.isin(L, PANC)
        par = g & (ndi.distance_transform_edt(L != TUM, sampling=sp) >= 10) & (ndi.distance_transform_edt(g, sampling=sp) >= 2) & (C > -50) & (C < 250)
        out = dict(case=cid, sp=list(sp), n_par=int(par.sum()))
        if par.sum() >= 100:
            out['par_q1'], out['par_q5'] = float(np.percentile(S[par], 1)), float(np.percentile(S[par], 5))
            d = L == DUCT
            out['n_duct'] = int(d.sum())
            if d.any():
                out['duct_below_q5'] = float((S[d] < out['par_q5']).mean()); out['duct_below_q1'] = float((S[d] < out['par_q1']).mean())
        cc, _ = ndi.label(L == TUM, np.ones((3, 3, 3)))
        K6 = ndi.generate_binary_structure(3, 1)
        head, tail = L == 19, L == 20
        ax = None
        if head.sum() >= 20 and tail.sum() >= 20:
            sp_ = np.asarray(sp); ax = np.argwhere(tail).mean(0) * sp_ - np.argwhere(head).mean(0) * sp_; ax = ax / max(np.linalg.norm(ax), 1e-6)
        duct = L == DUCT
        Dd = ndi.distance_transform_edt(duct, sampling=sp) if duct.any() else None
        rng = np.random.default_rng(0)
        les = {}
        for comp, cls in comps:
            M = cc == comp
            r = dict(cls=cls, ml=float(M.sum() * np.prod(sp) / 1000))
            v = S[M]; r['tum_S'] = [float(x) for x in (v if len(v) <= 3000 else rng.choice(v, 3000, replace=False))]
            shell = ndi.binary_dilation(M, K6) & ~M
            lb = L[shell]; r['shell_n'] = int(shell.sum())
            r['shell_label_share'] = {int(k): float(c) / len(lb) for k, c in zip(*np.unique(lb, return_counts=True))}
            s0 = S[shell & (L == 0)]
            if len(s0):
                r['shell0_q'] = [float(np.percentile(s0, q)) for q in (5, 25, 50, 75, 95)]
                r['shell0_gt0'] = float((s0 > 0).mean()); r['shell0_fatwin'] = float(((s0 >= -160) & (s0 <= 0)).mean())
            if cls == 'cyst' and 'par_q5' in out:
                core = M & (ndi.distance_transform_edt(M, sampling=sp) >= 1.5)
                if core.sum() >= 5:
                    r['cyst_below_q5'] = float((S[core] < out['par_q5']).mean()); r['cyst_below_q1'] = float((S[core] < out['par_q1']).mean())
            if cls in ('hypo', 'iso') and ax is not None and Dd is not None:
                r['duct_contact'] = bool((ndi.binary_dilation(M, np.ones((3, 3, 3))) & ~M & duct).any())
                r['duct_dist_mm'] = float(ndi.distance_transform_edt(~duct, sampling=sp)[M].min())
                gl = np.isin(L, PANC + (DUCT,)) | M
                sp_ = np.asarray(sp)
                Pg = np.argwhere(gl) * sp_ @ ax; Pm = np.argwhere(M) * sp_ @ ax
                gi = np.argwhere(gl); t_hi, t_lo = float(Pm.max()), float(Pm.min())
                nb = int(PROF_MM / BIN_MM)
                prof_up, prof_dn = [], []
                for k in range(nb):
                    for prof, sel in ((prof_up, (Pg > t_hi + k * BIN_MM) & (Pg <= t_hi + (k + 1) * BIN_MM)),
                                      (prof_dn, (Pg < t_lo - k * BIN_MM) & (Pg >= t_lo - (k + 1) * BIN_MM))):
                        idx = gi[sel]
                        vals = Dd[tuple(idx.T)] if len(idx) else np.zeros(0)
                        prof.append(float(2 * vals.max()) if len(vals) and vals.max() > 0 else None)
                r['prof_up'], r['prof_dn'] = prof_up, prof_dn
                band = gi[(Pg > t_hi + 5) & (Pg <= t_hi + 40)]
                if len(band) >= 20:
                    r['duct_up_mm'] = float(2 * Dd[tuple(band.T)].max())
                    lum = band[Dd[tuple(band.T)] >= 1.0]
                    if len(lum) >= 3: r['lumen_HU'] = float(np.median(C[tuple(lum.T)])); r['lumen_n'] = int(len(lum))
                bd = gi[(Pg < t_lo - 5) & (Pg >= t_lo - 40)]
                if len(bd) >= 20: r['duct_down_mm'] = float(2 * Dd[tuple(bd.T)].max())
            les[comp] = r
        out['lesions'] = les
        return out
    except Exception as e:
        return dict(case=cid, error=repr(e))


def boot(x, n=2000, seed=0, f=np.median):
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], float)
    if len(x) < 3: return dict(n=int(len(x)), value=float(f(x)) if len(x) else None)
    b = np.array([f(s) for s in np.random.default_rng(seed).choice(x, (n, len(x)))])
    return dict(n=int(len(x)), value=float(f(x)), ci95=[float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))])


def qs(x, q=(1, 5, 25, 50, 75, 95, 99)):
    x = np.asarray([v for v in x if v is not None], float)
    return dict(n=int(len(x)), q={str(k): float(np.percentile(x, k)) for k in q}) if len(x) else dict(n=0)


def main(out, iso_json, nproc=16):
    from fieldca.calib.attenuation import train_rows
    from fieldca.calib.targets_table import LABEL_ANOMALIES
    T = train_rows()
    MAN = {r['case_id']: r for r in json.loads(_site.inp('panvasc_manifest').read_text())['real_train']}
    by, ph = {}, {}
    for r in T['rows']:
        if r['case'] not in MAN or (r['case'], r['comp']) in LABEL_ANOMALIES or r['cls'] not in ('cyst', 'hypo', 'iso', 'hyper'): continue
        by.setdefault(r['case'], []).append((r['comp'], r['cls'])); ph[r['case']] = r['phase']
    with Pool(nproc) as p:
        R = p.map(_case, [(c, MAN[c]['ct'], MAN[c]['label'], cs) for c, cs in sorted(by.items())], chunksize=1)
    ok = [r for r in R if 'error' not in r]
    for r in ok: r['phase'] = ph[r['case']]
    L = [dict(l, case=r['case'], phase=r['phase']) for r in ok for l in r['lesions'].values()]
    res = dict(method=__doc__.split('usage')[0], n_cases=len(ok), errors=[r['case'] for r in R if 'error' in r], support={}, fluid={}, duct={})
    for p_ in PHASES:
        sol = [l for l in L if l['phase'] == p_ and l['cls'] in ('hypo', 'iso', 'hyper')]
        tv = np.concatenate([np.asarray(l['tum_S']) for l in sol]) if sol else np.zeros(0)
        shares = {}
        for l in sol:
            for k, v in l['shell_label_share'].items(): shares.setdefault(k, []).append(v)
        res['support'][p_] = dict(n_lesions=len(sol), tumour_S=qs(tv), shell_label_share_median={k: float(np.median(v + [0.0] * (len(sol) - len(v))))
                                  for k, v in sorted(shares.items())},
                                  shell_label0_share=boot([l['shell_label_share'].get(0, 0.0) for l in sol]),
                                  shell0_gt0=boot([l.get('shell0_gt0') for l in sol]), shell0_fatwin=boot([l.get('shell0_fatwin') for l in sol]),
                                  shell0_S_median=qs([l['shell0_q'][2] for l in sol if 'shell0_q' in l]))
        cs = [r for r in ok if r['phase'] == p_ and 'par_q5' in r]
        res['fluid'][p_] = dict(n_cases=len(cs), par_q5=qs([r['par_q5'] for r in cs]), par_q1=qs([r['par_q1'] for r in cs]),
                                duct_below_q5=boot([r.get('duct_below_q5') for r in cs]), duct_below_q1=boot([r.get('duct_below_q1') for r in cs]),
                                cyst_below_q5=boot([l.get('cyst_below_q5') for l in L if l['phase'] == p_ and l['cls'] == 'cyst']),
                                cyst_below_q1=boot([l.get('cyst_below_q1') for l in L if l['phase'] == p_ and l['cls'] == 'cyst']))
    N = json.loads(Path(iso_json).read_text())['null']
    for p_ in PHASES:
        nv = [n['v'].get('duct_up_mm') for n in N if n['phase'] == p_ and n['v'].get('duct_up_mm') is not None]
        thr = float(np.percentile(nv, 95)) if len(nv) >= 20 else None
        res['duct'][p_] = dict(null_n=len(nv), null_q95_mm=thr, null_median_mm=float(np.median(nv)) if nv else None, classes={})
        if thr is None: continue
        for cls in ('iso', 'hypo'):
            ll = [l for l in L if l['phase'] == p_ and l['cls'] == cls and l.get('duct_up_mm') is not None]
            for l in ll:
                l['dilated'] = l['duct_up_mm'] > thr
                n_ = 0
                for v in l['prof_up']:
                    if v is not None and v > thr: n_ += 1
                    elif n_ or v is not None: break
                l['seg_len_mm'] = n_ * BIN_MM
            con = [l for l in ll if l['duct_contact']]; nco = [l for l in ll if not l['duct_contact']]
            dil = [l for l in con if l['dilated']]
            res['duct'][p_]['classes'][cls] = dict(
                n=len(ll), n_contact=len(con), p_dil_contact=boot([float(l['dilated']) for l in con], f=np.mean),
                p_dil_no_contact=boot([float(l['dilated']) for l in nco], f=np.mean),
                calibre_dilated_contact=qs([l['duct_up_mm'] for l in dil]), seg_len_dilated_contact=qs([l['seg_len_mm'] for l in dil]),
                lumen_HU_dilated=qs([l.get('lumen_HU') for l in ll if l['dilated'] and l.get('lumen_HU') is not None]),
                report_only=bool(len(con) < 10))
            # bins: 'contact' = duct label in the 26-shell (distance one voxel); the rest by centre distance, non-contact only
            d_ = {'contact': [float(l['dilated']) for l in con]}
            for b_, lo_, hi_ in (('0-2', 0.0, 2.0), ('2-5', 2.0, 5.0), ('>5', 5.0, 1e9)):
                d_[b_] = [float(l['dilated']) for l in nco if l.get('duct_dist_mm') is not None and lo_ <= l['duct_dist_mm'] < hi_]
            res['duct'][p_]['classes'][cls]['p_dil_by_dist'] = {k: boot(v, f=np.mean) for k, v in d_.items()}
    res['lesions'] = [{k: v for k, v in l.items() if k != 'tum_S'} for l in L]
    Path(out).write_text(json.dumps(res, indent=1, default=float))
    for p_ in PHASES:
        s, f_ = res['support'][p_], res['fluid'][p_]
        print('%s support: tumour S q1 %s q99 %s (n les %d) | shell label shares %s | label0 shell share %s, of which >0 HU %s, in -160..0 %s, median S %s' % (
            p_, _g(s['tumour_S'], '1'), _g(s['tumour_S'], '99'), s['n_lesions'], {k: round(v, 3) for k, v in s['shell_label_share_median'].items()},
            _b(s['shell_label0_share']), _b(s['shell0_gt0']), _b(s['shell0_fatwin']), _g(s['shell0_S_median'], '50')))
        print('%s fluid: parenchyma q5 median %s (q1 %s), n cases %d | duct below own q5 %s, below q1 %s | cyst core below q5 %s, below q1 %s' % (
            p_, _g(f_['par_q5'], '50'), _g(f_['par_q1'], '50'), f_['n_cases'], _b(f_['duct_below_q5']), _b(f_['duct_below_q1']),
            _b(f_['cyst_below_q5']), _b(f_['cyst_below_q1'])))
        d = res['duct'][p_]
        print('%s duct: null q95 %s mm (median %s, n %d)' % (p_, d['null_q95_mm'], d['null_median_mm'], d['null_n']))
        for cls, c in d['classes'].items():
            print('   %s n %d contact %d | P(dil|contact) %s | P(dil|no contact) %s | calibre %s | length %s | lumen HU %s%s' % (
                cls, c['n'], c['n_contact'], _b(c['p_dil_contact']), _b(c['p_dil_no_contact']), _q3(c['calibre_dilated_contact']),
                _q3(c['seg_len_dilated_contact']), _q3(c['lumen_HU_dilated']), ' REPORT-ONLY' if c['report_only'] else ''))
            print('      P(dil) by lesion-duct distance', {k: _b(v) for k, v in c['p_dil_by_dist'].items()})
    print('errors', res['errors'])


def _g(d, k):
    return '-' if not d.get('n') else '%.1f' % d['q'][k]


def _b(d):
    if d.get('value') is None: return '-'
    return ('%.3f [%.3f, %.3f] n%d' % (d['value'], *d['ci95'], d['n'])) if 'ci95' in d else '%.3f n%d' % (d['value'], d['n'])


def _q3(d):
    return '-' if not d.get('n') else '%.1f / %.1f / %.1f n%d' % (d['q']['25'], d['q']['50'], d['q']['75'], d['n'])


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 16)
