"""Acceptance tests for the synth_v8 edge (lead, 2026-11-29); every number from the identical operator on REAL TRAIN.
Inputs per run: RUN/QA_EXTENT2.json (qa_extent2_v8.py; contains the real TRAIN reference cases too) and RUN/PSF_MEASURE.json.
Tests (synthetic median vs real TRAIN tumour|pancreas):
  (2nd revision, lead: T2/T3 contrast-matched = real TRAIN cases restricted to the synthetic interface-contrast range)
  T1 x50 median inside the real IQR
  T2 outer-ring contrast (1 - normalised outer-ring value): synthetic median inside the contrast-matched real IQR
  T3 share of synthetic cases below the contrast-matched real q25 <= 25 % + binomial slack (one-sided binomial p >= 0.05
     under p0 = 0.25); share reported with its Wilson 95 % CI
  T6 fat gate: share of synthetic fat-interface cases with fat-in-label > 0.060 (real TRAIN fat-interface q95) <= 5 % +
     binomial slack (one-sided binomial p >= 0.05 under p0 = 0.05); needs RUN/VESSEL_FAT.json (vessel_fat_ref_v8.py)
  T4 outside profile: per 0.5 mm band from 0 to 4 mm, synthetic median inside the real per-band IQR
  T5 added contrast beyond 3 mm (host-subtracted fill, bands 3-3.5 and 3.5-4 mm) |mean| <= 0.02
  info: erf-fit sigma / x0 (psf_measure_syn) vs TRAIN 1.77 / -1.47
usage: accept_v8.py RUN [RUN ...]"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.stats import binom


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def binom_ok(k, n, p0):
    pv = float(binom.sf(k - 1, n, p0))     # P(X >= k)
    return pv >= 0.05, pv

def accept_run(run):
    """Run T1-T6 on one run directory; writes RUN/ACCEPT.json and returns its content."""
    run = Path(run)
    J = json.loads((run / 'QA_EXTENT2.json').read_text())
    xc = np.array(J['summary']['bins_mm'])
    real = [c for c in J['cases'] if c.get('kind') == 'real_dark_5_35ml' and 'prof' in c]
    syn = [c for c in J['cases'] if c.get('kind') == 'syn_v8' and 'prof' in c]
    rx = np.array([c['x50'] for c in real if c['x50'] is not None]); sx = np.array([c['x50'] for c in syn if c['x50'] is not None])
    so = 1 - np.array([c['outer_ring'] for c in syn])
    scon = np.array([c['contrast'] for c in syn]); lo_c, hi_c = float(scon.min()), float(scon.max())
    realm = [c for c in real if lo_c <= c['contrast'] <= hi_c]
    ro = 1 - np.array([c['outer_ring'] for c in realm])
    rq = lambda a: np.percentile(a, [25, 50, 75])
    out = {}
    q = rq(rx); out['T1_x50'] = (bool(q[0] <= np.median(sx) <= q[2]), 'syn %.2f real %.2f [%.2f, %.2f]' % (np.median(sx), *q[[1, 0, 2]]))
    q = rq(ro); out['T2_outer_contrast_cm'] = (bool(q[0] <= np.median(so) <= q[2]), 'syn %.2f real(contrast %.0f-%.0f HU, n %d of %d) %.2f [%.2f, %.2f]' % (
        np.median(so), lo_c, hi_c, len(realm), len(real), *q[[1, 0, 2]]))
    k, n = int((so < q[0]).sum()), len(so); okb, pv = binom_ok(k, n, 0.25); w = wilson(k, n)
    out['T3_share_below_q25_cm'] = (bool(okb), '%d / %d = %.2f [95%% CI %.2f, %.2f] below matched real q25 %.2f; binomial p(>=k | 0.25) = %.3f' % (
        k, n, k / n, w[0], w[1], q[0], pv))
    RP = np.array([c['prof'] for c in real], float); SP = np.array([c['prof'] for c in syn], float)
    bands, ok = [], True
    for i in np.where((xc > 0) & (xc < 4))[0]:
        r = RP[:, i][np.isfinite(RP[:, i])]; s = SP[:, i][np.isfinite(SP[:, i])]
        if len(r) < 5 or len(s) < 3: continue
        lo, hi = np.percentile(r, [25, 75]); m = float(np.median(s)); good = lo <= m <= hi; ok &= good
        bands.append('%.2f:%.2f[%.2f,%.2f]%s' % (xc[i], m, lo, hi, '' if good else '!'))
    out['T4_outside_bands'] = (bool(ok), ' '.join(bands))
    F = np.array([c['fill'] for c in syn], float)
    far = [float(np.nanmean(F[:, i])) for i in np.where(xc > 3)[0]]
    out['T5_beyond_3mm'] = (bool(all(abs(v) <= 0.02 for v in far)), 'fill mean beyond 3 mm %s' % [round(v, 3) for v in far])
    vf = run / 'VESSEL_FAT.json'
    if vf.exists():
        V = json.loads(vf.read_text())
        fs = [c['fat_share'] for c in V['cases'] if c.get('kind', '').startswith('syn') and 'error' not in c and c.get('fat_interface')
              and Path(c['kind'][4:]).resolve() == run.resolve()]
        if fs:
            k, n = int((np.array(fs) > 0.060).sum()), len(fs); okb, pv = binom_ok(k, n, 0.05); w = wilson(k, n)
            out['T6_fat_gate'] = (bool(okb), '%d / %d fat-interface cases > 0.060 (%.2f [%.2f, %.2f]); median %.3f q95 %.3f (real 0.026 / 0.060); binomial p = %.3f' % (
                k, n, k / n, w[0], w[1], np.median(fs), np.percentile(fs, 95), pv))
    pm = run / 'PSF_MEASURE.json'
    if pm.exists():
        s = json.loads(pm.read_text())['summary']
        out['info_erf'] = (None, 'pancreas sigma %.2f x0 %.2f (n %d), TRAIN 1.77 / -1.47; fat sigma %s x0 %s (n %s)' % (
            s['sigma_median'], s['x0_median'], s['n'], s.get('fat_sigma_median'), s.get('fat_x0_median'), s.get('fat_n')))
    out['info_fill_outer_ring'] = (None, 'host-subtracted fill at the outer ring median %.2f, min %.2f' % (
        np.median([c['fill_outer_ring'] for c in syn]), np.min([c['fill_outer_ring'] for c in syn])))
    allok = all(v[0] for v in out.values() if v[0] is not None)
    print('==', run.name, 'n_syn', len(syn), 'ALL_PASS' if allok else 'FAIL')
    for k, (p, t) in out.items():
        print('   %-22s %-5s %s' % (k, '' if p is None else ('PASS' if p else 'FAIL'), t))
    (run / 'ACCEPT.json').write_text(json.dumps(dict(all_pass=allok, tests={k: dict(pass_=v[0], detail=v[1]) for k, v in out.items()}), indent=1))
    return dict(all_pass=allok, tests={k: dict(pass_=v[0], detail=v[1]) for k, v in out.items()})


if __name__ == '__main__':
    for _run in sys.argv[1:]:
        accept_run(_run)
