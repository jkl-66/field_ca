"""Attenuation classes from the TRAIN delta distribution, with the per-class render settings and gate descriptors.

Definitions (all from TRAIN; nothing hand-set except the physical fluid threshold):
  phase        official metadata 'ct phase' of the case (Non-contrast / Arterial / Venous / Delay). Delay is pooled with
               Venous when it has < 10 TRAIN lesions (both are post-arterial phases; stated in the output). Cases whose aorta
               HU disagrees with the metadata phase (pants_metadata.hu_phase_flag) are excluded and counted. Every class
               definition, quantile and sign is per phase; nothing is pooled ACROSS phases (a class x phase cell with < 10
               TRAIN lesions is not generated in that phase).
  delta        ring - lesion median HU (lesion_calib operator, GEN_V5 LESION_CALIB; ring = pancreas 1-5 mm outside)
  iso cut      c(phase, size bin) = 95th percentile of |delta| of the SAME operator on pseudo-lesions in tumour-free TRAIN
               pancreases of that phase (fieldca.calib.lesion_signs null): a lesion with |delta| <= c is not separable from
               normal parenchyma by its mean HU. Size bins tiny < 0.5 ml, small 0.5-2 ml, large >= 2 ml; a bin with < 30
               null pseudo-lesions uses the phase-pooled cut.
  cyst         frac_lt20 >= 0.5: most lesion voxels at fluid density (water 0 HU; 20 HU = upper bound of simple fluid used
               throughout the legacy pipeline). Physical prior; checked before the delta classes.
  hypo / hyper delta > c / delta < -c;  iso |delta| <= c;  unclassified: no ring (lesion outside the gland) -> reported.
Per class x phase: delta / HU / volume / sphericity quantiles, location shares, edge fits (psf_fit operator, rms < 0.2),
texture (grain_ratio, sd_ratio), edge_grad, bulge, duct_near; per class: TRAIN counts per size bin x contact grade
(case-level geometry cell from prior_encase: none / abut / encase, deepest over CA/SMA/veins).
Iso visibility signs: lesion minus null (same phase) median difference with bootstrap CI; a sign is SHOWN when the CI
excludes 0. Case-level signs (duct_max_mm, gland_ml, tail_p90_mm): iso-lesion cases vs tumour-free cases.
Cells with < 10 TRAIN lesions are listed (pooling rule applied by fieldca.gen.categories, see docs/DESIGN.md).
usage: python -m fieldca.calib.attenuation OUT.json"""
import glob, json, sys
from pathlib import Path
import numpy as np

from fieldca import site as _site
from fieldca.calib.geometry_targets import case_grades, geometry_cell, boot_ci, wilson

Q21 = np.linspace(0, 100, 21)
SIZE_BINS = (('tiny', 0.0, 0.5), ('small', 0.5, 2.0), ('large', 2.0, 1e9))
CLASSES = ('hypo', 'iso', 'hyper', 'cyst')
PHASES = ('Non-contrast', 'Arterial', 'Venous')
MIN_NULL_BIN, MIN_CELL = 30, 10
FLUID_FRAC = 0.5


def size_bin(ml):
    return next(n for n, lo, hi in SIZE_BINS if lo <= ml < hi)


def q(x):
    x = [v for v in x if v is not None and np.isfinite(v)]
    return dict(n=len(x), quantiles=[float(v) for v in np.percentile(x, Q21)] if len(x) >= 5 else None,
                median=float(np.median(x)) if x else None)


def diff_ci(a, b, n=2000, seed=0):
    a = np.asarray([v for v in a if v is not None and np.isfinite(v)], float)
    b = np.asarray([v for v in b if v is not None and np.isfinite(v)], float)
    if len(a) < 5 or len(b) < 5: return dict(n_lesion=int(len(a)), n_null=int(len(b)), diff=None, lo=None, hi=None, shown=None)
    rng = np.random.default_rng(seed)
    bs = [np.median(a[rng.integers(0, len(a), len(a))]) - np.median(b[rng.integers(0, len(b), len(b))]) for _ in range(n)]
    lo, hi = float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
    return dict(n_lesion=int(len(a)), n_null=int(len(b)), lesion_median=float(np.median(a)), null_median=float(np.median(b)),
                diff=float(np.median(a) - np.median(b)), lo=lo, hi=hi, shown=bool(lo > 0 or hi < 0))


def load_signs(pat):
    out = {}
    for f in sorted(glob.glob(pat)):
        out.update(json.loads(Path(f).read_text())['cases'])
    return out


def train_rows():
    """TRAIN lesion rows with phase, class, size bin and contact grade (the inputs of every attenuation statistic); shared
    with fieldca.calib.lesion_targets so both use exactly the same lesions and class assignment."""
    from fieldca.io import pants_metadata as M
    meta = {r['case_id']: r for r in M.load(_site.inp('pants_metadata'))}
    sd = _site.inp('signs_dir')
    LES, NUL = load_signs(str(sd / 'LESION_*.json')), load_signs(str(sd / 'NULL_*.json'))
    G = case_grades(json.loads(_site.inp('prior_raw').read_text()))
    cal = [r for r in json.loads(_site.inp('lesion_calib').read_text()) if r.get('split') == 'train' and 'error' not in r]
    sig = {(c, r['comp']): r for c, v in LES.items() if v.get('status') == 'OK' for r in v['lesions']}
    # phase pooling rule
    ph_raw = [meta.get(r['case'], {}).get('phase') for r in cal]
    pool_delay = ph_raw.count('Delay') < MIN_CELL
    PH = lambda c: (lambda p: 'Venous' if (p == 'Delay' and pool_delay) else p)(meta.get(c, {}).get('phase'))
    # null rows (pseudo-lesions) per phase / size bin
    nflag = {c: M.hu_phase_flag(meta.get(c, {}).get('phase'), v['case'].get('aorta_HU')) for c, v in NUL.items() if v.get('status') == 'OK'}
    null = [dict(r, phase=PH(c)) for c, v in NUL.items() if v.get('status') == 'OK' and not nflag.get(c)
            for r in v['lesions'] if r.get('delta') is not None]
    cut = {}
    for ph in PHASES + (('Delay',) if not pool_delay else ()):
        a = [abs(r['delta']) for r in null if r['phase'] == ph]
        pooled = float(np.percentile(a, 95)) if len(a) >= MIN_NULL_BIN else None
        cut[ph] = dict(pooled=pooled, n_null=len(a), by_size={})
        for b, lo, hi in SIZE_BINS:
            ab = [abs(r['delta']) for r in null if r['phase'] == ph and lo <= r['ml'] < hi]
            cut[ph]['by_size'][b] = dict(n_null=len(ab), cut=float(np.percentile(ab, 95)) if len(ab) >= MIN_NULL_BIN else pooled,
                                         source='bin' if len(ab) >= MIN_NULL_BIN else 'phase_pooled')

    def classify(r):
        if r.get('frac_lt20') is not None and r['frac_lt20'] >= FLUID_FRAC: return 'cyst'
        ph = PH(r['case'])
        if r.get('delta') is None or ph not in cut: return 'unclassified'
        c = cut[ph]['by_size'][size_bin(r['ml'])]['cut']
        if c is None: return 'unclassified'
        return 'hypo' if r['delta'] > c else ('hyper' if r['delta'] < -c else 'iso')

    rows, mism, flagged = [], [], []
    for r in cal:
        if M.hu_phase_flag(meta.get(r['case'], {}).get('phase'), r.get('aorta_HU')):
            flagged.append(r['case']); continue                     # metadata phase vs aorta HU disagree: not calibrated
        s = sig.get((r['case'], r['comp']), {})
        if s and s.get('delta') is not None and r.get('delta') is not None and abs(s['delta'] - r['delta']) > 1e-6:
            mism.append((r['case'], r['comp']))   # operator / component-numbering check against GEN_V5 lesion_calib
        g = G.get(r['case'])
        cell = geometry_cell(g) if g else None
        rows.append(dict(r, phase=PH(r['case']), cls=classify(r), size=size_bin(r['ml']),
                         grade=None if cell is None else cell.split('_')[0], cell=cell, signs=s))
    return dict(rows=rows, cut=cut, null=null, LES=LES, NUL=NUL, nflag=nflag, meta=meta, flagged=flagged, mism=mism,
                pool_delay=pool_delay, PH=PH, M=M)


def main(out):
    T = train_rows()
    rows, cut, null, LES, NUL, nflag, meta, flagged, mism, pool_delay, PH, M = (T[k] for k in (
        'rows', 'cut', 'null', 'LES', 'NUL', 'nflag', 'meta', 'flagged', 'mism', 'pool_delay', 'PH', 'M'))
    res = dict(rule=dict(iso_cut='95th pct |delta| of tumour-free TRAIN pseudo-lesions, per phase x size bin',
                         cyst='frac_lt20 >= %.1f' % FLUID_FRAC, delay_pooled_with_venous=pool_delay,
                         size_bins=SIZE_BINS, min_cell=MIN_CELL, min_null_bin=MIN_NULL_BIN),
               n_lesions=len(rows), n_null_pseudo=len(null), n_signs_joined=sum(1 for r in rows if r['signs']),
               delta_operator_mismatch=dict(n=len(mism), examples=mism[:10]), iso_cut=cut, counts={}, cells_lt10=[], classes={},
               phase_hu_flag=dict(rule='pants_metadata.hu_phase_flag (Non-contrast with aorta >= 100 HU, contrast phase with aorta < 100 HU)',
                                  train_lesions_excluded=len(flagged), train_cases_excluded=len(set(flagged)),
                                  null_cases_excluded=sum(1 for v in nflag.values() if v), null_cases_unchecked=sum(1 for v in nflag.values() if v is None)),
               phase_mix=dict(train_tumour_cases={ph: len({r['case'] for r in rows if r['phase'] == ph}) for ph in PHASES + ('Delay',)},
                              train_lesions={ph: sum(1 for r in rows if r['phase'] == ph) for ph in PHASES + ('Delay',)},
                              healthy_null_cases={ph: sum(1 for c, v in NUL.items() if v.get('status') == 'OK' and not nflag.get(c) and PH(c) == ph)
                                                  for ph in PHASES + ('Delay',)}))
    # counts phase x class x size x grade (all generator calibration is conditioned on phase)
    res['counts_phase'] = {}
    for ph in PHASES:
        res['counts_phase'][ph] = {}
        for c in CLASSES + ('unclassified',):
            res['counts_phase'][ph][c] = {b: {str(gr): sum(1 for r in rows if r['phase'] == ph and r['cls'] == c and r['size'] == b and r['grade'] == gr)
                                              for gr in ('none', 'abut', 'encase', None)} for b, _, _ in SIZE_BINS}
            n_pc = sum(1 for r in rows if r['phase'] == ph and r['cls'] == c)
            if c != 'unclassified' and n_pc < MIN_CELL:
                res['cells_lt10'].append(dict(phase=ph, cls=c, n=n_pc, rule='class not generated in this phase'))
    # counts class x size x grade
    for c in CLASSES + ('unclassified',):
        res['counts'][c] = {}
        for b, _, _ in SIZE_BINS:
            res['counts'][c][b] = {gr: sum(1 for r in rows if r['cls'] == c and r['size'] == b and r['grade'] == gr)
                                   for gr in ('none', 'abut', 'encase', None)}
            res['counts'][c][b] = {str(k): v for k, v in res['counts'][c][b].items()}
            for gr in ('none', 'abut', 'encase'):
                n = res['counts'][c][b][gr]
                if n < MIN_CELL and c != 'unclassified':
                    res['cells_lt10'].append(dict(cls=c, size=b, grade=gr, n=n))
    res['counts_by_phase'] = {c: {ph: sum(1 for r in rows if r['cls'] == c and r['phase'] == ph) for ph in PHASES + ('Delay', None)}
                              for c in CLASSES + ('unclassified',)}
    res['counts_by_phase'] = {c: {str(k): v for k, v in d.items()} for c, d in res['counts_by_phase'].items()}
    # per-class descriptors
    null_by_ph = {ph: [r for r in null if r['phase'] == ph] for ph in PHASES}
    healthy_case = {c: v['case'] for c, v in NUL.items() if v.get('status') == 'OK'}
    for c in CLASSES:
        R = [r for r in rows if r['cls'] == c]
        d = dict(n=len(R), by_phase={})
        for ph in PHASES:
            P = [r for r in R if r['phase'] == ph]
            S = [r['signs'] for r in P if r['signs']]
            ef = [s.get('edge_tumour|pancreas') for s in S]
            ef = [e for e in ef if e and e['rms'] < 0.2]
            d['by_phase'][ph] = dict(
                n=len(P), delta=q([r['delta'] for r in P]), HU_med=q([r['HU_med'] for r in P]), ml=q([r['ml'] for r in P]),
                sphericity=q([r.get('sphericity') for r in P]),
                loc={k: sum(1 for r in P if r.get('loc') == k) for k in ('head', 'body', 'tail', 'other', 'outside')},
                grain_ratio=q([s.get('grain_ratio') for s in S]), sd_ratio=q([s.get('sd_ratio') for s in S]),
                edge_grad=q([s.get('edge_grad') for s in S]), bulge=q([s.get('bulge') for s in S]),
                duct_near_mm=q([s.get('duct_near_mm') for s in S]),
                edge_fit=dict(n=len(ef), sigma=q([e['sigma'] for e in ef]), x0=q([e['x0'] for e in ef])))
            if c in ('iso', 'hypo', 'hyper'):
                N = null_by_ph[ph]
                d['by_phase'][ph]['signs_vs_null'] = {k: diff_ci([s.get(k) for s in S], [n.get(k) for n in N])
                                                      for k in ('grain_ratio', 'sd_ratio', 'edge_grad', 'bulge', 'duct_near_mm')}
        SA = [r['signs'] for r in R if r['signs']]
        efa = [s.get('edge_tumour|pancreas') for s in SA]; efa = [e for e in efa if e and e['rms'] < 0.2]
        # REPORT ONLY (cross-phase): never read by the generator, render or QC
        d['all_phases_report_only'] = dict(n=len(R), delta=q([r['delta'] for r in R]), HU_med=q([r['HU_med'] for r in R]), ml=q([r['ml'] for r in R]),
                        sphericity=q([r.get('sphericity') for r in R]), grain_ratio=q([s.get('grain_ratio') for s in SA]),
                        sd_ratio=q([s.get('sd_ratio') for s in SA]), edge_grad=q([s.get('edge_grad') for s in SA]),
                        bulge=q([s.get('bulge') for s in SA]), edge_fit=dict(n=len(efa), sigma=q([e['sigma'] for e in efa]),
                                                                              x0=q([e['x0'] for e in efa])))
        # case-level signs per phase: cases whose largest lesion is of this class vs tumour-free cases of the same phase
        big = {}
        for r in rows:
            if r['case'] not in big or r['ml'] > big[r['case']]['ml']: big[r['case']] = r
        for ph in PHASES:
            cases = [k for k, r in big.items() if r['cls'] == c and r['phase'] == ph and LES.get(k, {}).get('status') == 'OK']
            hc = [x for x in healthy_case if not nflag.get(x) and PH(x) == ph]
            d['by_phase'][ph]['case_signs_vs_healthy'] = {k: diff_ci([LES[x]['case'].get(k) for x in cases], [NUL[x]['case'].get(k) for x in hc])
                                                          for k in ('duct_max_mm', 'gland_ml', 'tail_p90_mm')}
            d['by_phase'][ph]['n_cases'] = len(cases)
        res['classes'][c] = d
    psf = lambda V, ph: q([v['case']['psf_aorta'].get('sigma') for k, v in V.items() if v.get('status') == 'OK' and v['case'].get('psf_aorta')
                           and PH(k) == ph and not M.hu_phase_flag(meta.get(k, {}).get('phase'), v['case'].get('aorta_HU'))])
    res['psf_aorta_sigma'] = {ph: dict(lesion_cases=psf(LES, ph), healthy=psf(NUL, ph)) for ph in PHASES}
    Path(out).write_text(json.dumps(res, indent=1))
    Path(out).with_suffix('.txt').write_text(report(res))
    print(report(res))


def report(res):
    L = ['ATTENUATION CLASSES (TRAIN lesions n=%d; null pseudo-lesions n=%d; Delay pooled with Venous: %s)' % (
        res['n_lesions'], res['n_null_pseudo'], res['rule']['delay_pooled_with_venous']),
         'signs joined %d; delta operator mismatches vs LESION_CALIB: %d' % (res['n_signs_joined'], res['delta_operator_mismatch']['n'])]
    for ph, c in res['iso_cut'].items():
        L.append('iso cut %-12s pooled %s (null n=%d) | %s' % (ph, _r(c['pooled']), c['n_null'],
                 ' '.join('%s %s(n=%d,%s)' % (b, _r(v['cut']), v['n_null'], v['source']) for b, v in c['by_size'].items())))
    L.append('phase/HU check: %s' % json.dumps(res['phase_hu_flag']))
    L.append('phase mix: %s' % json.dumps(res['phase_mix']))
    L.append('counts phase x class (size tiny/small/large; each none/abut/encase/no-prior):')
    for ph, d in res['counts_phase'].items():
        for c, v in d.items():
            L.append('  %-12s %-12s n=%4d  ' % (ph, c, sum(sum(x.values()) for x in v.values())) +
                     ' | '.join('%s %s' % (b, '/'.join(str(x[k]) for k in ('none', 'abut', 'encase', 'None'))) for b, x in v.items()))
    L.append('counts class x size x grade, all phases (none/abut/encase/no-prior):')
    for c, d in res['counts'].items():
        L.append('  %-12s ' % c + ' | '.join('%s %s' % (b, '/'.join(str(v[k]) for k in ('none', 'abut', 'encase', 'None'))) for b, v in d.items()))
    L.append('counts by phase: ' + json.dumps(res['counts_by_phase']))
    for c, d in res['classes'].items():
        L.append('== %s (n=%d)' % (c, d['n']))
        for ph, p in d['by_phase'].items():
            if not p['n']: L.append('   %-12s n=0' % ph); continue
            L.append('   %-12s n=%3d delta med %s ml med %s sph med %s edge sigma %s x0 %s (n=%d) grain %s sd %s' % (
                ph, p['n'], _r(p['delta']['median']), _r(p['ml']['median']), _r(p['sphericity']['median']),
                _r(p['edge_fit']['sigma']['median']), _r(p['edge_fit']['x0']['median']), p['edge_fit']['n'],
                _r(p['grain_ratio']['median']), _r(p['sd_ratio']['median'])))
            for k, v in (p.get('signs_vs_null') or {}).items():
                L.append('        sign %-12s lesion-null %s [%s, %s] n=%s/%s shown=%s' % (k, _r(v['diff']), _r(v['lo']), _r(v['hi']), v['n_lesion'], v['n_null'], v['shown']))
            for k, v in (p.get('case_signs_vs_healthy') or {}).items():
                L.append('        case sign %-12s class-healthy %s [%s, %s] n=%s/%s shown=%s' % (k, _r(v['diff']), _r(v['lo']), _r(v['hi']), v['n_lesion'], v['n_null'], v['shown']))
    L.append('aorta|fat PSF sigma per phase (lesion cases / healthy): ' + ', '.join('%s %s/%s' % (ph, _r(v['lesion_cases']['median']), _r(v['healthy']['median'])) for ph, v in res['psf_aorta_sigma'].items()))
    L.append('cells < 10: ' + ', '.join('/'.join(str(x.get(k)) for k in ('phase', 'cls', 'size', 'grade') if k in x) + '=%d' % x['n'] for x in res['cells_lt10']))
    return '\n'.join(L) + '\n'


def _r(x):
    return None if x is None else round(float(x), 3)


if __name__ == '__main__':
    main(sys.argv[1])
