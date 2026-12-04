"""Stage A: one consolidated table "TRAIN targets the generator must hit" (measurement only, PanTS TRAIN).

Cells: class x phase x size bin (attenuation.size_bin: tiny < 0.5 ml, small 0.5-2, large >= 2), class / phase as in
fieldca.calib.attenuation.train_rows (shared with lesion_targets). Per cell and operator: n, median, bootstrap 95 % CI of
the median (2000), q5 / q95; a cell with n < 10 is REPORT-ONLY (no gate, no fit).
Operators (each the repo function named; synthetic cases are measured with the same function):
  image      lesion_calib / lesion_signs image delta = pancreas ring (1, 5] mm - whole-label median (cyst: HU_med)
  sd_ratio   lesion_signs sd_ratio (core sd / ring sd)
  core_par   interior.measure_lesion sd_core / sd_par (core at depth >= 5.59 mm; >= 20 core voxels)
  acf        interior.measure_lesion acf_fwhm_mm (same core)
  edge_grad  lesion_signs edge_grad (boundary-band gradient / ring gradient)
  step       boundary_rim step = inside (1.5-3 mm) - outside (1.5-3 mm), ml >= 0.5; 'paired' = real - same-scan placebo
  rough_oc   roughness rough_oc (in-plane open + close, radius 1 voxel), ml >= 0.5
Extent (extent2 interface fill) exists for one TRAIN cohort only (5-35 ml, delta >= 10 HU, contrast phase): listed once.
Iso visibility signs (iso - same-size null, fieldca.calib.iso_signs) listed per phase.
usage: python -m fieldca.calib.targets_table BOUNDARY_RIM_TRAIN.json ROUGHNESS_TRAIN.json ISO_SIGNS_TRAIN.json OUT.json"""
import json, sys
from pathlib import Path
import numpy as np

from fieldca import site as _site

CLASSES, PHASES, BINS = ('cyst', 'hypo', 'iso', 'hyper'), ('Non-contrast', 'Arterial', 'Venous'), ('tiny', 'small', 'large')
MIN_N = 10
LABEL_ANOMALIES = {('PanTS_00003161', 2)}     # not a lesion: 0.03 ml, HU median 824 (calcification / vessel fragment); DESIGN stage B
OPS = ('image', 'sd_ratio', 'core_par', 'acf', 'edge_grad', 'step', 'step_paired', 'rough_oc')


def stat(x, seed=0):
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], float)
    if not len(x): return dict(n=0)
    d = dict(n=int(len(x)), median=float(np.median(x)), q5=float(np.percentile(x, 5)), q95=float(np.percentile(x, 95)),
             report_only=bool(len(x) < MIN_N))
    if len(x) >= 5:
        b = np.median(np.random.default_rng(seed).choice(x, (2000, len(x))), 1)
        d['ci95'] = [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]
    return d


def main(rim_json, rough_json, iso_json, out):
    from fieldca.calib.attenuation import train_rows, size_bin
    T = train_rows()
    rows = [r for r in T['rows'] if r['cls'] in CLASSES and (r['case'], r['comp']) not in LABEL_ANOMALIES]
    key = lambda c, p, ml: (c, p, size_bin(ml))
    INT = {(l['case'], l['comp']): l for l in json.loads(_site.inp('interior_train').read_text())['lesions']}
    RIM = {(r['case'], r['comp']): r for r in json.loads(Path(rim_json).read_text())['rows'] if 'err' not in r}
    RGH = {(r['case'], r['comp']): r for r in json.loads(Path(rough_json).read_text())['rows'] if r.get('status') == 'ok'}
    vals = {}
    for r in rows:
        k = key(r['cls'], r['phase'], r['ml']); v = vals.setdefault(k, {o: [] for o in OPS}); s = r.get('signs') or {}
        v['image'].append(r.get('HU_med') if r['cls'] == 'cyst' else r.get('delta'))
        v['sd_ratio'].append(s.get('sd_ratio')); v['edge_grad'].append(s.get('edge_grad'))
        it = INT.get((r['case'], r['comp'])) or {}
        v['core_par'].append(it.get('sd_core_over_par')); v['acf'].append(it.get('acf_fwhm_mm'))
        b = RIM.get((r['case'], r['comp']))
        if b:
            v['step'].append(b['real'].get('step'))
            if b.get('placebo') and b['real'].get('step') is not None and b['placebo'].get('step') is not None:
                v['step_paired'].append(b['real']['step'] - b['placebo']['step'])
        g = RGH.get((r['case'], r['comp']))
        if g: v['rough_oc'].append(g['rough_oc'])
    cells = {'%s|%s|%s' % k: {o: stat(x) for o, x in v.items()} for k, v in sorted(vals.items())}
    for k, c in cells.items(): c['n_lesions'] = sum(1 for r in rows if '%s|%s|%s' % key(r['cls'], r['phase'], r['ml']) == k)
    ext = json.loads(_site.inp('extent_targets').read_text())
    iso = json.loads(Path(iso_json).read_text())['compare']
    res = dict(cells=cells, min_n=MIN_N, extent=dict(cohort=ext['cohort'], n_cases=ext['n_cases'], rule=ext['rule'],
               outer_ring_fill=ext['outer_ring_fill'], fill_per_bin=ext['fill_per_bin']),
               iso_signs={ph: {k: d[k]['diff'] for k in ('sd_core_over_par', 'acf_fwhm_mm', 'edge_grad', 'bulge', 'duct_up_mm',
                                                       'duct_up_minus_down_mm', 'thick_ratio')} for ph, d in iso.items()},
               operators=__doc__.split('Extent (')[0])
    Path(out).write_text(json.dumps(res, indent=1))
    md = markdown(res); Path(out).with_suffix('.md').write_text(md); print(md)


def fmt(d, nd=2):
    if not d.get('n'): return '-'
    s = ('%.' + str(nd) + 'f') % d['median']
    if d.get('ci95'): s += (' [%.' + str(nd) + 'f, %.' + str(nd) + 'f]') % tuple(d['ci95'])
    s += (' (%.' + str(nd) + 'f..%.' + str(nd) + 'f) n%d') % (d['q5'], d['q95'], d['n'])
    return s + (' r' if d['report_only'] else '')


def markdown(res):
    L = ['| class / phase / size | n | image delta (cyst HU_med) | sd_ratio | core/par | ACF mm | edge_grad | step real | step - placebo | rough_oc |',
         '|---|---|---|---|---|---|---|---|---|---|']
    for k, c in res['cells'].items():
        L.append('| %s | %d | %s | %s | %s | %s | %s | %s | %s | %s |' % (
            k.replace('|', ' / '), c['n_lesions'], fmt(c['image'], 1), fmt(c['sd_ratio']), fmt(c['core_par']), fmt(c['acf'], 1),
            fmt(c['edge_grad']), fmt(c['step'], 1), fmt(c['step_paired'], 1), fmt(c['rough_oc'], 3)))
    return '\n'.join(L)


if __name__ == '__main__':
    main(*sys.argv[1:5])
