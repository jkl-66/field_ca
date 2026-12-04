"""C7 QC: per-case checks and the cohort gate. Every descriptor is computed with the code that produced the TRAIN target.

Per case (case_qc):
  render       status RENDERED; forward model construction check (intrinsic median within 1 HU of its target); fat-like
               voxels inside the lesion label <= 0.060 (C6 render gate); the IMAGE delta (cyst HU_med) inside the TRAIN
               class x phase x SIZE-BIN q5-q95 (lesion_targets.image_by_size), gated where that bin has >= 10 lesions
  class        the lesion_signs operators on the synthetic lesion (grain_ratio, sd_ratio, edge_grad, bulge) inside the TRAIN
               class x HOST-phase 5-95 % range; delta inside the class definition (iso: |delta| <= cut of the host phase / size
               bin); host metadata phase == slot phase (hard)
  extent       label = image extent, against the TRAIN reference (fieldca.calib.extent_targets, EXTENT_TARGETS.json:
               real TRAIN labels, extent2 operator, tumour-pancreas interface). One normalised profile per case, 0.5 mm
               bins of signed distance to the label surface:
                 image_fill    (host - final) / (host - final in the core); sign-agnostic, used when the lesion has a
                               pancreas interface and |core difference| >= 8 HU and is not iso (hypo, hyper, cyst)
                 model_o       the render's own intensity field, occupancy o (render qc.occupancy_profile = fraction of
                               the intended lesion contrast), for iso lesions (their contrast is within the parenchymal
                               spread, so host - final measures host heterogeneity, not the lesion) and for lesions
                               without a pancreas interface or with < 8 HU core difference (tiny lesions)
               PASS: outer-ring fill >= TRAIN q25; every outside bin within 3 mm <= TRAIN q75 of that bin; |fill| <= 0.02
               beyond 3 mm (C6 T5 applied per case). The other profiles (image_fill, model_o, texture_diff =
               |final - host| / core) are judged by the same rule and reported (extent.report_only), not gated.
               Report only: outer ring vs TRAIN q95, max_changed_dist_mm, o_min_in_mask.
  labels       28-class round trip with the official model dataset.json; edit rules (labels28.check_edit)
  fov / duct   (v3, hard) lesion bbox >= max(5 mm, 2 slices) from every volume face; no duct voxel (21) enclosed by the lesion
               (3D holes; TRAIN 0.2 %); duct inside the 3 mm closing envelope reported (TRAIN 7.1 %) (fieldca.gen.fov_duct)
Cohort gate (cohort_gate): fieldca.calib.cuff_analysis.analyse on every accepted case + cuff_summary.cohort (the TRAIN code);
per vessel and descriptor PASS when the synthetic 95 % CI overlaps the TRAIN 95 % CI; contact prevalence compared after the
compensating sampling weights (weighted share of cases with shell contact vs TRAIN 460/868). r_contact / r_far per vessel x
grade (grade = E_max tau 2 mm of the synthetic mask): synthetic pair-median CI vs TRAIN (GEOMETRY_TARGETS
r_contact_over_far_by_grade). Host vessels are never dilated or narrowed (narrowing off on TRAIN evidence), so this row
tests whether host anatomy at the contact site reproduces the TRAIN ratio."""
import json
from pathlib import Path
import numpy as np
import nibabel as nib

from fieldca import site as _site
from fieldca.place import params as P
from fieldca.gen import labels28 as L28
from fieldca.gen import fov_duct as FD
from fieldca.calib import lesion_signs as LS
from fieldca.calib.attenuation import size_bin
from scipy import ndimage as ndi
from fieldca.gen.render_c7 import outer_depth

DELTA_TOL, FAT_MAX = 6.0, 0.060     # fieldca.qc.render_gate (C6 build gate)
E2_BINS = np.arange(-4.0, 4.01, 0.5)   # fieldca.qc.extent2.BINS


def rng_ok(x, qs):
    return None if (x is None or qs is None) else bool(qs[1] <= x <= qs[19])


def image_extent(ct, host, lab, sp, cls):
    """fieldca.qc.extent2.one on (final, host) with the contrast test made sign-agnostic (|host - final in core| >= 8 HU)
    so hyper lesions are measured too; same crop (10 mm), same signed distance, same pancreas-interface selection, same
    core / ring definitions. Adds texture_diff = median |final - host| per bin / median |final - host| in the core.
    Without a pancreas interface the texture profile uses every interface except lesion-vessel (render occupancy rule)."""
    t = lab == P.TUMOUR
    zz = np.argwhere(t); mm = np.ceil(10 / np.asarray(sp)).astype(int)
    lo = np.maximum(zz.min(0) - mm, 0); hi = np.minimum(zz.max(0) + 1 + mm, t.shape)
    sl = tuple(slice(a, b) for a, b in zip(lo, hi))
    M, C, H, L = t[sl], ct[sl].astype(np.float64), host[sl], lab[sl]
    din, iin = ndi.distance_transform_edt(M, sampling=sp, return_indices=True)
    dout = ndi.distance_transform_edt(~M, sampling=sp)
    sd = np.where(M, -din, dout)
    pan_out = np.isin(L, P.PANC) & ~M
    opp_pan = np.where(M, pan_out[tuple(iin)], pan_out)
    V = np.isin(L, P.VASC_PROTECT)
    opp_ves = np.where(M, V[tuple(iin)], V)
    core = M & (sd <= -3.0)
    if core.sum() < 20: core = M & (sd <= -1.5)
    sur = pan_out & (sd >= 2) & (sd <= 4)
    outer = M & (din <= outer_depth(sp))       # extent2: sd in (-1, 0]; identical for spacing < 1 mm, empty at >= 1 mm
    interface = core.sum() >= 20 and sur.sum() >= 30 and (opp_pan & outer).sum() >= 30
    if core.sum() < 20: core = M & (sd <= np.median(sd[M]))
    D = H - C; A = np.abs(D); dc = float(np.median(D[core])); ac = float(np.median(A[core]))
    if cls == 'iso':
        src, why = 'model_o', 'iso: lesion contrast is within the parenchymal spread, host - final measures host heterogeneity'
    elif not interface:
        src, why = 'model_o', 'no pancreas interface (extent2 rule: core >= 20, surround >= 30, ring >= 30 voxels)'
    elif abs(dc) < 8.0:
        src, why = 'model_o', 'core difference < 8 HU (extent2 contrast floor)'
    else:
        src, why = 'image_fill', 'pancreas interface and core difference >= 8 HU'
    sel = opp_pan if interface else ~opp_ves
    fill, tex = [], []
    for a, b in zip(E2_BINS[:-1], E2_BINS[1:]):
        m = sel & (sd > a) & (sd <= b)
        fill.append(float(np.median(D[m]) / dc) if m.sum() >= 10 and abs(dc) >= 1 else None)
        tex.append(float(np.median(A[m]) / ac) if m.sum() >= 10 and ac > 0 else None)
    ring = sel & outer
    big = ring.sum() >= 10
    return dict(source=src, source_reason=why, pancreas_interface=bool(interface), core_diff_HU=dc, core_absdiff_HU=ac, n_core=int(core.sum()),
                n_ring=int(ring.sum()), fill=fill, fill_outer_ring=float(np.median(D[ring]) / dc) if big and abs(dc) >= 1 else None,
                texture=tex, texture_outer_ring=float(np.median(A[ring]) / ac) if big and ac > 0 else None)


def extent_verdict(prof, ring, ext):
    """TRAIN rule (EXTENT_TARGETS.json rule): inside = outer-ring fill >= TRAIN q25; outside = fill in every bin centred
    0-3 mm outside <= TRAIN q75 of that bin; beyond = |fill| <= T5 for bins centred > 3 mm. A missing bin (fewer than
    10 voxels in the selection) is not judged and is listed."""
    r = ext['rule']; q = {b['x_mm']: b['q'] for b in ext['fill_per_bin']}
    v = dict(outer_ring=ring, inside_min=r['inside_min'], inside_q95_report=r['inside_max'], fails=[], not_judged=[])
    v['inside_ok'] = ring is not None and ring >= r['inside_min']
    if not v['inside_ok']:
        v['fails'].append('outer_ring %s < %.3f' % (None if ring is None else round(ring, 3), r['inside_min']))
    v['outside_ok'] = True; v['beyond_report'] = {}
    for x, f in zip(ext['bins_mm'], prof or [None] * len(ext['bins_mm'])):
        if x <= 0:
            continue
        if f is None:
            v['not_judged'].append(x); continue
        if x <= r['beyond_mm']:
            lim = (q.get(x) or {}).get('75')
            if lim is None:
                v['not_judged'].append(x)
            elif f > lim:
                v['outside_ok'] = False; v['fails'].append('+%.2f mm fill %.3f > TRAIN q75 %.3f' % (x, f, lim))
        else:
            v['beyond_report'][x] = f          # C6 T5 is a cohort-mean criterion: cohort_t5() over all cases of a run
    if prof is None:
        v['outside_ok'] = False; v['fails'].append('no profile')
    return v


def cohort_t5(rows, limit=0.02):
    """C6 acceptance T5 exactly as C6 defined it (fieldca.qc.accept): the MEAN over the run's cases of the gating fill
    profile in each bin beyond 3 mm, |mean| <= 0.02. Not applied per case: the TRAIN hypo x Arterial edge fit
    (sigma 2.42 mm, n 36) itself leaves 3.4 % of the contrast at +3.25 mm, so a per-case 0.02 would be stricter than the
    TRAIN-measured blur of that phase."""
    per = {}
    for r in rows:
        for v in ((r.get('extent') or {}).get('verdicts') or {}).values():
            for x, f in (v.get('beyond_report') or {}).items():
                per.setdefault(float(x), []).append(f)
    means = {x: float(np.mean(fs)) for x, fs in sorted(per.items())}
    return dict(n_cases=len(rows), mean_fill_beyond_3mm=means, limit=limit, pass_=bool(means) and all(abs(m) <= limit for m in means.values()))


_LF = {}


def label_fill_check(ct, lab, sp, cls, phase):
    from fieldca import site as _s
    from fieldca.calib import label_fill as LF
    if 'tr' not in _LF:
        f = _s.inp('label_fill_train')
        _LF['tr'] = json.loads(Path(f).read_text()) if Path(f).exists() else None
    tr = _LF['tr']
    if tr is None: return None
    key = '%s|%s' % (cls, phase)
    q1, cell = tr['tumour_q1'].get(key), (tr['cells'].get(key) or {}).get('frac_lt_q1') or {}
    m = lab == P.TUMOUR
    z = np.argwhere(m); lo = np.maximum(z.min(0) - 3, 0); hi = np.minimum(z.max(0) + 4, m.shape)
    sl = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
    S = ndi.gaussian_filter(np.asarray(ct, np.float32)[sl], [1.0 / x for x in sp])
    r = LF.lesion_ops(S, lab[sl], m[sl], sp, float(tr['band_mm']), np.random.default_rng(0))
    deep = r.pop('deep_sample', None); r.pop('sample', None)
    if q1 is None: return dict(r, ok=None, reason='no TRAIN q1')
    r['frac_lt_q1'] = float((S[m[sl]] < q1).mean()); r['q1'] = q1
    if deep: r['frac_deep_lt_q1'] = float((np.asarray(deep) < q1).mean())
    if cell.get('n', 0) < 10 or 'q5_q95' not in cell: return dict(r, ok=None, reason='TRAIN cell n < 10', train=cell)
    lo_, hi_ = cell['q5_q95']
    return dict(r, train=cell, ok=bool(lo_ <= r['frac_lt_q1'] <= hi_))


def case_qc(d, att, dataset_json, ext, lt):
    d = Path(d)
    meta = json.loads((d / 'meta_v2.json').read_text()); rend = json.loads((d / 'render_v2.json').read_text())
    slot = meta['slot']; cls = slot['att_class']
    out = dict(case=d.name, cat=slot['cat'], att_class=cls, checks={})
    ck = out['checks']
    ck['rendered'] = rend.get('status') == 'RENDERED'
    if not ck['rendered']:
        out['pass'] = False; return out
    cal, qc = rend['calibration'], rend['qc']
    # forward model: the intrinsic lesion value is set (not solved for an image target); construction check only
    img = cal.get('image')
    if img:     # image-target render (plan_c7.image_draw): the class-operator statistic hits the TRAIN draw within 1 HU
        ck['image_target_ok'] = bool(img.get('image_target_reached')) and not img.get('image_contrast_clamped')
        out['image_target'] = img
    else:
        ck['intrinsic_ok'] = cal.get('intrinsic_achieved_HU') is not None and abs(cal['intrinsic_achieved_HU'] - cal['intrinsic_target_HU']) <= 1.0
    ck['fat_in_label_ok'] = rend['fat_inside_tumour_label'] <= FAT_MAX
    li = nib.load(str(d / 'label_v2.nii.gz')); lab = np.asarray(li.dataobj).astype(np.int16)
    host = np.asarray(nib.load(meta['host_label']).dataobj).astype(np.int16)
    # report-only (no gate; stage C CHOICE, no HU fluid exclusion at growth): share of the tumour label whose HOST 1 mm-smoothed
    # HU is below 20 (a swallowed fluid pocket would show here)
    _m = lab == P.TUMOUR
    if _m.any():
        from scipy import ndimage as _ndi
        _z = np.argwhere(_m); _lo = np.maximum(_z.min(0) - 3, 0); _hi = np.minimum(_z.max(0) + 4, _m.shape)
        _sl = tuple(slice(int(x), int(y)) for x, y in zip(_lo, _hi))
        _h = np.asarray(nib.load(meta['host_ct']).dataobj)[_sl].astype(np.float32)
        _sp = tuple(float(x) for x in nib.load(meta['host_ct']).header.get_zooms()[:3])
        out['label_host_below20_frac'] = float((_ndi.gaussian_filter(_h, [1.0 / x for x in _sp])[_m[_sl]] < 20).mean())
    absorbed = np.zeros(lab.shape, bool)               # voxels absorbed by the no-holes rule (grow writes absorbed.npz)
    if (d / 'absorbed.npz').exists():
        absorbed.flat[np.load(d / 'absorbed.npz')['idx']] = True
    duct_ok = np.zeros(lab.shape, bool)                # P7 dilated duct lumen (grow writes duct_dilated.npz)
    if (d / 'duct_dilated.npz').exists():
        duct_ok.flat[np.load(d / 'duct_dilated.npz')['idx']] = True
    rt = L28.round_trip(lab, dataset_json); ed = L28.check_edit(host, lab, extra_ok=absorbed, duct_ok=duct_ok)
    ck['labels28_round_trip'] = rt['ok']; ck['label_edit_ok'] = ed['ok']
    out['labels28'] = rt
    # v3 label rules (fieldca.gen.fov_duct): FOV margin of the lesion bbox; no duct voxel left inside the lesion extent
    sp0 = tuple(float(s) for s in li.header.get_zooms()[:3]); m0 = lab == P.TUMOUR
    fo, fov = FD.fov_ok(m0, sp0) if m0.any() else (False, None)
    left = FD.duct_in_extent(m0, lab, sp0) if m0.any() else np.zeros(1, bool)
    ck['fov_margin_ok'] = fo; ck['duct_inside_ok'] = not bool(left.any())
    # USER RULE 2026-12-03 (hard): no 3D hole, per-slice 2D holes only protected vessel, one 26-connected component
    ck['host_z_ok'] = bool(sp0[2] <= P.MAX_HOST_Z_MM)                 # no z partial-volume model yet (params.MAX_HOST_Z_MM)
    out['host_z_mm'] = float(sp0[2])
    hs = FD.hole_stats(m0, lab) if m0.any() else None
    ck['no_holes_ok'] = bool(hs is not None and FD.label_ok(hs))
    out['holes'] = hs; out['absorbed_vox'] = int(absorbed.sum())
    out['fov'] = fov; out['duct_left_vox'] = int(left.sum())
    out['duct_envelope_vox'] = int(FD.duct_envelope(m0, lab, sp0).sum()) if m0.any() else 0   # report (TRAIN 7.1 % of lesions > 0)
    # class descriptors with the TRAIN operators
    ct = np.asarray(nib.load(str(d / 'ct_v2.nii.gz')).dataobj).astype(np.float32)
    sp = tuple(float(s) for s in li.header.get_zooms()[:3])
    sl, C, L, G_, lap, grad, D, case = LS.case_arrays(ct, lab, sp)
    m = L == P.TUMOUR
    ops = LS.lesion_ops(C, L, m, sp, D, G_, lap, grad) if m.sum() >= 3 else {}
    out['descriptors'] = ops
    ph = meta.get('host_phase')
    ph = 'Venous' if (ph == 'Delay' and att['rule']['delay_pooled_with_venous']) else ph
    ck['phase_matches_slot'] = ph == slot.get('phase')
    out['phase'] = ph
    a = att['classes'][cls]['by_phase'].get(ph) or {}           # TRAIN class x HOST phase only (never another phase)
    for k in ('grain_ratio', 'sd_ratio', 'edge_grad', 'bulge'):
        ck['%s_in_train_range' % k] = rng_ok(ops.get(k), (a.get(k) or {}).get('quantiles'))
    cut = att['iso_cut'].get(ph, {}).get('by_size', {}).get(size_bin(float(m.sum() * np.prod(sp) / 1000)), {}).get('cut')
    dl = ops.get('delta')
    # image statistics vs SIZE-MATCHED TRAIN image statistics (lesion_calib operator, same class x phase x size bin):
    # gated where the TRAIN bin has >= 10 lesions, otherwise reported (a blurred small lesion is compared only with
    # lesions of its own size)
    ml = float(m.sum() * np.prod(sp) / 1000); sb = size_bin(ml)
    ib = ((lt['image_by_size'].get(cls) or {}).get(ph) or {}).get(sb) or {}
    key = 'HU_med' if cls == 'cyst' else 'delta'
    qs = (ib.get(key) or {}).get('quantiles'); val = ops.get(key)
    rng5 = [qs[1], qs[19]] if qs else None
    in_rng = None if (val is None or rng5 is None) else bool(rng5[0] <= val <= rng5[1])
    cdef = None
    if dl is not None and cut is not None:
        cdef = {'hypo': dl > cut, 'hyper': dl < -cut, 'iso': abs(dl) <= cut,
                'cyst': bool((C[m] < 20).mean() >= 0.5)}[cls]      # attenuation.FLUID_FRAC rule
    out['image_vs_train_size'] = dict(size_bin=sb, ml=ml, n_train=ib.get('n', 0), gated=bool(ib.get('usable')), stat=key,
                                      value=val, train_q5_q95=rng5, in_range=in_rng, class_definition=cdef,
                                      frac_lt20=float((C[m] < 20).mean()))
    if ib.get('usable'):
        ck['image_stat_in_train_size_range'] = in_rng
        ck['class_definition_ok'] = cdef
    out['iso_cut'] = cut
    hct = np.rint(np.asarray(nib.load(meta['host_ct']).dataobj, dtype=np.float64))
    ex = image_extent(ct, hct, lab, sp, cls)
    op = qc.get('occupancy_profile') or {}
    ev = [('image_fill', ex['fill'], ex['fill_outer_ring'])] if ex['source'] == 'image_fill' else \
         [('model_o', op.get('fill'), op.get('fill_outer_ring'))]
    out['extent'] = dict(image=ex, model_o=op, source=ev[0][0], verdicts={}, report_only={},
                         max_changed_dist_mm=qc.get('max_changed_dist_mm'), o_min_in_mask=qc.get('o_min_in_mask'))
    for name, prof, ring in ev:
        out['extent']['verdicts'][name] = extent_verdict(prof, ring, ext)
    # the other profiles, judged by the same rule but not gating (why: image_extent source_reason)
    rep = [('model_o', op.get('fill'), op.get('fill_outer_ring')), ('image_fill', ex['fill'], ex['fill_outer_ring']),
           ('texture_diff', ex['texture'], ex['texture_outer_ring'])]
    for name, prof, ring in rep:
        if name not in out['extent']['verdicts'] and prof is not None:
            out['extent']['report_only'][name] = extent_verdict(prof, ring, ext)
    ck['extent_inside_ok'] = all(v['inside_ok'] for v in out['extent']['verdicts'].values())
    ck['extent_outside_ok'] = all(v['outside_ok'] for v in out['extent']['verdicts'].values())
    # label fill (stage C, 2026-12-05; fieldca.calib.label_fill, one operator with TRAIN): share of ALL label voxels whose 1 mm-
    # smoothed rendered HU lies below the TRAIN tumour-voxel q1 of the class x phase; must lie inside the TRAIN per-lesion q5-q95
    # of the same operator (cell n >= 10, else not judged). The deep-only share (beyond the PSF band) is reported: it did not
    # catch pilot_c S0006, whose unfilled fat lies inside the band. Closes the fat-side blind spot of
    # the extent verdict (tumour-pancreas interface only) and of fat_in_label_ok (final < -30 HU over the whole label).
    lf = label_fill_check(ct, lab, sp, cls, meta['slot']['phase'])
    if lf is not None:
        out['label_fill'] = lf
        if P.LABEL_FILL_HARD: ck['label_fill_ok'] = lf['ok']
        else: out['label_fill_report_only'] = lf['ok']
    hard = [k for k in ('rendered', 'intrinsic_ok', 'image_target_ok', 'fat_in_label_ok', 'label_fill_ok', 'extent_inside_ok', 'extent_outside_ok',
                        'labels28_round_trip', 'label_edit_ok', 'class_definition_ok', 'image_stat_in_train_size_range',
                        'phase_matches_slot', 'fov_margin_ok', 'duct_inside_ok', 'no_holes_ok', 'host_z_ok') if k in ck]
    out['pass'] = bool(all(ck[k] for k in hard if ck[k] is not None))
    out['hard_checks'] = hard
    return out


def cohort_gate(run, att, geo, weights=None):
    from multiprocessing import Pool
    from fieldca.calib import cuff_analysis as CA
    from fieldca.calib import cuff_summary as CS
    from fieldca.calib import geometry_targets as GT
    run = Path(run)
    items, grade = [], {}
    for d in sorted((run / 'cases').glob('S*')):
        if not (d / 'ct_v2.nii.gz').exists(): continue
        meta = json.loads((d / 'meta_v2.json').read_text())
        items.append((d.name, str(d / 'ct_v2.nii.gz'), str(d / 'label_v2.nii.gz'), None, meta['host_label']))
        mf = meta.get('measured_final') or meta.get('measured') or {}
        # grade per vessel from the synthetic mask's E_max at tau 2 mm (angle_sdf, the operator of prior_encase on TRAIN)
        grade[d.name] = {{'vein': 'veins'}.get(k, k): ('none' if not v.get('emax_tau2') else 'abut' if v['emax_tau2'] <= 180 else 'encase')
                         for k, v in mf.items() if isinstance(v, dict)}
    with Pool(8) as p:
        cs = dict(p.map(CA.analyse, items, chunksize=1))
    syn = CS.cohort(cs, 'syn')
    train = json.loads(_site.inp('cuff_summary').read_text())['cohort']['TRAIN']
    rows = {}
    for vn in ('CA', 'SMA', 'veins'):
        for k in ('cuff_att_ge5', 'cuff_det_ge5', 'contact_len', 'shell_c', 'r_contact_over_far'):
            a, b = syn[vn].get(k, {}), train[vn].get(k, {})
            lo_a, hi_a = a.get('lo'), a.get('hi'); lo_b, hi_b = b.get('lo'), b.get('hi')
            ov = None if None in (lo_a, hi_a, lo_b, hi_b) else bool(lo_a <= hi_b and lo_b <= hi_a)
            rows['%s.%s' % (vn, k)] = dict(syn=a, train=b, ci_overlap=ov)
    # r_contact / r_far per vessel x grade: host vessel geometry is kept unchanged (narrowing off); the descriptor still has
    # to fall in the TRAIN distribution. pass = synthetic pair-median CI overlaps the TRAIN one (same code, same grade rule)
    for vn in ('CA', 'SMA', 'veins'):
        for gr in ('abut', 'encase'):
            x = [v['vessels'][vn]['r_contact'] / v['vessels'][vn]['r_far'] for k, v in cs.items() if v.get('status') == 'OK'
                 and grade.get(k, {}).get(vn) == gr and v.get('vessels', {}).get(vn, {}).get('n_contact_st', 0) > 0
                 and v['vessels'][vn].get('r_contact') and v['vessels'][vn].get('r_far')]
            a = GT.boot_ci(x); b = geo['vessel'][vn]['r_contact_over_far_by_grade'][gr]['median_ci']
            ov = None if None in (a['lo'], a['hi'], b['lo'], b['hi']) else bool(a['lo'] <= b['hi'] and b['lo'] <= a['hi'])
            tq = geo['vessel'][vn]['r_contact_over_far_by_grade'][gr]['quantiles']
            rows['%s.r_contact_over_far.%s' % (vn, gr)] = dict(syn=a, train=b, ci_overlap=ov,
                                                               syn_median_in_train_q25_q75=None if a['est'] is None or not tq else bool(tq[5] <= a['est'] <= tq[15]))
    w = weights or {}
    tot = sum(w.get(k, 1.0) for k in cs if cs[k].get('status') == 'OK')
    con = sum(w.get(k, 1.0) for k, v in cs.items() if v.get('status') == 'OK' and any(v.get('vessels', {}).get(vn, {}).get('n_contact_st', 0) > 0 for vn in ('CA', 'SMA', 'veins')))
    rows['any_contact_weighted_share'] = dict(syn=con / tot if tot else None, train=train['any_vessel']['contact_cases'] / train['n_cases_tumour'])
    res = dict(n_cases=len(cs), rows=rows, all_overlap=all(v.get('ci_overlap') for v in rows.values() if v.get('ci_overlap') is not None))
    (run / 'COHORT_GATE.json').write_text(json.dumps(dict(res, cases=cs), default=float))
    return res
