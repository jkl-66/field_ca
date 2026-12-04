"""C7 grow stage: the C6 field-CA growth (fieldca.place.grow, unchanged functions) with the C7 corrections.

What is reused unchanged: build_fields, seed_candidates, measure_v8, accept, ring_median, shape_stats, fill_label_holes,
FieldWrap growth (fieldca.field), host rules (fatty pancreas), label write-back rules (protected vessels never become lesion
except through the explicit vessel edits below).
C7 changes (each corrects a measured C6 error, docs/DESIGN.md section 'C6 errors'):
  E1 contact prevalence   'none' slots (legacy kind 'small': seed >= r + 1.5 mm from every vessel, no vessel touching)
                          are planned with the TRAIN share of non-contact lesions (fieldca.gen.plan_c7)
  E2/E3 cuffs             cuff descriptors of the accepted mask are computed with the TRAIN descriptor code
                          (fieldca.calib.cuff_analysis.analyse) and an attached / detached cuff >= 5 mm is rejected unless the
                          slot drew the TRAIN per-vessel cuff rate (allow_att_cuff / allow_det_cuff)
  E4 contact length       target-vessel contact_len (same code) must be <= the TRAIN q90 of that vessel
  E6 narrowing            the calibre is changed only for grades whose TRAIN per-pair median ratio CI lies below 1 with >= 10
                          pairs (GEOMETRY_TARGETS narrowing.apply); then by the TRAIN pair median (one value per grade), not
                          by draws from the noisy per-station distribution (C6 clipped ratios > 1, a one-sided bias)
  branch end              encase slots with occlude_end: target-vessel voxels inside the tumour envelope (3 mm closing of the
                          mask) become lesion and are rendered as lesion-replaced lumen (as C6 narrowed voxels); TRAIN rate
                          of encased pairs whose branch ends inside the tumour
  region                  seed restricted to the TRAIN location (head 19 / body 18 / tail 20) drawn in the plan; when the
                          drawn region has no valid seed on a host, it is redrawn from the TRAIN shares restricted to the
                          seed-feasible regions of that host (logged: region_redraws; never a silent fallback)
  acceptance (accept_c7)  every limit from TRAIN (fieldca.calib.lesion_targets, same operators on real lesions):
                          fat fraction <= q95 per contact grade; sphericity >= q5 per class x grade (phases pooled);
                          host ring median >= q5 of the phase; abutment angle >= TRAIN abut emax q5 of the target vessel;
                          outside-gland fraction: no TRAIN operator -> no limit (measured and recorded);
                          extent <= 76 mm kept only as the hard DiffTumor crop constraint; step cap and grade rules as C6
  time cap                GROW_TIME_CAP_S per slot; a slot that reaches it is rejected with reason 'time_cap'
  FOV margin (v3)         seeds >= max(5 mm, 2 slices) + r_eq from every volume face; the accepted lesion (after every label
                          edit) keeps its bounding box >= max(5 mm, 2 slices) from every face (fieldca.gen.fov_duct)
  duct (v3)               duct voxels (21) enclosed by the lesion (3D holes; TRAIN 0.2 %) become lesion before the measurements:
                          the duct ends at the lesion boundary (fieldca.gen.fov_duct.absorb_duct); non-enclosed duct kept
The label is the host's full 28-class map with lesion = 28 (fieldca.gen.labels28 rules)."""
import json, os, tempfile
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi

from fieldca import site as _site
from fieldca.place import grow as G
from fieldca.place import params as P
from fieldca.gen import labels28 as L28
from fieldca.gen import fov_duct as FD

REGION_LABELS = {'head': (19,), 'body': (18,), 'tail': (20,)}
GROW_TIME_CAP_S = 3600.0   # CHOICE (operational): longest accepted grow in smoke v2 was 2521 s; C7-v1 rejections ran 1.5-1.7 h
VN = {'CA': 'CA', 'SMA': 'SMA', 'vein': 'veins'}



_P7 = None


def duct_path_mm(lab, sp):
    """Longest 26-connected duct (21) component's extent along the head (19) -> tail (20) centroid axis (host_duct operator)."""
    d = lab == P.DUCT_LABEL
    head, tail = lab == 19, lab == 20
    if not d.any() or head.sum() < 20 or tail.sum() < 20: return 0.0
    sp_ = np.asarray(sp, float)
    ax = np.argwhere(tail).mean(0) * sp_ - np.argwhere(head).mean(0) * sp_; ax /= max(np.linalg.norm(ax), 1e-6)
    cc, n = ndi.label(d, np.ones((3, 3, 3)))
    best = 0.0
    for i in range(1, n + 1):
        p = (np.argwhere(cc == i) * sp_) @ ax
        best = max(best, float(p.max() - p.min()))
    return best


def duct_band_filter(cands, lab, sp, r_eq, band):
    """Seed candidates whose duct distance minus the slot's equivalent radius (sphere edge distance) lies in the drawn TRAIN
    band (plan_c7.duct_draw): contact (0, r_eq], 0-2 (r_eq, r_eq + 2], 2-5, > 5 mm. Host without a usable duct
    (path < params.P7_MIN_DUCT_PATH_MM): no filter, logged (P7 then only acts on chance contact). Empty band: no filter, logged."""
    path = duct_path_mm(lab, sp)
    if path < P.P7_MIN_DUCT_PATH_MM:
        return cands, dict(result='duct_band_host_unusable', band=band, duct_path_mm=path)
    dd = ndi.distance_transform_edt(lab != P.DUCT_LABEL, sampling=sp)[tuple(cands.T)] - r_eq
    lo, hi = {'contact': (-1e9, 0.0), '0-2': (0.0, 2.0), '2-5': (2.0, 5.0), '>5': (5.0, 1e9)}[band]
    keep = (dd > lo) & (dd <= hi)
    if not keep.any():
        return cands, dict(result='duct_band_empty', band=band, duct_path_mm=path, n=int(len(cands)))
    return cands[keep], dict(result='duct_band', band=band, duct_path_mm=path, kept=int(keep.sum()), n=int(len(cands)))


def _p7_cal():
    global _P7
    if _P7 is None:
        _P7 = json.loads(_site.inp(P.P7_CAL).read_text())
    return _P7

def narrowed_prior(slot, geo):
    """Narrowing table for narrow_vessel: applied grades -> point mass at the TRAIN pair median, others -> ratio 1 (none)."""
    nar = geo['vessel'][VN[slot['target']]]['narrowing']
    vt = {}
    for g in ('c1_90', 'c91_180', 'c180'):
        r = nar[g]['pair_median_ratio']['est'] if g in slot.get('narrow_grades', []) else 1.0
        vt[g] = dict(quantiles=[float(r)] * 21)
    return {'vessel': {VN[slot['target']]: {'narrowing': vt}}}


def occlusion(mask, lab, sp, target_label):
    from scipy import ndimage as ndi
    r = [max(1, int(round(3.0 / s))) for s in sp]
    st = np.zeros([2 * k + 1 for k in r], bool)
    g = np.ogrid[tuple(slice(-k, k + 1) for k in r)]
    st[sum((gi * s) ** 2 for gi, s in zip(g, sp)) <= 9.0 + 1e-6] = True
    env = ndi.binary_closing(np.pad(mask, max(r)), st)[tuple(slice(max(r), -max(r)) for _ in range(3))] | mask
    return env & (lab == target_label) & ~mask


def cuff_gate(slot, rec):
    """Per-case cuff / contact-length gate on cuff_analysis.analyse output (TRAIN descriptor code)."""
    if rec.get('status') == 'NO_TUMOUR' and slot['kind'] == 'small':
        return True, 'ok (< 20 voxels: below the cuff-descriptor floor; no-contact from measure_v8)'
    if rec.get('status') != 'OK':
        return False, 'cuff descriptor %s' % rec.get('status')
    vs = rec.get('vessels', {})
    if slot['kind'] == 'small':
        n = {k: v.get('n_contact_st', 0) for k, v in vs.items()}
        return (not any(n.values()), 'none-slot contact %s' % n)
    for vn, v in vs.items():
        if v.get('beyond_att_max', 0) >= 5 and not slot.get('allow_att_cuff'):
            return False, 'attached cuff %.1f mm on %s' % (v['beyond_att_max'], vn)
        if v.get('beyond_det_max', 0) >= 5 and not slot.get('allow_det_cuff'):
            return False, 'detached cuff %.1f mm on %s' % (v['beyond_det_max'], vn)
    t = vs.get(VN[slot['target']], {})
    if t.get('n_contact_st', 0) == 0:
        return False, 'target vessel without shell contact'
    if t.get('contact_len', 0) > slot['max_contact_len_mm']:
        return False, 'contact length %.1f > %.1f' % (t['contact_len'], slot['max_contact_len_mm'])
    return True, 'ok'


def accept_limits(slot, lt):
    """Mask acceptance limits of one slot from TRAIN (lesion_targets.accept)."""
    A = lt['accept']; gr = 'none' if slot['kind'] == 'small' else slot['depth']
    vn = VN.get(slot.get('target'))
    return dict(grade=gr, fat_max=A['fat_frac_q95'][gr]['q95'], sph_min=A['sphericity_q5'][slot['att_class']][gr]['q5'],
                sph_source=A['sphericity_q5'][slot['att_class']][gr]['source'], ring_min=A['ring_median_q5'][slot['phase']]['q5'],
                abut_min=A['abut_emax_q5'][vn]['q5'] if (slot['kind'] == 'touch' and vn in A['abut_emax_q5']) else None,
                extent_max=P.MAX_EXTENT_MM)


def accept_c7(slot, lim, meas, stop, sph, ring_hu, fat_frac, extent_mm):
    """C6 accept with every limit replaced by its TRAIN value (accept_limits); outside-gland has no limit."""
    if stop != 'volume_target':
        return False, 'step_cap'
    if lim['fat_max'] is not None and fat_frac > lim['fat_max']:
        return False, 'fat %.2f > TRAIN q95 %.2f' % (fat_frac, lim['fat_max'])
    if extent_mm > lim['extent_max']:
        return False, 'extent %.0f > %.0f mm (DiffTumor crop)' % (extent_mm, lim['extent_max'])
    if lim['sph_min'] is not None and sph < lim['sph_min']:
        return False, 'sphericity %.2f < TRAIN q5 %.2f' % (sph, lim['sph_min'])
    if ring_hu is None or (lim['ring_min'] is not None and ring_hu < lim['ring_min']):
        return False, 'ring %s < TRAIN q5 %s' % (ring_hu, lim['ring_min'])
    if slot['kind'] == 'touch':
        m = meas[slot['target']]
        if m['state'] != 'touch': return False, 'target not touching'
        e = m['emax_tau2']
        if slot['depth'] == 'encase' and e <= 180.0: return False, 'depth %.0f' % e
        if slot['depth'] == 'abut' and not ((lim['abut_min'] or 0.0) <= e <= 180.0): return False, 'depth %.0f' % e
        for k in P.VESSEL:
            if k != slot['target'] and meas[k]['emax_tau2'] > 180.0 and not (k == 'vein' and slot.get('allow_vein_encase')):
                return False, 'non-target %s encased' % k
        return True, 'ok'
    if any(meas[k]['state'] == 'touch' for k in P.VESSEL): return False, 'small touches vessel'   # C6 rule ('none' slots)
    if slot['want'].get('near_any') and not any(meas[k]['state'] == 'near' for k in P.VESSEL):
        return False, 'small not near'
    return True, 'ok'


def grow_slot_c7(plan, slot, out, max_hosts=12, attempts_per_host=3, step_cap=900):
    import nibabel as nib
    from fieldca.field import field_wrap as fw
    from fieldca.calib import cuff_analysis as CA
    geo = json.loads(_site.inp('geometry_targets').read_text())
    att = json.loads(_site.inp('attenuation_calib').read_text())
    import time
    lt = json.loads(_site.inp('lesion_targets').read_text())
    rng = np.random.default_rng(slot['rng_seed'])
    lim = accept_limits(slot, lt)
    log, redraws, t0 = [], [], time.time()
    for host in slot['host_order'][:max_hosts]:
        if time.time() - t0 > GROW_TIME_CAP_S:
            log.append(dict(host=host, result='time_cap', elapsed_s=round(time.time() - t0))); break
        h = plan['hosts'][host]
        limg, cimg = nib.load(h['label']), nib.load(h['ct'])
        lab0 = np.asarray(limg.dataobj).astype(np.uint8); ct0 = np.asarray(cimg.dataobj).astype(np.float32)
        if lab0.shape != ct0.shape or (lab0 == P.TUMOUR).any():
            log.append(dict(host=host, result='host_invalid')); continue
        sp = tuple(float(s) for s in limg.header.get_zooms()[:3])
        m = np.isin(lab0, P.PANC + tuple(P.VESSEL.values()))
        bb = np.argwhere(m); mm = np.ceil(25 / np.asarray(sp)).astype(int)
        lo = np.maximum(bb.min(0) - mm, 0); hi = np.minimum(bb.max(0) + 1 + mm, lab0.shape)
        sl = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
        lab, ct = lab0[sl].copy(), ct0[sl].copy()
        pm = np.isin(lab, P.PANC)
        host_fat = float((ct[pm] < -20).mean()) if pm.any() else 1.0
        if host_fat > P.MAX_HOST_PANC_FAT:
            log.append(dict(host=host, result='host_fatty_pancreas %.2f' % host_fat)); continue
        fields = G.build_fields(fw, lab, ct, sp, slot['phase'] if P.SUPPORT_PHASE_RULE else None)
        cands, r_eq = G.seed_candidates(lab, ct, sp, slot, fields)
        if len(cands):
            n0 = len(cands); cands = cands[FD.seed_ok(cands + lo, lab0.shape, sp, r_eq)]
            if len(cands) < n0: log.append(dict(host=host, result='fov_seed_filter', removed=int(n0 - len(cands)), kept=int(len(cands))))
        region = slot.get('region')
        if region in REGION_LABELS and len(cands):
            part = {r: cands[np.isin(lab[tuple(cands.T)], REGION_LABELS[r])] for r in REGION_LABELS}
            if not len(part[region]):
                w = {r: float((slot.get('region_shares') or {}).get(r, 0)) for r in part if len(part[r])}
                if sum(w.values()) > 0:
                    keys = sorted(w); new = keys[rng.choice(len(keys), p=np.array([w[r] for r in keys]) / sum(w.values()))]
                    redraws.append(dict(host=host, drawn=region, redrawn=new, feasible=keys)); region = new
            cands = part[region]
        if not len(cands):
            log.append(dict(host=host, result='no_seed_candidate', region=region)); continue
        if slot.get('duct_band') and len(cands):
            cands, dlog = duct_band_filter(cands, lab, sp, r_eq, slot['duct_band'])
            log.append(dict(host=host, **dlog))
        for k in range(attempts_per_host):
            if time.time() - t0 > GROW_TIME_CAP_S:
                break
            c = tuple(int(x) for x in cands[rng.integers(len(cands))])
            seed = np.zeros(lab.shape, bool); seed[c] = True
            model = fw.FieldWrap(lab, fields, seed_mask=seed, rng_seed=int(rng.integers(1, 2 ** 31 - 1)),
                                 surface_tension=float(P.SURFACE_TENSION or 0.0))
            vox_ml = float(np.prod(sp)) / 1000; stop = 'step_cap'
            while model.state.step < step_cap:
                if (model.state.labels == P.TUMOUR).sum() * vox_ml >= slot['target_ml']:
                    stop = 'volume_target'; break
                model.step()
            mask = model.state.labels == P.TUMOUR
            if mask.any():
                tmp = lab.copy(); tmp[mask] = P.TUMOUR
                mask = G.fill_label_holes(tmp, lab)[0] == P.TUMOUR
                mask &= ct <= P.HARD_HU
                # USER RULE 2026-12-03: no holes inside the tumour label (fieldca.gen.fov_duct.close_label)
                mask, added, hole_info = FD.close_label(mask, lab)
                duct_add, duct_it = int((added & (lab == FD.DUCT)).sum()), hole_info['iterations']
            else:
                duct_add, duct_it, added, hole_info = 0, 0, np.zeros(lab.shape, bool), None
            outside = float((mask & ~np.isin(lab, P.PANC)).sum() / max(mask.sum(), 1))
            fat_frac = float((ct[mask] < -20).mean()) if mask.any() else 1.0
            zz_ = np.argwhere(mask); extent = float(((zz_.max(0) - zz_.min(0) + 1) * np.asarray(sp)).max()) if mask.any() else 0.0
            meas = G.measure_v8(mask, lab, sp)
            sph = G.shape_stats(mask, sp)['sphericity'] if mask.sum() >= 8 else 0.0
            ring_hu = G.ring_median(ct, lab, mask, sp)
            ok, why = accept_c7(slot, lim, meas, stop, sph, ring_hu, fat_frac, extent)
            if ok and hole_info is not None and hole_info['reject']:
                ok, why = False, 'holes: ' + hole_info['reject']
            fullm = np.zeros(lab0.shape, bool); fullm[sl] = mask
            fov_ok, fov = FD.fov_ok(fullm, sp) if mask.any() else (False, None)
            if ok and not fov_ok:
                ok, why = False, 'fov margin %s < %s mm' % ([round(v, 1) for v in fov['margin_mm']], fov['required_mm'])
            log.append(dict(host=host, region=region, attempt=k, seed=list(c), stop=stop, outside_pancreas=outside, fat_frac=fat_frac,
                            extent_mm=extent, ring_hu=ring_hu, accepted=ok, duct_absorbed_vox=duct_add, duct_iterations=duct_it, fov=fov,
                            holes={k: v for k, v in (hole_info or {}).items() if k != 'after'},
                            reason=why, sphericity=sph, contact={v: meas[v]['state'] for v in meas},
                            emax_tau2={v: meas[v]['emax_tau2'] for v in meas}))
            if not ok:
                continue
            nar = np.zeros(lab.shape, bool); narrow_info = None; occl_info = None
            if slot['kind'] == 'touch' and slot.get('narrow_grades'):
                with tempfile.NamedTemporaryFile('w', suffix='.json', delete=False, dir=str(_site.root('scratch'))) as f:
                    json.dump(narrowed_prior(slot, geo), f); tmpf = f.name
                keep = G.ENCASE_PRIOR_FILE
                try:
                    G.ENCASE_PRIOR_FILE = Path(tmpf)
                    nar, narrow_info = G.narrow_vessel(mask, lab, sp, slot, rng)
                finally:
                    G.ENCASE_PRIOR_FILE = keep; os.unlink(tmpf)
            if slot.get('occlude_end'):
                occ = occlusion(mask | nar, lab, sp, P.VESSEL[slot['target']])
                occl_info = dict(voxels=int(occ.sum()))
                nar = nar | occ
            if nar.any():
                mf = G.measure_v8(mask | nar, np.where(nar, np.uint8(P.TUMOUR), lab).astype(lab.dtype), sp)
                ef = mf[slot['target']]['emax_tau2']
                bad = (slot['depth'] == 'encase' and ef <= 180.0) or (slot['depth'] == 'abut' and not (P.ABUT_MIN_DEG <= ef <= 180.0)) \
                    or any(k != slot['target'] and mf[k]['emax_tau2'] > 180.0 and not (k == 'vein' and slot.get('allow_vein_encase')) for k in P.VESSEL)
                log[-1].update(emax_tau2_after_edit={v: mf[v]['emax_tau2'] for v in mf})
                if bad:
                    log[-1].update(accepted=False, reason='post-edit depth %.0f' % ef); continue
            if nar.any():                                 # narrowing / occlusion may enclose new holes: same rule again
                m2, add2, info2 = FD.close_label(mask | nar, lab)
                if info2['reject'] or info2['islands_dropped_vox']:
                    log[-1].update(accepted=False, reason='holes after edit: %s' % (info2['reject'] or 'island')); continue
                added |= add2; mask = mask | add2
                hole_info['after_edit_added_vox'] = info2['added_vox']
            full = np.zeros(lab0.shape, bool); full[sl] = mask
            fnar = np.zeros(lab0.shape, bool); fnar[sl] = nar
            lab_out = lab0.copy(); lab_out[full | fnar] = P.TUMOUR
            assert np.array_equal(lab_out[~(full | fnar)], lab0[~(full | fnar)])
            assert not np.isin(lab0[full], P.VASC_PROTECT).any()
            assert np.isin(lab0[fnar], tuple(P.VESSEL.values())).all()
            fadd = np.zeros(lab0.shape, bool); fadd[sl] = added
            ed = L28.check_edit(lab0, lab_out, extra_ok=fadd)          # hole voxels of any non-protected label (USER RULE)
            assert ed['ok'], ed
            fov_ok, fov = FD.fov_ok(full | fnar, sp)
            hst = FD.hole_stats((full | fnar)[sl], lab0[sl])            # final label: the QC hard gate, same operator
            if not fov_ok or not FD.label_ok(hst):
                log[-1].update(accepted=False, reason='post-edit fov %s / holes %s' % (fov['margin_mm'], hst)); continue
            ip = np.zeros(lab0.shape, bool); ip[sl] = FD.inpaint_mask(mask, added, lab, ct)
            # cuff / contact-length gate with the TRAIN descriptor code on the written label (scratch copy)
            with tempfile.TemporaryDirectory(dir=str(_site.root('scratch'))) as td:
                tl = Path(td) / 'label.nii.gz'
                img = nib.Nifti1Image(lab_out.astype(np.uint8), limg.affine, limg.header); img.set_data_dtype(np.uint8)
                nib.save(img, str(tl))
                cid, cuff = CA.analyse(('%s_S%04d' % (host, slot['slot']), h['ct'], str(tl), None, None))
            g_ok, g_why = cuff_gate(slot, cuff)
            log[-1].update(cuff_gate=g_why, cuff={vn: {k: v.get(k) for k in ('n_contact_st', 'contact_len', 'beyond_att_max', 'beyond_det_max')}
                                                  for vn, v in (cuff.get('vessels') or {}).items()})
            if not g_ok:
                log[-1].update(accepted=False, reason='gate: ' + g_why); continue
            # P7 duct obstruction (fieldca.gen.duct_obstruct; TRAIN-calibrated, contact only)
            duct_info, fduct = None, np.zeros(lab0.shape, bool)
            if P.P7_CAL:
                from fieldca.gen import duct_obstruct as DO
                lum, duct_info = DO.obstruct(mask | nar, lab, sp, slot['att_class'], slot['phase'], rng, _p7_cal())
                if lum is not None:
                    fduct[sl] = lum & (lab != P.DUCT_LABEL); lab_out[fduct] = P.DUCT_LABEL
                    ed = L28.check_edit(lab0, lab_out, extra_ok=fadd, duct_ok=fduct); assert ed['ok'], ed
            d = Path(out) / 'cases' / ('S%04d_%s' % (slot['slot'], host)); d.mkdir(parents=True, exist_ok=False)
            img = nib.Nifti1Image(lab_out.astype(np.uint8), limg.affine, limg.header); img.set_data_dtype(np.uint8)
            nib.save(img, str(d / 'label_v2.nii.gz'))
            if fnar.any():
                np.savez_compressed(d / 'narrowed.npz', idx=np.flatnonzero(fnar).astype(np.int64), shape=np.array(lab0.shape))
            if ip.any():
                np.savez_compressed(d / 'inpaint.npz', idx=np.flatnonzero(ip).astype(np.int64), shape=np.array(lab0.shape))
            if fduct.any():
                np.savez_compressed(d / 'duct_dilated.npz', idx=np.flatnonzero(fduct).astype(np.int64), shape=np.array(lab0.shape))
            if fadd.any():
                np.savez_compressed(d / 'absorbed.npz', idx=np.flatnonzero(fadd).astype(np.int64), shape=np.array(lab0.shape))
            meas_final = G.measure_v8(mask | nar, np.where(nar, np.uint8(P.TUMOUR), lab).astype(lab.dtype), sp) if nar.any() else meas
            meta = dict(version='fieldca-c7-grow-v1', slot=slot, host=host, host_ct=h['ct'], host_label=h['label'], host_phase=h['phase'], slot_phase=slot['phase'],
                        spacing_mm=list(sp), measured=meas, shape=G.shape_stats(mask, sp) if mask.sum() >= 8 else None,
                        outside_pancreas=outside, fat_frac=fat_frac,
                        tumour_from_labels={int(a): int(b) for a, b in zip(*np.unique(lab0[full | fnar], return_counts=True))},
                        label_v2_sha256=G.sha(d / 'label_v2.nii.gz'), attempts=log, status='MASK_ACCEPTED',
                        duct=dict(absorbed_vox=duct_add, iterations=duct_it, rule='fieldca.gen.fov_duct.close_label (USER RULE no holes)'),
                        holes=dict(close={k: v for k, v in hole_info.items() if k != 'after'}, final=hst, inpaint_vox=int(ip.sum())), fov=fov,
                        narrow=narrow_info, occlusion=occl_info, measured_final=meas_final, label_edit=ed, duct_obstruction=duct_info,
                        cuff_gate=dict(result=g_why, vessels=log[-1]['cuff']), accept_limits=lim, region_used=region,
                        region_redraws=redraws, grow_seconds=round(time.time() - t0),
                        seed_full=[int(x) + int(l) for x, l in zip(c, lo)])   # growth seed, full-grid voxel index (host CT)
            (d / 'meta_v2.json').write_text(json.dumps(meta, indent=1))
            return meta
    tc = time.time() - t0 > GROW_TIME_CAP_S
    rec = dict(slot=slot['slot'], cat=slot['cat'], att_class=slot['att_class'], status='MASK_REJECTED', attempts=log,
               reason='time_cap %.0f s' % GROW_TIME_CAP_S if tc else 'hosts exhausted', accept_limits=lim, region_redraws=redraws,
               grow_seconds=round(time.time() - t0))
    (Path(out) / 'rejected').mkdir(parents=True, exist_ok=True)
    (Path(out) / 'rejected' / ('S%04d.json' % slot['slot'])).write_text(json.dumps(rec, indent=1))
    return rec
