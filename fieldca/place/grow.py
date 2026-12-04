"""Field-CA growth, placement rules, contact measurement, calibre narrowing, acceptance (synth_v8 grow stage).
Functions copied verbatim from GEN_V8_20261128/synth_v8.py unless noted."""
import json, sys
from pathlib import Path
import numpy as np
from fieldca.place.params import *  # noqa: F401,F403
from fieldca.place.plan import sha


def build_fields(fw, lab, ct, sp, phase=None, extrapanc_r=None):
    """phase None: the synth_v8 rules unchanged (fat window -160..0 HU raw, in-gland fluid exclusion -15..25 HU smoothed).
    phase given (stage C, 2026-12-04, DESIGN 'Boundary roughness'): label-0 voxels within the FAT_PANC_MM / FAT_VES_MM reach
    are growable when their 1 mm-smoothed HU lies in [-160, LABEL0_GROW_UPPER_HU[phase]] (TRAIN tumour-voxel q99 of the
    phase, fieldca.calib.support_train); the HU-based in-gland fluid exclusion is dropped (no TRAIN threshold separates
    fluid from parenchyma; flagged CHOICE). Protected labels are unchanged (label_fields)."""
    from scipy import ndimage as ndi
    fields = fw.label_fields(lab, sp)
    pan = np.isin(lab, PANC)
    dp = ndi.distance_transform_edt(~pan, sampling=sp)
    dv = ndi.distance_transform_edt(~np.isin(lab, tuple(VESSEL.values())), sampling=sp)
    sm = ndi.gaussian_filter(ct, [1.0 / x for x in sp])
    reach = (dp <= FAT_PANC_MM) | (dv <= FAT_VES_MM)
    if phase is None:
        fat = (lab == 0) & (ct >= -160) & (ct <= 0) & reach
    else:
        fat = (lab == 0) & (sm >= -160) & (sm <= LABEL0_GROW_UPPER_HU[phase]) & reach
    exc = np.where(fat, np.uint8(0x04), fields['excluded']).astype(np.uint8)
    exc[ct > HARD_HU] |= np.uint8(0x08)
    # extrapancreatic resistance (stage C, 2026-12-05): growable label-0 voxels get resistance R + EXTRAPANC_R, i.e. a lower
    # relative growth rate outside the gland (one parameter, fitted on the TRAIN tumour face-shell share on label 0;
    # scripts/fit_extrapanc.py). Only with the phase rule; 0 = unchanged.
    xr = EXTRAPANC_R if extrapanc_r is None else extrapanc_r
    if phase is not None and xr:
        fields['R'] = np.array(fields['R'], np.float32, copy=True); fields['R'][fat] += np.float32(xr)
    if phase is None:
        # unlabelled fluid inside the gland (intrapancreatic CBD, duct, small cyst): the tumour label must not cover a
        # water-density lumen (real annotations exclude it). 1 mm smoothing keeps noise from flagging parenchyma.
        fluid = pan & (sm > -15) & (sm < 25)
        if fluid.any():
            cc, n = ndi.label(fluid)
            if n:
                size = ndi.sum(fluid, cc, range(1, n + 1)) * float(np.prod(sp))
                fluid = np.isin(cc, 1 + np.where(size >= 20.0)[0])
            exc[fluid] |= np.uint8(0x08)
    fields['excluded'] = exc
    return fields


def seed_candidates(lab, ct, sp, slot, fields):
    from scipy import ndimage as ndi
    r = (3 * slot['target_ml'] * 1000 / (4 * np.pi)) ** (1 / 3)
    pan = np.isin(lab, PANC)
    ok = pan & ((fields['excluded'] & 0x0b) == 0) & (ct <= HARD_HU)
    ok &= ndi.distance_transform_edt(pan, sampling=sp) >= 1.5
    d = {k: ndi.distance_transform_edt(lab != v, sampling=sp) for k, v in VESSEL.items()}
    if slot.get('region') == 'bodytail':
        ok &= np.isin(lab, BODYTAIL)
    if slot.get('region') == 'headbody':
        ok &= np.isin(lab, (18, 19))
    if slot['kind'] == 'duct':                           # seed beside the main duct; the field grows around it
        dd = ndi.distance_transform_edt(lab != DUCT, sampling=sp)
        ok &= (dd >= 1.5) & (dd <= max(0.5 * r, 4.0))
    elif slot['kind'] == 'free':
        for k in VESSEL:
            ok &= d[k] >= 1.5
    elif slot['kind'] == 'touch':
        k = slot['target']
        lo, hi = (0.1, 0.5) if slot['depth'] == 'encase' else (VEIN_ABUT_SEED if k == 'vein' else (0.8, 1.2))
        ok &= (d[k] >= max(lo * r, 1.5)) & (d[k] <= max(hi * r, 3.0))
    else:
        for k in VESSEL:
            ok &= d[k] >= r + 1.5
        if slot['want'].get('near_any'):
            ok &= np.minimum.reduce([d[k] for k in VESSEL]) <= r + 4.0
    return np.argwhere(ok), r


def measure_v8(mask, lab, sp):
    """Contact angles with angle_sdf (multi-label SDF surfaces, TEASAR + iso centreline, re-centred stations), tau 1 and 2."""
    from scipy import ndimage as ndi
    from fieldca.metrics import angle_sdf as AS
    zz = np.argwhere(mask); mm = np.ceil(30 / np.asarray(sp)).astype(int)
    lo = np.maximum(zz.min(0) - mm, 0); hi = np.minimum(zz.max(0) + 1 + mm, lab.shape)
    sl = tuple(slice(a, b) for a, b in zip(lo, hi))
    tm, L = mask[sl], lab[sl]
    dt = ndi.distance_transform_edt(~tm, sampling=sp)
    out = {}
    for k, v in VESSEL.items():
        vm = L == v
        if not vm.any():
            out[k] = dict(state='absent', gap_mm=None, emax_tau1=0.0, emax_tau2=0.0); continue
        gap = float(dt[vm].min()); e1 = e2 = 0.0; err = None
        if gap <= 3.0:
            prof, err = AS.vessel_angles(tm, vm, tuple(sp), [1.0, 2.0], dict(iso=True))
            if prof:
                e1, e2 = prof['1.0']['emax'], prof['2.0']['emax']
        st = 'touch' if (e2 > 0 or gap <= TOUCH_TAU) else ('near' if gap <= NEAR_MM else 'far')
        out[k] = dict(state=st, gap_mm=gap, emax_tau1=e1, emax_tau2=e2, angle_err=err)
    return out


def narrow_vessel(mask, lab, sp, slot, rng):
    """Calibre narrowing of the target vessel at its contact stations (see module docstring, change 3).
    Returns (removed_voxels bool array on the grow crop, info dict)."""
    from fieldca.metrics import angle_sdf as AS
    from scipy.spatial import cKDTree
    prior = json.loads(ENCASE_PRIOR_FILE.read_text())['vessel'][V8_VNAME[slot['target']]]['narrowing']
    vm = lab == VESSEL[slot['target']]
    zz = np.argwhere(mask | vm); mm = np.ceil(25 / np.asarray(sp)).astype(int)
    lo = np.maximum(zz.min(0) - mm, 0); hi = np.minimum(zz.max(0) + 1 + mm, lab.shape)
    sl = tuple(slice(a, b) for a, b in zip(lo, hi))
    tm, V = mask[sl], vm[sl]
    m, err = AS.vessel_angles(tm, V, tuple(sp), [V8_TAU], dict(iso=True), return_detail=True)
    removed = np.zeros(lab.shape, bool)
    if m is None:
        return removed, dict(status='no_geometry', error=err)
    d = m['_detail']
    st, nv, bv, tv, surf, dm, exc, groups = d['stations'], d['nv'], d['bv'], d['tv'], d['surf'], d['dm'], d['excluded'], d['groups']
    con = (dm <= V8_TAU + 1e-9) & np.isfinite(surf).all(2)
    A = con.sum(1) * 2.0
    rho = np.ones(len(st)); kfac = np.ones(len(st)); cls_of = []
    q = np.linspace(0, 100, 21)

    def table(a):
        nm = 'c1_90' if a <= 90 else ('c91_180' if a <= 180 else 'c180')
        tb = prior.get(nm, {}).get('quantiles') or prior.get('c91_180', {}).get('quantiles') or prior.get('c1_90', {}).get('quantiles')
        return nm, tb
    for g in groups:
        act = (A[g] > 0) & ~exc[g]
        j = 0
        while j < len(g):
            if not act[j]:
                j += 1; continue
            k0 = j
            while j < len(g) and act[j]:
                j += 1
            u = float(rng.uniform(0, 100))                 # one draw per contiguous contact run
            for i in g[k0:j]:
                nm, tb = table(A[i])
                if tb is None:
                    continue
                r_ = min(float(np.interp(u, q, tb)), 1.0)  # ratios > 1 (dilation) are not applied
                f = A[i] / 360.0
                rho[i] = r_
                kfac[i] = float(np.sqrt(max(r_ ** 2 - (1.0 - f), 0.0) / f)) if f > 0 else 1.0
                cls_of.append(nm)
    idx = np.argwhere(V)
    X = (idx * np.asarray(sp))
    dd, near = cKDTree(st).query(X)
    rel = X - st[near]
    rel -= np.einsum('ij,ij->i', rel, tv[near])[:, None] * tv[near]
    th = np.mod(np.arctan2(np.einsum('ij,ij->i', rel, bv[near]), np.einsum('ij,ij->i', rel, nv[near])), 2 * np.pi)
    jr = np.round(th / (2 * np.pi / con.shape[1])).astype(int) % con.shape[1]
    rv = np.linalg.norm(rel, axis=1)
    rw = np.linalg.norm(np.where(np.isfinite(surf[near, jr]), surf[near, jr], st[near]) - st[near], axis=1)
    cut = (rho[near] < 1.0) & con[near, jr] & (rv > kfac[near] * rw) & ~exc[near]
    rem = np.zeros(V.shape, bool); rem[tuple(idx[cut].T)] = True
    rem &= ~tm
    removed[sl] = rem
    # realised narrowing: equal-area radius after / before at the narrowed stations
    real = None
    if rem.any():
        m2, _ = AS.vessel_angles(tm | rem, V & ~rem, tuple(sp), [V8_TAU], dict(iso=True), return_detail=True)
        if m2 is not None:
            d2 = m2['_detail']
            def req(dd_):
                r_ = np.linalg.norm(np.where(np.isfinite(dd_['surf']), dd_['surf'], np.nan) - dd_['stations'][:, None, :], axis=2)
                with np.errstate(invalid='ignore'):
                    return np.sqrt(np.nanmean(r_ ** 2, axis=1))
            r0, r1 = req(d), req(d2)
            nst = np.where(rho < 1.0)[0]
            if len(nst):
                _, nn = cKDTree(d2['stations']).query(st[nst])
                ratio = r1[nn] / r0[nst]
                ratio = ratio[np.isfinite(ratio)]
                real = dict(target_median=float(np.median(rho[nst])), realised_median=float(np.median(ratio)) if len(ratio) else None,
                            n_stations=int(len(nst)))
    return removed, dict(status='ok', removed_vox=int(rem.sum()), stations_contact=int((A > 0).sum()),
                         stations_narrowed=int((rho < 1).sum()), rho_median=float(np.median(rho[rho < 1])) if (rho < 1).any() else 1.0,
                         classes=dict((c, cls_of.count(c)) for c in set(cls_of)), realised=real)


def accept(slot, meas, outside, stop, sph, ring_hu, fat_frac=0.0, extent_mm=0.0):
    art_enc = slot['kind'] == 'touch' and slot['target'] in ('CA', 'SMA')   # v8: all arterial contact slots (TRAIN cuff: fat)
    if stop != 'volume_target':
        return False, 'step_cap'
    vein_touch = slot['kind'] == 'touch' and slot['target'] == 'vein'
    if fat_frac > (MAX_FAT_FRAC_ARTERY_ENCASE if art_enc else (MAX_FAT_FRAC_VEIN if vein_touch else MAX_FAT_FRAC)):
        return False, 'fat %.2f' % fat_frac
    if extent_mm > MAX_EXTENT_MM:
        return False, 'extent %.0f' % extent_mm
    if outside > (MAX_OUTSIDE_ARTERY_ENCASE if art_enc else MAX_OUTSIDE_PANC):
        return False, 'outside %.2f' % outside
    if sph < (MIN_SPH_ARTERY_ENCASE if art_enc else slot.get('min_sph', MIN_SPH[slot['kind']])):
        return False, 'sphericity %.2f' % sph
    if ring_hu is None or ring_hu < MIN_RING_HU:
        return False, 'fatty ring %s' % ring_hu
    if slot['kind'] == 'touch':
        m = meas[slot['target']]
        if m['state'] != 'touch': return False, 'target not touching'
        e = m['emax_tau2']
        if slot['depth'] == 'encase' and e <= 180.0: return False, 'depth %.0f' % e
        if slot['depth'] == 'abut' and not (ABUT_MIN_DEG <= e <= 180.0): return False, 'depth %.0f' % e
        for k in VESSEL:
            if k != slot['target'] and meas[k]['emax_tau2'] > 180.0 and not (k == 'vein' and slot.get('allow_vein_encase')):
                return False, 'non-target %s encased' % k
        return True, 'ok'
    if slot['kind'] == 'duct':
        m = meas.get('duct')
        if not m or m['state'] != 'touch': return False, 'duct not touching'
        for k in ('CA', 'SMA'):
            if meas[k]['emax_tau1'] > 180.0: return False, '%s encased' % k
        return True, 'ok'
    if slot['kind'] == 'free':
        for k in ('CA', 'SMA'):
            if meas[k]['emax_tau1'] > 180.0: return False, '%s encased' % k
        return True, 'ok'
    if any(meas[k]['state'] == 'touch' for k in VESSEL): return False, 'small touches vessel'
    if slot['want'].get('near_any') and not any(meas[k]['state'] == 'near' for k in VESSEL):
        return False, 'small not near'
    return True, 'ok'


def ring_median(ct, lab, mask, sp):
    from scipy import ndimage as ndi
    if not mask.any(): return None
    dout = ndi.distance_transform_edt(~mask, sampling=sp)
    ring = (~mask) & (dout > 2) & (dout <= 6) & np.isin(lab, PANC)
    return float(np.median(ct[ring])) if ring.sum() >= 50 else None


def shape_stats(mask, sp):
    from scipy import ndimage as ndi
    from skimage import measure as skm
    zz = np.argwhere(mask); lo, hi = zz.min(0), zz.max(0) + 1
    sub = np.pad(mask[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]], 1).astype(np.float32)
    v, f, _, _ = skm.marching_cubes(sub, 0.5, spacing=sp)
    vol = mask.sum() * np.prod(sp)
    return dict(sphericity=float(np.pi ** (1 / 3) * (6 * vol) ** (2 / 3) / skm.mesh_surface_area(v, f)),
                volume_ml=float(vol / 1000), cc26=int(ndi.label(mask, np.ones((3, 3, 3)))[1]))


def grow_slot(plan, slot, out, max_hosts=12, attempts_per_host=3, step_cap=900):
    import nibabel as nib
    from fieldca.field import field_wrap as fw
    rng = np.random.default_rng(slot['rng_seed'])
    log = []
    for host in slot['host_order'][:max_hosts]:
        h = plan['hosts'][host]
        limg, cimg = nib.load(h['label']), nib.load(h['ct'])
        lab0 = np.asarray(limg.dataobj).astype(np.uint8); ct0 = np.asarray(cimg.dataobj).astype(np.float32)
        if lab0.shape != ct0.shape or (lab0 == TUMOUR).any():
            log.append(dict(host=host, result='host_invalid')); continue
        sp = tuple(float(s) for s in limg.header.get_zooms()[:3])
        m = np.isin(lab0, PANC + tuple(VESSEL.values()))
        bb = np.argwhere(m); mm = np.ceil(25 / np.asarray(sp)).astype(int)
        lo = np.maximum(bb.min(0) - mm, 0); hi = np.minimum(bb.max(0) + 1 + mm, lab0.shape)
        sl = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
        lab, ct = lab0[sl].copy(), ct0[sl].copy()
        pm = np.isin(lab, PANC)
        host_fat = float((ct[pm] < -20).mean()) if pm.any() else 1.0
        if host_fat > MAX_HOST_PANC_FAT:
            log.append(dict(host=host, result='host_fatty_pancreas %.2f' % host_fat)); continue
        fields = build_fields(fw, lab, ct, sp)
        cands, r_eq = seed_candidates(lab, ct, sp, slot, fields)
        if not len(cands):
            log.append(dict(host=host, result='no_seed_candidate')); continue
        for k in range(attempts_per_host):
            c = tuple(int(x) for x in cands[rng.integers(len(cands))])
            seed = np.zeros(lab.shape, bool); seed[c] = True
            model = fw.FieldWrap(lab, fields, seed_mask=seed, rng_seed=int(rng.integers(1, 2 ** 31 - 1)))
            vox_ml = float(np.prod(sp)) / 1000; stop = 'step_cap'
            while model.state.step < step_cap:
                if (model.state.labels == TUMOUR).sum() * vox_ml >= slot['target_ml']:
                    stop = 'volume_target'; break
                model.step()
            mask = model.state.labels == TUMOUR
            if mask.any():   # fill enclosed holes before measuring (soft tissue / background only)
                tmp = lab.copy(); tmp[mask] = TUMOUR
                mask = fill_label_holes(tmp, lab)[0] == TUMOUR
                mask &= ct <= HARD_HU
            outside = float((mask & ~np.isin(lab, PANC)).sum() / max(mask.sum(), 1))
            fat_frac = float((ct[mask] < -20).mean()) if mask.any() else 1.0
            zz_ = np.argwhere(mask); extent = float(((zz_.max(0) - zz_.min(0) + 1) * np.asarray(sp)).max()) if mask.any() else 0.0
            meas = measure_v8(mask, lab, sp)
            sph = shape_stats(mask, sp)['sphericity'] if mask.any() else 0.0
            ring_hu = ring_median(ct, lab, mask, sp)
            ok, why = accept(slot, meas, outside, stop, sph, ring_hu, fat_frac, extent)
            log.append(dict(host=host, attempt=k, seed=list(c), stop=stop, outside_pancreas=outside, fat_frac=fat_frac, accepted=ok,
                            reason=why, contact={v: meas[v]['state'] for v in meas},
                            emax_tau1={v: meas[v]['emax_tau1'] for v in meas}))
            if not ok:
                continue
            duct_info, tube = None, None
            nar, narrow_info = np.zeros(lab.shape, bool), None
            if slot['kind'] == 'touch':
                nar, narrow_info = narrow_vessel(mask, lab, sp, slot, rng)
                if nar.any():
                    mf = measure_v8(mask | nar, np.where(nar, np.uint8(TUMOUR), lab).astype(lab.dtype), sp)
                    ef = mf[slot['target']]['emax_tau2']
                    bad = (slot['depth'] == 'encase' and ef <= 180.0) or (slot['depth'] == 'abut' and not (ABUT_MIN_DEG <= ef <= 180.0))                         or any(k != slot['target'] and mf[k]['emax_tau2'] > 180.0 for k in VESSEL)
                    log[-1].update(emax_tau2_after_narrow={v: mf[v]['emax_tau2'] for v in mf})
                    if bad:
                        log[-1].update(accepted=False, reason='post-narrow depth %.0f' % ef); continue
            if slot['kind'] == 'duct':
                raise ValueError('duct-obstruction slots (synth_v4) are not part of fieldca; see docs/OMITTED.md')
            full = np.zeros(lab0.shape, bool); full[sl] = mask
            fnar = np.zeros(lab0.shape, bool); fnar[sl] = nar
            lab_out = lab0.copy(); lab_out[full] = TUMOUR; lab_out[fnar] = TUMOUR
            fd = np.zeros(lab0.shape, bool)
            if tube is not None and tube.any():
                fd[sl] = tube
                assert not (fd & full).any() and np.isin(lab0[fd], PANC + (DUCT,)).all()
                lab_out[fd] = DUCT
            assert np.array_equal(lab_out[~(full | fd | fnar)], lab0[~(full | fd | fnar)])
            assert np.isin(lab0[fnar], tuple(VESSEL.values())).all()
            assert not np.isin(lab0[full], VASC_PROTECT).any()
            assert (ct0[full] <= HARD_HU).all()
            d = out / 'cases' / ('S%03d_%s' % (slot['slot'], host)); d.mkdir(parents=True, exist_ok=False)
            img = nib.Nifti1Image(lab_out.astype(np.uint8), limg.affine, limg.header); img.set_data_dtype(np.uint8)
            nib.save(img, str(d / 'label_v2.nii.gz'))
            if fd.any():
                np.savez_compressed(d / 'duct_tube.npz', idx=np.flatnonzero(fd).astype(np.int64), shape=np.array(lab0.shape))
            if fnar.any():
                np.savez_compressed(d / 'narrowed.npz', idx=np.flatnonzero(fnar).astype(np.int64), shape=np.array(lab0.shape))
            meas_final = measure_v8(mask | nar, np.where(nar, np.uint8(TUMOUR), lab).astype(lab.dtype), sp) if nar.any() else meas
            meta = dict(version=VERSION, slot=slot, host=host, host_ct=h['ct'], host_label=h['label'],
                        spacing_mm=list(sp), measured=meas, shape=shape_stats(mask, sp), outside_pancreas=outside, fat_frac=fat_frac,
                        tumour_from_labels={int(a): int(b) for a, b in zip(*np.unique(lab0[full], return_counts=True))},
                        label_v2_sha256=sha(d / 'label_v2.nii.gz'), attempts=log, status='MASK_ACCEPTED', duct=duct_info,
                        narrow=narrow_info, measured_final=meas_final)
            (d / 'meta_v2.json').write_text(json.dumps(meta, indent=1))
            return meta
    rec = dict(slot=slot['slot'], status='MASK_REJECTED', attempts=log)
    (out / 'rejected').mkdir(exist_ok=True)
    (out / 'rejected' / ('S%03d.json' % slot['slot'])).write_text(json.dumps(rec, indent=1))
    return rec


def fill_label_holes(lab, lab0):
    """Fill enclosed holes of the tumour label (3D, then tiny per-slice holes <= 12 voxels). Only soft tissue /
    background voxels (0, 17-20) below HARD_HU are relabelled; vessels and other organs are never touched."""
    from scipy import ndimage as ndi
    t = lab == TUMOUR
    filled = ndi.binary_fill_holes(t)
    for z in np.where(t.any((0, 1)))[0]:
        h2 = ndi.binary_fill_holes(filled[:, :, z]) & ~filled[:, :, z]
        if h2.any():
            cc, n = ndi.label(h2)
            for i in range(1, n + 1):
                c = cc == i
                if c.sum() <= 12: filled[:, :, z] |= c
    add = filled & ~t & np.isin(lab0, (0,) + PANC)
    out = lab.copy(); out[add] = TUMOUR
    return out, int(add.sum())
