"""Peri-vessel tumour / cuff descriptors (GEN_V9_TUBE, 2026-12-02; lead follow-up: characterise the missed OT voxels).
Analysis only; writes JSON. Native PanTS labels: 5 celiac_artery (CA), 26 SMA, 27 veins (SMV/PV/SV, one label), 28 lesion,
17-20 pancreas. No common-hepatic-artery label exists in PanTS (CHA is not separable from CA).
Per case (crop = GT tumour bbox + 40 mm):
  shell      GT tumour with 0 < d(vessel wall) <= 2 mm (EDT from union CA/SMA/veins, mm) -- the OT definition
  vessel     label of the nearest vessel voxel
  depth      radial thickness of tumour at that wall point = max d over GT tumour voxels sharing the same nearest vessel voxel
  main mass  binary opening of the GT tumour with a 3 mm ball (parts thinner than ~6 mm removed); thin = tumour minus main mass
  core HU    median CT over GT tumour >= 3 mm inside; fat HU = median of label-0 voxels 0-10 mm from pancreas+tumour, HU in [-190,-30]
  c          (HU - core) / (fat - core): 0 = like tumour core, 1 = like fat
  stations   angle_sdf stations of the GT vessel (tube_gate_v2.stations: TEASAR/iso centreline, 160 stations/branch); shell voxels
             map to their nearest station; a station is 'mass' if any of its shell voxels is main mass, else 'cuff-only'.
             Contact runs along each branch (gaps <= 3 mm merged). Beyond-mass length of a run containing a mass station =
             max(first mass s - run start, run end - last mass s); a run without a mass station is 'detached' (its length).
TEST mode also groups shell voxels by the BASEA_notta label (miss = 0/4/5/6 = OT voxels, hit = 7, vessel = 1/2/3) and measures
the over-drawn vein voxels (pred vein & GT tumour) against the GT vein.  No BASEA probability maps were saved (labels only).
usage: cuff_analysis.py MODE(test|train|syn) SHARD NSHARD OUT.json NPROC"""
import json, sys, zlib
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import nibabel as nib
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from fieldca import site as _site
from fieldca.calib import stations as TG
am = TG.am
R8, TE = _site.opt('eval_root'), _site.inp('test_set').parent     # eval_root: optional legacy input (test-prediction mode only)
PRED = (R8 / 'EVAL151_NOTTA_BASEA/predictions/NEW') if R8 else None
VES = {'CA': 5, 'SMA': 26, 'veins': 27}
PANC = (17, 18, 19, 20); TUM = 28
SHELL_MM, CORE_MM, OPEN_MM, MARGIN_MM, GAP_MM, FAR_MM = 2.0, 3.0, 3.0, 40.0, 3.0, 20.0


def med(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    return float(np.median(x)) if len(x) else None


def q90(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    return float(np.percentile(x, 90)) if len(x) else None


def ball(mm, z):
    R = [int(np.floor(mm / zi)) for zi in z]
    g = np.ogrid[tuple(slice(-k, k + 1) for k in R)]
    return sum((gi * zi) ** 2 for gi, zi in zip(g, z)) <= mm ** 2 + 1e-6


def req_of(rad):
    r = np.where(np.isfinite(rad), rad, np.nan)
    with np.errstate(all='ignore'):
        return np.sqrt(np.nanmean(r ** 2, axis=1))


def stack(br):
    pts = np.vstack([b['pts'] for b in br])
    req = np.concatenate([req_of(b['rad']) for b in br])
    return pts, req


def vessel_runs(br, kk, mass_v, depth_v, tum_tree):
    """Per-station contact/mass/thickness and contact runs along each branch."""
    pts, req = stack(br)
    ns = len(pts)
    contact = np.zeros(ns, bool); mass = np.zeros(ns, bool); thick = np.zeros(ns)
    np.logical_or.at(contact, kk, True); np.logical_or.at(mass, kk, mass_v); np.maximum.at(thick, kk, depth_v)
    runL = np.full(ns, np.nan); runA = np.zeros(ns, bool)
    runs, off = [], 0
    for i, b in enumerate(br):
        n = len(b['pts']); s = b['grid']; ci = np.where(contact[off:off + n])[0]
        if len(ci):
            cut = np.where(np.diff(s[ci]) > GAP_MM)[0] + 1
            for g in np.split(ci, cut):
                s0, s1 = float(s[g[0]]), float(s[g[-1]]); mg = g[mass[off + g]]
                if len(mg):
                    Lb, att = max(float(s[mg[0]]) - s0, s1 - float(s[mg[-1]])), True
                else:
                    Lb, att = s1 - s0, False
                runs.append(dict(branch=i, length=round(s1 - s0, 2), beyond=round(Lb, 2), attached=att, n_st=int(len(g)),
                                 n_cuff_st=int((~mass[off + g]).sum())))
                runL[off + g] = Lb; runA[off + g] = att
        off += n
    dT = tum_tree.query(pts)[0]
    far = dT > FAR_MM
    rec = dict(n_contact_st=int(contact.sum()), n_cuff_st=int((contact & ~mass).sum()),
               contact_len=round(sum(r['length'] for r in runs), 2), runs=runs,
               beyond_att_max=max([r['beyond'] for r in runs if r['attached']], default=0.0),
               beyond_det_max=max([r['beyond'] for r in runs if not r['attached']], default=0.0),
               thick_st=[round(float(t), 1) for t in thick[contact]], thick_cuff_st=[round(float(t), 1) for t in thick[contact & ~mass]],
               r_contact=med(req[contact]), r_far=med(req[far]), n_far_st=int(far.sum()))
    return rec, runL, runA, mass


def analyse(item):
    cid, ctp, lbp, predp, host_lbp = item
    try:
        lab, zooms, _, aff = am.load_label(lbp)
        z = np.asarray(zooms, float)
        T0 = lab == TUM
        host_t = None
        if host_lbp:
            hl = np.asarray(nib.load(host_lbp).dataobj)
            if hl.shape == lab.shape:
                host_t = int((hl == TUM).sum()); T0 &= hl != TUM
            del hl
        if T0.sum() < 20:
            return cid, dict(status='NO_TUMOUR', host_tumour_vox=host_t)
        idx = np.argwhere(T0); m = np.ceil(MARGIN_MM / z).astype(int)
        lo = np.maximum(idx.min(0) - m, 0); hi = np.minimum(idx.max(0) + m + 1, lab.shape)
        sl = tuple(slice(a, b) for a, b in zip(lo, hi))
        cti = nib.load(ctp); assert cti.shape[:3] == lab.shape, 'ct/label shape'
        ctfull = np.asarray(cti.dataobj)
        aorta = med(ctfull[lab == 3]) if (lab == 3).any() else None
        C = ctfull[sl].astype(np.float32); del ctfull
        full_shape = lab.shape
        L = lab[sl]; T = T0[sl]; del lab, T0
        P = None
        if predp:
            pi = nib.load(predp)
            assert pi.shape[:3] == full_shape and np.allclose(pi.affine, aff, atol=1e-3), 'pred geometry'
            P = np.asarray(pi.dataobj)[sl].astype(np.int16)
        out = dict(status='OK', zooms=[round(v, 3) for v in zooms], tumour_ml=round(float(T.sum() * np.prod(z) / 1000), 3),
                   host_tumour_vox=host_t, half=('A' if zlib.crc32(cid.encode()) % 2 == 0 else 'B'))
        din = ndi.distance_transform_edt(T, sampling=z)
        core = T & (din >= CORE_MM)
        dpt = ndi.distance_transform_edt(~(np.isin(L, PANC) | T), sampling=z)
        fat = (L == 0) & (dpt > 0) & (dpt <= 10) & (C >= -190) & (C <= -30)
        hc = med(C[core]) if core.sum() >= 20 else None
        hf = med(C[fat]) if fat.sum() >= 200 else None
        out['ref'] = dict(core_HU=hc, fat_HU=hf, pancreas_HU=med(C[np.isin(L, PANC)]), aorta_HU=aorta, n_core=int(core.sum()),
                          tumour_HU=med(C[T]))
        Vany = np.isin(L, list(VES.values()))
        if not Vany.any():
            out['shell_n'] = 0; return cid, out
        dv, ind = ndi.distance_transform_edt(~Vany, sampling=z, return_indices=True)
        tv = T & (dv <= 30.0)
        keys = np.ravel_multi_index(tuple(ind[:, tv]), T.shape)
        uk, inv = np.unique(keys, return_inverse=True)
        dep = np.zeros(len(uk)); np.maximum.at(dep, inv, dv[tv])
        depth = np.full(T.shape, np.nan, np.float32); depth[tv] = dep[inv]
        Mm = ndi.binary_opening(T, structure=ball(OPEN_MM, z))
        shell = T & (dv > 0) & (dv <= SHELL_MM)
        sh_idx = np.argwhere(shell)
        sh_v = L[tuple(ind[:, shell])]
        sh_depth, sh_mass, sh_hu, sh_dv = depth[shell], Mm[shell], C[shell], dv[shell]
        thin = T & ~Mm
        out['shell_n'] = int(shell.sum()); out['thin_frac_tumour'] = round(float(thin.sum() / T.sum()), 4)
        tum_tree = cKDTree(np.argwhere(T) * z)
        st_kind = np.zeros(len(sh_idx), np.int8); st_L = np.full(len(sh_idx), np.nan); st_att = np.zeros(len(sh_idx), bool)
        out['vessels'] = {}
        for vn, vl in VES.items():
            selv = sh_v == vl
            rec = dict(n_shell=int(selv.sum()))
            if selv.sum() >= 5:
                br = TG.stations(L == vl, T, tuple(zooms))
                if br:
                    pts, _ = stack(br)
                    dd, k = cKDTree(pts).query(sh_idx[selv] * z)
                    okm = dd <= 25.0
                    rr, runL, runA, mass = vessel_runs(br, k[okm], sh_mass[selv][okm], sh_depth[selv][okm], tum_tree)
                    rec.update(rr)
                    w = np.where(selv)[0][okm]
                    st_kind[w] = np.where(mass[k[okm]], 1, 2); st_L[w] = runL[k[okm]]; st_att[w] = runA[k[okm]]
                    hu_v = sh_hu[selv]
                    rec.update(shell_HU=med(hu_v), shell_thin_HU=med(sh_hu[selv & ~sh_mass]), n_shell_thin=int((selv & ~sh_mass).sum()))
                else:
                    rec['status'] = 'no_stations'
            out['vessels'][vn] = rec

        def grp(sel):
            n = int(sel.sum())
            if n == 0: return dict(n=0)
            hu = med(sh_hu[sel])
            c = (hu - hc) / (hf - hc) if (hc is not None and hf is not None and abs(hf - hc) > 1) else None
            ks = st_kind[sel]
            return dict(n=n, HU=hu, c=c, dHU_core=(hu - hc) if hc is not None else None, dHU_fat=(hu - hf) if hf is not None else None,
                        dv_med=med(sh_dv[sel]), depth_med=med(sh_depth[sel]), depth_q90=q90(sh_depth[sel]),
                        thin_frac=float((~sh_mass[sel]).mean()), n_on_station=int((ks > 0).sum()),
                        cuffst_frac=float((ks == 2).sum() / max(1, (ks > 0).sum())), beyond_med=med(st_L[sel]),
                        beyond_ge5_frac=float(((st_L[sel] >= 5) & (ks == 2)).sum() / max(1, (ks > 0).sum())),
                        by_vessel={vn: int((sh_v[sel] == vl).sum()) for vn, vl in VES.items()})
        out['groups'] = {'all': grp(np.ones(len(sh_idx), bool))}
        for vn, vl in VES.items():
            out['groups']['all|' + vn] = grp(sh_v == vl)
        if P is not None:
            sp = P[shell]
            G = {'miss': np.isin(sp, (0, 4, 5, 6)), 'miss_bg': sp == 0, 'miss_panc': np.isin(sp, (4, 5, 6)), 'hit': sp == 7,
                 'predvessel': np.isin(sp, (1, 2, 3))}
            for g, s in G.items():
                out['groups'][g] = grp(s)
                for vn, vl in VES.items():
                    out['groups'][g + '|' + vn] = grp(s & (sh_v == vl))
            # over-drawn vein voxels vs GT vein
            ovv = (P == 3) & T
            o = dict(n=int(ovv.sum()))
            if ovv.sum() >= 20 and (L == 27).any():
                GV = L == 27
                dgv = ndi.distance_transform_edt(~GV, sampling=z)
                dd = dgv[ovv]
                o.update(d_gtvein_med=med(dd), d_gtvein_q90=q90(dd), frac_le1=float((dd <= 1).mean()), frac_le2=float((dd <= 2).mean()))
                brp = TG.stations(P == 3, T, tuple(zooms)); brg = TG.stations(GV, T, tuple(zooms))
                if brp and brg:
                    Pp, rp = stack(brp); Pg, rg = stack(brg)
                    dS = cKDTree(np.argwhere(ovv) * z).query(Pp)[0]
                    near = dS <= np.nan_to_num(rp, nan=5.0) + 3.0
                    far = tum_tree.query(Pp)[0] > FAR_MM
                    shift = cKDTree(Pg).query(Pp)[0]
                    gk = cKDTree(Pg).query(Pp[near])[1] if near.any() else np.zeros(0, int)
                    gfar = tum_tree.query(Pg)[0] > FAR_MM
                    o.update(n_near=int(near.sum()), n_far=int(far.sum()), shift_near=med(shift[near]), shift_far=med(shift[far]),
                             pred_r_near=med(rp[near]), pred_r_far=med(rp[far]), gt_r_near=med(rg[gk]) if len(gk) else None,
                             gt_r_far=med(rg[gfar]))
            out['ov_vein'] = o
        return cid, out
    except Exception as e:
        import traceback
        return cid, dict(status='ERROR', error=repr(e), tb=traceback.format_exc()[-900:])


def items(mode):
    if mode == 'test':
        return [(c['case_id'], c['ct'], c['label'], str(PRED / (c['case_id'] + '.nii.gz')), None)
                for c in json.load(open(TE / 'TEST_SET.json'))['cases']]
    if mode == 'train':
        man = json.loads(_site.inp('panvasc_manifest').read_text())['real_train']
        return [(r['case_id'], r['ct'], r['label'], None, None) for r in man]
    if mode == 'syn':
        man = json.loads((_site.inp('syn_manifest') if len(sys.argv) < 7 else Path(sys.argv[6])).read_text())['synthetic']
        out = []
        for r in man:
            if not r['case_id'].startswith('V8_'): continue
            meta = json.loads((Path(r['label']).parent / 'meta_v2.json').read_text())
            out.append((r['case_id'], r['ct'], r['label'], None, meta.get('host_label')))
        return out
    raise SystemExit('mode')


if __name__ == '__main__':
    mode, shard, nshard, outp, nproc = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], int(sys.argv[5])
    its = items(mode)
    its = [it for i, it in enumerate(its) if i % nshard == shard]
    if '--smoke' in sys.argv: its = its[:2]
    with Pool(nproc) as p:
        res = dict(p.imap_unordered(analyse, its, chunksize=1))
    Path(outp).write_text(json.dumps(dict(mode=mode, shard=shard, nshard=nshard, n=len(res),
                                          n_err=sum(v['status'] == 'ERROR' for v in res.values()), cases=res), default=float))
    print('CUFF_DONE', mode, shard, len(res), sum(v['status'] == 'ERROR' for v in res.values()))
