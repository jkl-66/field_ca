"""Host-modulated lesion composition (synth_v8 compose_v4, used by the DiffTumor render stage).
Functions copied verbatim from GEN_V8_20261128/synth_v8.py unless noted."""
import numpy as np
from fieldca.place.params import *  # noqa: F401,F403


def _rsig(x):
    x = x[np.isfinite(x)]
    return float(1.4826 * np.median(np.abs(x - np.median(x)))) if x.size else float('nan')


def compose_v4(ct, lab, tumor, vessel, sp, native, delta_target, sd_ratio_target=0.74, feather_mm=None):
    """v4 composition: the tumour is the HOST modulated, not a pasted DiffTumor patch.
    base   = host low-pass (1 mm); inside the mask, voxels that are fat (< -20 HU) or bright (> 150 HU,
             unlabelled vessels/calcification) are in-painted from surrounding soft tissue (normalised conv, 3 mm)
    tumour = base - contrast + lambda * DiffTumor deviation  (deviation = candidate low-pass minus its core median;
             lambda tuned so core SD / ring SD ~ real 0.74; contrast iterated so ring - core median == delta_target)
    blend  = smoothstep inward feather of width F = clip(0.3 * r_eq, 2, 5) mm (infiltrative, poorly marginated edge)
    grain  = host high-pass kept exactly at the edge, clipped at 4 sigma only toward the core (no ghosts, no dark rim)
    Outside the tumour label and on protected vessels the CT is byte-identical to the host."""
    from scipy import ndimage as ndi
    zz = np.argwhere(tumor); mm = np.ceil(25 / np.asarray(sp)).astype(int)
    lo = np.maximum(zz.min(0) - mm, 0); hi = np.minimum(zz.max(0) + 1 + mm, tumor.shape)
    sl = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
    C, T, V, L, N = ct[sl], tumor[sl], vessel[sl], lab[sl], native[sl]
    din = ndi.distance_transform_edt(T, sampling=sp); dout = ndi.distance_transform_edt(~T, sampling=sp)
    core = T & (din > 1.5)
    if core.sum() < 20: core = T.copy()
    ring = (~T) & (dout > 2) & (dout <= 6) & np.isin(L, PANC) & (C > -50) & (C < 250)
    if ring.sum() < 50: ring = (~T) & (dout > 2) & (dout <= 6) & (C > -20) & (C < 250)
    ring_hu = float(np.median(C[ring])); target_core = max(ring_hu - delta_target, 10.0)
    vol_mm3 = T.sum() * float(np.prod(sp)); r_eq = (3 * vol_mm3 / (4 * np.pi)) ** (1 / 3)
    F = float(feather_mm) if feather_mm else float(np.clip(0.3 * r_eq, 2.0, 5.0))
    u = np.clip(din / F, 0, 1); alpha = u * u * (3 - 2 * u)
    sig = [1.0 / sp[0], 1.0 / sp[1], (1.0 / sp[2]) if sp[2] <= 1.5 else 0.0]
    host_lp = ndi.gaussian_filter(C, sig, mode='nearest'); hp = C - host_lp
    # labelled tumour never shows fat or a bright vessel: partial-fat voxels are replaced in proportion to fat content
    thr = min(20.0, ring_hu - 25.0)             # 'not parenchyma' threshold, relative for dark (non-contrast) hosts
    fatness = np.clip((thr - host_lp) / 40.0, 0, 1)
    bright = max(150.0, ring_hu + 60.0)        # strongly enhancing pancreas (~95-120 HU) is tissue, not 'bright'
    alpha = np.maximum(alpha, fatness); alpha[T & (C > bright)] = 1.0
    alpha[~T] = 0; alpha[V] = 0
    s = _rsig(hp[ring]); hpc = np.clip(hp, -4 * s, 4 * s)
    hp_used = hp * (1 - alpha) + hpc * alpha
    # base: host low-pass where it is pancreatic parenchyma; elsewhere in-painted from parenchyma (>20 HU, no partial fat),
    # with a smooth tissue-probability blend so there is no seam between kept and in-painted parts
    # L carries the tumour label (28) inside T, so parenchyma inside T is decided by HU, outside T by label
    tissue = (T | np.isin(L, PANC)) & (host_lp > thr) & (host_lp < bright) & ~V
    sb = [3.0 / x for x in sp]
    num = ndi.gaussian_filter(np.where(tissue, host_lp, 0.0), sb, mode='nearest')
    den = ndi.gaussian_filter(tissue.astype(float), sb, mode='nearest')
    fill = np.where(den > 1e-3, num / np.maximum(den, 1e-3), ring_hu)
    wt = np.clip(ndi.gaussian_filter(tissue.astype(float), [1.0 / x for x in sp], mode='nearest'), 0, 1)
    base = np.where(T, np.where(tissue, wt * host_lp + (1 - wt) * fill, fill), host_lp)
    # grain for replaced (fat/bright) parts: correlated noise matched to the ring's high-pass sigma and lag-1 correlation
    rr = ring[:-1]
    rho = float(np.corrcoef(hp[:-1][rr], hp[1:][rr])[0, 1]) if rr.sum() > 50 else 0.25
    gs = float(np.sqrt(-1 / (4 * np.log(np.clip(rho, 0.02, 0.6))))) if rho > 0.02 else 0.0
    g = np.random.default_rng(int(abs(ring_hu * 1000)) % (2 ** 31)).standard_normal(C.shape)
    if gs > 0: g = ndi.gaussian_filter(g, [gs, gs, 0.0])
    g = g - ndi.gaussian_filter(g, sig, mode='nearest')
    k2 = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], float)[:, :, None]   # match in-plane Laplacian energy of host grain
    g *= _rsig(ndi.convolve(hp, k2, mode='nearest')[ring]) / max(_rsig(ndi.convolve(g, k2, mode='nearest')[T | ring]), 1e-6)
    repl = np.where(T, 1 - wt, 0.0)
    hp_used = hp_used * (1 - repl) + g * repl
    Nf = np.where(np.isfinite(N), N, C)
    cand_lp = ndi.gaussian_filter(Nf, sig, mode='nearest')
    dev = cand_lp - float(np.median(cand_lp[core]))
    ring_sd = float(np.std(C[ring]))
    best = None
    # large tumours stay host-like (texture must match the organ); small ones may carry more DiffTumor structure
    lams = (0.0, 0.25) if vol_mm3 >= 5000 else ((0.25, 0.5, 0.75, 1.0) if vol_mm3 < 2000 else (0.0, 0.25, 0.5))
    for lam in lams:
        contrast = float(np.median(base[core])) - target_core
        for _ in range(8):
            mix = base - contrast + lam * dev
            out = C + alpha * (mix - host_lp) + (hp_used - hp)
            out[~T] = C[~T]; out[V] = C[V]
            err = target_core - float(np.median(out[core]))
            if abs(err) < 1.0: break
            contrast -= err
        sdr = float(np.std(out[core])) / max(ring_sd, 1e-3)
        if best is None or abs(sdr - sd_ratio_target) < abs(best[0] - sd_ratio_target):
            best = (sdr, lam, contrast, out.copy())
    sdr, lam, contrast, out = best
    fat_core = T & (out < min(target_core - 4 * s, -10.0))   # nothing inside the tumour label may look like fat
    out[fat_core] = target_core + g[fat_core]
    final = ct.copy(); final[sl] = out
    k = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], float)[:, :, None]
    lap = ndi.convolve(out, k, mode='nearest'); sdist = np.where(T, -din, dout)
    inner = (sdist > -1) & (sdist <= 0) & (out > -50); outer = (sdist > 0) & (sdist <= 1) & (out > -50)
    jump = float(np.median(out[outer]) - np.median(out[inner])) if inner.sum() > 10 and outer.sum() > 10 else None
    tc = T & (alpha >= 0.999)
    corr = float(np.corrcoef(out[tc], host_lp[tc])[0, 1]) if tc.sum() > 50 else None
    cal = dict(ring_HU=ring_hu, core_before=float(np.median(Nf[core])), core_after=float(np.median(out[core])),
               delta_before=ring_hu - float(np.median(Nf[core])), delta_after=ring_hu - float(np.median(out[core])),
               delta_target=delta_target, shift_HU=-contrast, refilled_fat_voxels=int(fat_core.sum()))
    qc = dict(grain_ratio=_rsig(lap[core]) / _rsig(lap[ring]), sd_ratio=sdr, lambda_difftumor=lam, feather_mm=F,
              edge_jump_HU=jump, edge_frac=(jump / (ring_hu - cal['core_after'])) if jump is not None
              and abs(ring_hu - cal['core_after']) >= 8 else None, corr_with_host_core=corr,
              inpainted_voxels=int((T & ~tissue).sum()), highpass_sigma_HU=s)
    return final, cal, qc
