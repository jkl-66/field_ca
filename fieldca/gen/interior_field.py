"""Field-based lesion interior (render option interior='field'; design item 2026-12-04, lead prototype visqc_lead/proto_field.py).

TRAIN finding (fieldca.calib.interior, INTERIOR_TRAIN): the lesion core is not more heterogeneous than the parenchyma; in contrast
phases it is smoother (sd_core / sd_par ~0.8) with a shorter low-pass correlation length, and the centre is 2-4 HU darker. So the
interior is homogenisation: a tumour density u REPLACES the host's lobular low-frequency structure, plus a small density-linked
darkening; it is not an added pattern. In compose_c7 the DiffTumor deviation is replaced by
    dev = u * (fill - host_lp) + a * u          (fill = compose_c7's smooth local tissue level, host_lp its host low-pass)
and goes through the same lambda / sd_ratio selection; edge model, PSF, grain and intrinsic value are unchanged.

u (density in [0, 1], zero outside the label): Fisher-KPP  du/dt = D lap(u) + r(x) u (1 - u)  on the lesion mask, zero flux across
the label (a neighbour outside the mask contributes no flux), explicit Euler, dt = 0.2 min(sp)^2 / (6 D).
  seed     the field-CA growth seed when the grow stage recorded it in full-grid voxel indices of the host CT
           (meta_v2 'seed_full', grow v3b onward) and it lies in the final mask; otherwise the deepest voxel (max inscribed
           radius); initial u = Gaussian blob sigma 1.5 mm at the seed (prototype value).
  rate     r(x) = r0 exp(sig_r g(x)), g = unit-variance Gaussian random field, correlation length ell (Gaussian filter of white
           noise, sigma ell); D = 1 mm^2, r0 = 1 (units of time: only D / r0 and the stopping time matter).
  stop     fixed time scaled by the lesion: t_end = kappa r_max / c, c = 2 sqrt(D r0) the KPP front speed, r_max the max inscribed
           radius; kappa = 1 lets the front reach the label from a central seed. No state-dependent stopping rule (one-sided
           artefacts).
  kappa, sig_r, ell are calibrated on TRAIN interior descriptors (fieldca.calib.field_cal, FIELD_CAL.json).
  a        TRAIN centre-minus-periphery (INTERIOR_TRAIN cells, class x phase with n >= 10, else the class pooled value).
  cyst     u = 1 inside the label (fluid: complete replacement of the parenchymal architecture), lambda = 1.
Random numbers: seed sha256('field|' + case_dir_name) (as the DiffTumor sampler seeds by case name)."""
import hashlib
import numpy as np

D_DIFF, R0, BLOB_MM = 1.0, 1.0, 1.5
DEFAULT = dict(kappa=1.0, sig_r=0.5, ell=3.0)      # prototype values; replaced by FIELD_CAL.json 'chosen' when present
LAMS_FIELD = (0.0, 0.25, 0.5, 0.75, 1.0)


def case_rng(name):
    return np.random.default_rng(int.from_bytes(hashlib.sha256(('field|' + name).encode()).digest()[:4], 'big'))


def grf(shape, sp, ell, rng):
    from scipy import ndimage as ndi
    g = ndi.gaussian_filter(rng.standard_normal(shape), [ell / x for x in sp])
    return (g - g.mean()) / (g.std() + 1e-9)


def kpp(T, sp, seed, kappa, sig_r, ell, rng, max_steps=20000):
    """u on the crop mask T (bool). seed: voxel index in T's frame or None (deepest voxel). Returns (u, info)."""
    from scipy import ndimage as ndi
    din = ndi.distance_transform_edt(T, sampling=sp)
    rmax = float(din.max())
    src = 'deepest_voxel'
    if seed is not None and all(0 <= s < n for s, n in zip(seed, T.shape)) and T[tuple(seed)]:
        src = 'growth_seed'
    else:
        seed = np.unravel_index(int(np.argmax(din)), T.shape)
    zz = np.indices(T.shape).astype(float)
    d2 = sum(((zz[i] - seed[i]) * sp[i]) ** 2 for i in range(3))
    u = np.where(T, np.exp(-d2 / (2 * BLOB_MM ** 2)), 0.0)
    r = R0 * np.exp(sig_r * grf(T.shape, sp, ell, rng)) if sig_r > 0 else np.full(T.shape, R0)
    dt = 0.2 * min(sp) ** 2 / (2 * D_DIFF * 3)
    t_end = kappa * rmax / (2 * np.sqrt(D_DIFF * R0))
    n = int(min(max_steps, np.ceil(t_end / dt)))
    nbT = [[np.roll(T, sh, axis=ax) for sh in (1, -1)] for ax in range(3)]
    for _ in range(n):
        lap = np.zeros_like(u)
        for ax in range(3):
            for k, sh in enumerate((1, -1)):
                nb = np.roll(u, sh, axis=ax)
                lap += np.where(nbT[ax][k], nb - u, 0.0) / sp[ax] ** 2     # zero flux across the label
        u = np.where(T, u + dt * (D_DIFF * lap + r * u * (1 - u)), 0.0)
    return np.clip(u, 0, 1), dict(seed_source=src, seed=[int(s) for s in seed], r_max_mm=rmax, t_end=float(t_end), steps=n,
                                  dt=float(dt), capped=bool(n == max_steps), u_median=float(np.median(u[T])))


def a_target(it, cls, ph, min_n=10):
    """TRAIN centre-minus-periphery: class x phase cell (n >= min_n) else class pooled; returns (a, source)."""
    c = (it.get('cells') or {}).get('%s|%s' % (cls, ph))
    if c and (c['centre_minus_periphery'].get('n') or 0) >= min_n and c['centre_minus_periphery']['median'] is not None:
        return float(c['centre_minus_periphery']['median']), 'TRAIN %s|%s (n %d)' % (cls, ph, c['centre_minus_periphery']['n'])
    c = (it.get('classes') or {}).get(cls)
    if c and c['centre_minus_periphery']['median'] is not None:
        return float(c['centre_minus_periphery']['median']), 'TRAIN %s pooled (n %d)' % (cls, c['centre_minus_periphery']['n'])
    return 0.0, 'none'


def density(tumor, sp, cls, name, seed_full=None, params=None):
    """Full-volume u (float32) for the lesion mask; cyst -> 1 inside. Returns (u, info)."""
    p = dict(DEFAULT, **(params or {}))
    u = np.zeros(tumor.shape, np.float32)
    if cls == 'cyst':
        u[tumor] = 1.0
        return u, dict(cyst_u_one=True, params=p)
    zz = np.argwhere(tumor); lo = np.maximum(zz.min(0) - 2, 0); hi = np.minimum(zz.max(0) + 3, tumor.shape)
    sl = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
    seed = None if seed_full is None else [int(s) - int(l) for s, l in zip(seed_full, lo)]
    uc, info = kpp(tumor[sl], sp, seed, p['kappa'], p['sig_r'], p['ell'], case_rng(name))
    u[sl] = uc
    info['params'] = p
    return u, info


# ---- P5 (stage B, 2026-12-04): lesion grain carried by the density u -------------------------------------------------------
# Prior: dense tumour cellularity / desmoplastic stroma replaces the lobular acinar pattern, so the lesion interior is more
# homogeneous than parenchyma (TRAIN core/par < 1, wider ACF). No new noise: the grain is the host's OWN high-pass x (the same
# array compose_c7 already uses), smoothed in-plane to correlation length ell and set to amplitude beta x the host grain:
#     x_P5 = (1 - u) x + u beta k G_ell(x),   k = rsd(x[ring]) / rsd(G_ell(x)[ring])   (k G_ell(x) has the host grain's level)
# beta, ell: fitted on PanTS TRAIN only (fieldca.calib.p5_cal, P5_CAL.json) per class x phase; with P5 the low-pass is fully
# homogenised (lambda = 1, u carries it), so the lambda / sd_ratio selection is not used.

def p5_grain(x, U, ring, sp, beta, ell):
    from scipy import ndimage as ndi
    xs = ndi.gaussian_filter(x, [ell / sp[0], ell / sp[1], 0.0], mode='nearest') if ell > 0 else x
    rs = lambda v: 1.4826 * float(np.median(np.abs(v - np.median(v))))
    k = rs(x[ring]) / max(rs(xs[ring]), 1e-6)
    return (1.0 - U) * x + U * float(beta) * k * xs


def p5_params(cal, cls, ph):
    """(dict(beta, ell), source) from P5_CAL.json: the class x phase fit, else the class-pooled fit (flagged)."""
    c = cal['cells'].get('%s|%s' % (cls, ph))
    if c is None: raise KeyError('P5_CAL has no cell %s|%s' % (cls, ph))
    return dict(beta=float(c['beta']), ell=float(c['ell'])), c['source']


# ---- factorised texture (stage B2, 2026-12-04): out = N_host + (1 - u) S_host + u T --------------------------------------
# The host high-pass hp (compose_c7) is split into scan noise N and tissue structure S with an in-plane Wiener gain built from
# the SAME scan's noise power spectrum (aorta lumen, label 3, >= 3 mm inside: homogeneous blood) and the pancreas power
# spectrum (labels 17-20): H(f) = max(P_panc(f) - P_noise(f), 0) / P_panc(f), radial in cycles / mm. S = F^-1[H F(hp)],
# N = hp - S. Inside the lesion the grain becomes N + (1 - u) S (noise kept, lobular structure replaced by tumour u);
# the low-pass part is homogenised by u with lambda = 1 as in the field arm; the level T is the slot's image target.
# Not a fixed frequency cutoff: H comes from the two measured spectra of the scan. TRAIN support: B2 P-A (DESIGN).
PATCH = 12


def _patch_psd(ct, region, sp, max_patches=400):
    """Mean in-plane periodogram of PATCH x PATCH patches fully inside region (Hann window, mean removed)."""
    from scipy import ndimage as ndi
    ok = ndi.binary_erosion(region, np.ones((PATCH, PATCH, 1), bool), border_value=0)
    idx = np.argwhere(ok)
    if len(idx) < 10: return None, 0
    rng = np.random.default_rng(0)
    idx = idx[rng.permutation(len(idx))[:max_patches]]
    w = np.outer(np.hanning(PATCH), np.hanning(PATCH)); h = PATCH // 2
    P = np.zeros((PATCH, PATCH))
    for x, y, z in idx:
        p = ct[x - h:x - h + PATCH, y - h:y - h + PATCH, z].astype(np.float64)
        if p.shape != (PATCH, PATCH): continue
        p = (p - p.mean()) * w
        P += np.abs(np.fft.fft2(p)) ** 2
    return P / len(idx), int(len(idx))


def wiener_gain(ct, lab, sp, zrange=None):
    """Radial Wiener gain of the scan: (f_cyc_per_mm, H, info) or (None, None, info) when a spectrum is missing."""
    from scipy import ndimage as ndi
    sl = slice(None) if zrange is None else slice(*zrange)
    a = np.zeros(lab.shape, bool); a[:, :, sl] = lab[:, :, sl] == 3
    if a.any():
        az = np.argwhere(a); lo = np.maximum(az.min(0) - 2, 0); hi = np.minimum(az.max(0) + 3, a.shape)
        s3 = tuple(slice(x, y) for x, y in zip(lo, hi))
        a2 = np.zeros(lab.shape, bool); a2[s3] = a[s3] & (ndi.distance_transform_edt(a[s3], sampling=sp) >= 3.0); a = a2
    g = np.zeros(lab.shape, bool); g[:, :, sl] = np.isin(lab[:, :, sl], (17, 18, 19, 20))
    Pn, nn = _patch_psd(ct, a, sp); Pt, nt = _patch_psd(ct, g, sp)
    info = dict(noise_patches=nn, panc_patches=nt)
    if Pn is None or Pt is None: return None, None, info
    fx = np.fft.fftfreq(PATCH, sp[0]); fy = np.fft.fftfreq(PATCH, sp[1])
    fr = np.sqrt(fx[:, None] ** 2 + fy[None, :] ** 2)
    bins = np.linspace(0, fr.max() + 1e-9, 8)
    f, H = [], []
    for b0, b1 in zip(bins[:-1], bins[1:]):
        m = (fr >= b0) & (fr < b1)
        if not m.any(): continue
        pn, pt = float(Pn[m].mean()), float(Pt[m].mean())
        f.append(float((b0 + b1) / 2)); H.append(max(pt - pn, 0.0) / max(pt, 1e-9))
    info.update(f=f, H=H, noise_var=float(Pn.sum() / (np.hanning(PATCH) ** 2).sum() ** 2), panc_var=float(Pt.sum() / (np.hanning(PATCH) ** 2).sum() ** 2))
    return np.asarray(f), np.asarray(H), info


def factorised_grain(hp, U, sp, f, H):
    """grain = N + (1 - U) S with S = in-plane Wiener part of hp (per slice FFT, radial gain interpolated)."""
    nx, ny = hp.shape[0], hp.shape[1]
    fx = np.fft.fftfreq(nx, sp[0]); fy = np.fft.fftfreq(ny, sp[1])
    G = np.interp(np.sqrt(fx[:, None] ** 2 + fy[None, :] ** 2), f, H)
    S = np.real(np.fft.ifft2(np.fft.fft2(hp, axes=(0, 1)) * G[:, :, None], axes=(0, 1)))
    return (hp - S) + (1.0 - U) * S
