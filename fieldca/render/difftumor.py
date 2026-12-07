"""Frozen DiffTumor texture sampling + compose_v4 (synth_v8 render stage, GPU by default).
Functions copied verbatim from GEN_V8_20261128/synth_v8.py unless noted."""
import hashlib, json, traceback
from pathlib import Path
import numpy as np
from fieldca.place.params import *  # noqa: F401,F403
from fieldca.place.plan import sha
from fieldca.render.compose import compose_v4
from fieldca.render import difftumor_assets as helper_mod


def sample_q(q, rng, lo=5, hi=95):
    return float(np.interp(rng.uniform(lo, hi), np.linspace(0, 100, len(q)), q))


def phase_of(ct, lab):
    a = lab == AORTA
    hu = float(np.median(ct[a])) if a.sum() > 100 else None
    return ('noncon' if hu is None or hu < 100 else ('weak' if hu < 150 else 'enh')), hu


def render_cases(case_dirs, device='cuda'):
    import importlib
    helper = helper_mod
    helper.verify_source_and_assets()
    sys.path.insert(0, str(helper.SOURCE))
    import torch, nibabel as nib
    from nibabel.processing import resample_from_to
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    dm = importlib.import_module('ldm.ddpm.diffusion'); ddim = importlib.import_module('ldm.ddpm.ddim')
    net = dm.Unet3D(dim=24, dim_mults=(1, 2, 4, 8), channels=17, out_dim=8).float().to(device)
    cpu_path = not helper.is_cuda(device)      # CUDA: unchanged code path; else redirect DiffTumor's hard-coded .cuda()
    if cpu_path:
        with helper.build_on(device, dm.VQGAN):
            diffusion = dm.GaussianDiffusion(net, image_size=24, num_frames=24, channels=17, timesteps=200, loss_type='l1',
                                             vqgan_ckpt=str(helper.AE), device=device).float().to(device)
    else:
        diffusion = dm.GaussianDiffusion(net, image_size=24, num_frames=24, channels=17, timesteps=200, loss_type='l1',
                                         vqgan_ckpt=str(helper.AE), device=device).float().to(device)
    ck = torch.load(str(helper.WEIGHT), map_location='cpu', weights_only=False)
    diffusion.load_state_dict(ck['ema'], strict=True); del ck
    diffusion.eval().requires_grad_(False); vq = diffusion.vqgan
    emin, emax = vq.codebook.embeddings.min(), vq.codebook.embeddings.max()
    sampler = ddim.DDIMSampler(diffusion, schedule='cosine')
    if cpu_path:
        helper.buffers_on(sampler, device)
    for d in case_dirs:
        d = Path(d); rec = dict(case_dir=str(d), status='RENDER_FAILED')
        try:
            meta = json.loads((d / 'meta_v2.json').read_text())
            ctimg = nib.load(meta['host_ct']); orig = nib.load(meta['host_label']); limg = nib.load(str(d / 'label_v2.nii.gz'))
            ct = ctimg.get_fdata(dtype=np.float64); lab0 = np.asarray(orig.dataobj).astype(np.int16)
            lab = np.asarray(limg.dataobj).astype(np.int16)
            tumor = lab == TUMOUR; vessel = np.isin(lab, VASC_PROTECT)
            assert not (tumor & vessel).any()
            sp = np.linalg.norm(ctimg.affine[:3, :3], axis=0)
            cropct, cropmask, cropaff = helper.prepare_model_crop(ctimg, tumor)
            seed = int.from_bytes(hashlib.sha256(('synth_v2|' + d.name).encode()).digest()[:4], 'big')
            x = torch.from_numpy(np.clip((cropct + 175) / 425, 0, 1) * 2 - 1)[None, None].permute(0, 1, 4, 2, 3).to(device)
            m = torch.from_numpy(cropmask.astype(np.float32))[None, None].permute(0, 1, 4, 2, 3).to(device)
            with torch.inference_mode():
                zm = vq.encode(x * (1 - m), quantize=False, include_embeddings=True)
                ml = torch.nn.functional.interpolate(m, size=zm.shape[-3:], mode='nearest')
                if not bool(ml.any()):   # tiny lesion vanished at 4 mm latent grid: condition on its 4 mm cover
                    ml = (torch.nn.functional.adaptive_max_pool3d(m, zm.shape[-3:]) > 0).float()
                    rec['latent_mask'] = 'maxpool_cover_for_small_lesion'
                back = torch.nn.functional.interpolate(ml, size=m.shape[-3:], mode='nearest')
                rec['latent_mask_dice'] = float(2 * (back * m).sum() / (back.sum() + m.sum()))
                cond = torch.cat([2 * (zm - emin) / (emax - emin) - 1, ml * 2 - 1], dim=1)
                if cpu_path:
                    torch.manual_seed(seed)
                else:
                    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
                noise = torch.randn((1, 8, 24, 24, 24), device=device)
                z, _ = sampler.sample(S=50, conditioning=cond, batch_size=1, shape=(8, 24, 24, 24), x_T=noise, eta=0.,
                                      verbose=False, log_every_t=1000)
                y = vq.decode((z + 1) / 2 * (emax - emin) + emin, quantize=True)
                cand = ((y[0, 0].permute(1, 2, 0) + 1) / 2 * 425 - 175).cpu().numpy().astype(np.float32)
            native = resample_from_to(nib.Nifti1Image(cand, cropaff), (ctimg.shape, ctimg.affine), order=1,
                                      cval=np.nan).get_fdata(dtype=np.float64)
            assert np.isfinite(native[tumor]).all()
            small = meta['shape']['volume_ml'] < 2.0
            phase, aorta = phase_of(ct, lab0)
            rng = np.random.default_rng(seed)
            dr = meta['slot'].get('delta_range')
            delta = float(rng.uniform(*dr)) if dr else max(sample_q(DELTA_Q[phase], rng, 10, 95), -5.0)
            # evidence rule (v4): a duct-contact tumour without upstream dilation has no secondary sign, so it must be
            # visible by density itself (iso-dense lesions without any image evidence teach invisible labels)
            if (meta.get('duct') or {}).get('obstructed') is False:
                for _ in range(100):
                    if delta >= 10.0: break
                    delta = sample_q(DELTA_Q[phase], rng, 10, 95)
                delta = max(delta, 10.0); rec['delta_rule'] = 'no_dilation_min10'
            np.savez_compressed(d / 'difftumor_candidate.npz', cand=cand.astype(np.float16), cropaff=cropaff)
            ct_in = ct
            if (d / 'narrowed.npz').exists():
                from scipy import ndimage as ndi_
                zn = np.load(d / 'narrowed.npz'); assert tuple(zn['shape']) == ct.shape
                nar = np.zeros(ct.shape, bool); nar.flat[zn['idx']] = True
                assert tumor[nar].all()
                bb = np.argwhere(nar); mm_ = np.ceil(12 / np.asarray(sp)).astype(int)
                lo_ = np.maximum(bb.min(0) - mm_, 0); hi_ = np.minimum(bb.max(0) + 1 + mm_, ct.shape)
                s_ = tuple(slice(int(a), int(b)) for a, b in zip(lo_, hi_))
                dn = ndi_.distance_transform_edt(~nar[s_], sampling=sp)
                par = (dn <= 10) & np.isin(lab0[s_], PANC) & (ct[s_] > -20) & (ct[s_] < 250)
                pval = float(np.median(ct[s_][par])) if par.sum() >= 30 else float(np.median(ct[tumor & ~nar]))
                lp = ndi_.gaussian_filter(ct[s_], [1.0 / x for x in sp])
                ct_in = ct.copy()
                ct_in[s_][nar[s_]] = pval + (ct[s_] - lp)[nar[s_]]
                rec['narrowed_base'] = dict(voxels=int(nar.sum()), parenchyma_HU=pval, host_lumen_HU=float(np.median(ct[nar])))
            final, rec['calibration'], rec['qc'] = compose_v4(ct_in, lab, tumor, vessel, tuple(sp), native, delta,
                                                              feather_mm=meta['slot'].get('feather_mm'))
            rec['compose'] = 'v4.4_host_modulated'
            rec['noise'] = dict(status='HOST_HIGHPASS_KEPT')
            tube = np.zeros(ct.shape, bool)
            assert not (d / 'duct_tube.npz').exists(), 'duct-obstruction cases (synth_v4) are not supported'
            final = np.rint(final)
            keep = ~(tumor | tube)
            assert np.array_equal(final[keep], np.rint(ct[keep])), 'outside tumour+lumen changed'
            hdr = ctimg.header.copy(); img = nib.Nifti1Image(final.astype(np.int16), ctimg.affine, hdr)
            img.set_data_dtype(np.int16); img.header.set_slope_inter(1.0, 0.0)
            nib.save(img, str(d / 'ct_v2.nii.gz'))
            fat_in_label = float((final[tumor] < -30).mean())
            rec.update(status='RENDERED', phase=phase, aorta_HU=aorta, ct_v2_sha256=sha(d / 'ct_v2.nii.gz'),
                       fat_inside_tumour_label=fat_in_label, tumour_HU_median=float(np.median(final[tumor])),
                       small=small)
        except Exception:
            rec['traceback'] = traceback.format_exc()
        (d / 'render_v2.json').write_text(json.dumps(rec, indent=1))
        print(json.dumps({k: rec.get(k) for k in ('case_dir', 'status', 'phase', 'latent_mask_dice')}), flush=True)
