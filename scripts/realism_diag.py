"""Diagnosis of the model-response realism gap (measurement only; nothing here feeds the generator or its QC).

Input: one or more scripts/realism.py output dirs (REALISM.json rows: synthetic cases of every arm and their matched REAL TRAIN
lesions, with the official-model predictions already scored).
  probs   (GPU) official PanTS model (same predictor settings as realism.py) with probabilities returned in memory; the lesion
          region channel (the region whose labels are exactly {28}) is kept in the reader's array space, where image, label and the
          saved realism prediction are all read by the same reader (checked: thresholded channel and returned seg vs the saved
          prediction; lesion component matched by its voxel count from REALISM.json) and summarised
          inside the scored lesion component: mean, p90, max, fraction > 0.5; plus the max outside the lesion within 5 mm and
          over the rest of the gland (17-21). -> OUT/PROBS.json
  signs   (CPU) TRAIN operators on the same lesion components: fieldca.calib.lesion_signs.lesion_ops (image delta = ring 1-5 mm
          pancreas median - lesion median, edge_grad, bulge = local gland thickness / far gland p90, duct_near_mm = max duct
          diameter 5-40 mm from the lesion, grain_ratio, sd_ratio), case level tail_p90_mm (tail thickness; atrophy) and
          duct_max_mm, and fieldca.calib.interior descriptors. -> OUT/SIGNS.json
  report  paired effect sizes: per synthetic case, synthetic value - median of its matched real lesions; median over cases with
          bootstrap 95 % CI (2000 resamples), per arm and class; plus the iso check (image delta vs drawn intrinsic delta, real
          TRAIN iso from LESION_TARGETS vs synthetic). -> OUT/DIAG.json, OUT/DIAG.txt
  operators (CPU) drawing operator vs class operator on every rendered synthetic lesion of the given RUN dirs (see the
          section comment). -> OUT/OPERATORS.json, OUT/OPERATORS.txt
p_* on REAL TRAIN lesions are reported only, labelled "seen in training (fold_all)": the official weights were trained on all
PanTS TRAIN, so they are not a realism reference (synthetic arm vs synthetic arm only).
usage: python scripts/realism_diag.py probs|signs|report OUT_DIR REALISM_DIR [REALISM_DIR ...]
       python scripts/realism_diag.py operators OUT_DIR RUN_DIR [RUN_DIR ...]"""
import json, os, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fieldca import site as _site            # noqa: E402

TUM = 28


def rows_of(dirs):
    out = []
    for d in dirs:
        R = json.loads((Path(d) / 'REALISM.json').read_text())
        runs = R['runs']
        for r in R['rows']:
            r = dict(r, realism_dir=Path(d).name, first_run=runs[0])
            out.append(r)
    return out


def lesion_component(lab, comp):
    from scipy import ndimage as ndi
    cc, n = ndi.label(lab == TUM, np.ones((3, 3, 3)))
    if comp is None:
        comp = int(np.argmax(np.bincount(cc.ravel())[1:]) + 1)
    return cc == comp


def probs(out, dirs):
    import torch
    from scipy import ndimage as ndi
    os.environ.setdefault('nnUNet_compile', 'false')
    for k in ('nnUNet_raw', 'nnUNet_preprocessed', 'nnUNet_results'):
        os.environ.setdefault(k, str(_site.root('scratch')))
    import nnunetv2.inference.predict_from_raw_data as PR
    from nnunetv2.training.nnUNetTrainer.variants.data_augmentation.nnUNetTrainerNoMirroring import nnUNetTrainer_onlyMirror01
    _orig = PR.recursive_find_trainer_class_by_name
    PR.recursive_find_trainer_class_by_name = lambda n, *a, **kw: (nnUNetTrainer_onlyMirror01 if n == 'nnUNetTrainer_onlyMirror01_PanCrop'
                                                                   else _orig(n, *a, **kw))
    pred = PR.nnUNetPredictor(tile_step_size=0.5, use_gaussian=True, use_mirroring=True, perform_everything_on_device=True,
                              device=torch.device('cuda', 0), verbose=False, verbose_preprocessing=False, allow_tqdm=False)
    pred.initialize_from_trained_model_folder(str(_site.inp('official_model')), use_folds=('all',), checkpoint_name='checkpoint_final.pth')
    lm = pred.label_manager
    if lm.has_regions:                                    # sigmoid channels, one per foreground region (no background channel)
        regs = [tuple(int(v) for v in np.atleast_1d(r)) for r in lm.foreground_regions]
        ch = [i for i, r in enumerate(regs) if set(r) == {TUM}]
    else:                                                  # softmax channels over all labels
        regs = [int(v) for v in lm.all_labels]
        ch = [i for i, r in enumerate(regs) if r == TUM]
    assert len(ch) == 1, regs
    ch = ch[0]
    print('CHANNEL', ch, 'has_regions', lm.has_regions, regs[ch], flush=True)
    rw = pred.plans_manager.image_reader_writer_class()
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    fp = out / 'PROBS.json'
    res = json.loads(fp.read_text()) if fp.exists() else {}
    for r in rows_of(dirs):
        if r['id'] in res: continue
        # everything in the reader's array space (image, label and the saved realism prediction read by the same reader), so no
        # orientation bookkeeping; spacing = props['spacing'] in that axis order
        img, props = rw.read_images([r['ct']])
        seg, pr = pred.predict_single_npy_array(img, props, None, None, True)
        po = np.asarray(pr[ch], np.float32); del pr
        seg = np.asarray(seg)
        lab = np.asarray(rw.read_seg(r['label'])[0][0]).astype(np.int16)
        saved = np.asarray(rw.read_seg(r['pred'])[0][0]).astype(np.int16)
        sp = tuple(float(x) for x in props['spacing'])
        agree = dict(shape_ok=bool(po.shape == saved.shape == lab.shape))
        if agree['shape_ok']:
            a, b = (po > 0.5), (saved == TUM)
            agree.update(lesion_vox_saved=int(b.sum()), lesion_vox_prob=int(a.sum()), mismatch_prob_vs_saved=int((a != b).sum()),
                         seg_equal_saved=bool(np.array_equal(seg == TUM, b)))
        cc, n = ndi.label(lab == TUM, np.ones((3, 3, 3)))
        sizes = np.bincount(cc.ravel())[1:]
        if r['comp'] is None:
            k = int(np.argmax(sizes) + 1)
        else:
            hits = [i + 1 for i, v in enumerate(sizes) if v == r['lesion_vox']]
            k = hits[0] if len(hits) == 1 else None
        agree['component_match'] = k is not None
        if not agree['shape_ok'] or k is None:
            res[r['id']] = dict(arm=r['arm'], check=agree); fp.write_text(json.dumps(res, indent=1)); continue
        t = cc == k
        agree['lesion_vox_equal_realism'] = bool(int(t.sum()) == r['lesion_vox'])
        d_out = ndi.distance_transform_edt(~t, sampling=sp)
        shell = (~t) & (d_out <= 5.0)
        gl = np.isin(lab, (17, 18, 19, 20, 21)) & (d_out > 5.0)
        v = po[t]
        res[r['id']] = dict(arm=r['arm'], run=r.get('run'), cls=r['cls'], phase=r['phase'], ml=r['ml'], detected=r['detected'],
                            dice=r['dice'], check=agree, p_mean=float(np.mean(v)), p_p90=float(np.percentile(v, 90)),
                            p_max=float(np.max(v)), frac_gt05=float(np.mean(v > 0.5)),
                            p_max_shell5=float(po[shell].max()) if shell.any() else None,
                            p_max_gland_rest=float(po[gl].max()) if gl.any() else None)
        print('PROB', r['id'], json.dumps({k_: res[r['id']][k_] for k_ in ('p_mean', 'p_max', 'frac_gt05', 'check')}), flush=True)
        fp.write_text(json.dumps(res, indent=1))
    return res


def _signs_one(r):
    from fieldca.calib import lesion_signs as LS
    from fieldca.calib import interior as IN
    from fieldca.calib.lesion_targets import core_depth
    try:
        ct, lab, sp = LS.load(r['ct'], r['label'])
        sl, C, L, G, lap, grad, D, case = LS.case_arrays(ct, lab, sp)
        tf = lesion_component(lab, r['comp'])             # numbered on the full array, as in realism.py / LESION_TARGETS
        o = LS.lesion_ops(C, L, tf[sl], sp, D, G, lap, grad)
        Dd = core_depth(_site.inp('psf_train'))['depth_mm']
        it = IN.measure_lesion(ct, lab, tf, sp, Dd)
        o.update({k: it.get(k) for k in ('centre_minus_periphery', 'sd_core', 'sd_core_over_par', 'acf_fwhm_mm', 'status')})
        o.update(tail_p90_mm=case.get('tail_p90_mm'), duct_max_mm=case.get('duct_max_mm'), gland_ml=case.get('gland_ml'))
        return r['id'], o
    except Exception as e:
        return r['id'], dict(error=repr(e))


def signs(out, dirs, nproc=16):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    R = rows_of(dirs)
    with Pool(nproc) as p:
        res = dict(p.map(_signs_one, R, chunksize=1))
    (out / 'SIGNS.json').write_text(json.dumps(res, indent=1, default=float))
    return res


def boot_med(x, n=2000, seed=0):
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], float)
    if not len(x): return dict(n=0, median=None, ci95=None)
    b = np.median(np.random.default_rng(seed).choice(x, (n, len(x))), 1)
    return dict(n=int(len(x)), median=float(np.median(x)), ci95=[float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))])


METRICS = ('p_mean', 'p_p90', 'p_max', 'frac_gt05', 'p_max_shell5', 'HU_med', 'ring_HU', 'delta', 'edge_grad', 'bulge', 'duct_near_mm',
           'duct_max_mm', 'tail_p90_mm', 'grain_ratio', 'sd_ratio', 'centre_minus_periphery', 'sd_core_over_par', 'acf_fwhm_mm',
           'max_inscribed_mm')                    # delta = ring - lesion (TRAIN class operator; > 0 darker than the ring)


def report(out, dirs):
    out = Path(out)
    R = rows_of(dirs)
    P, S = {}, {}
    for src in [out] + [out.parent / Path(d).name for d in dirs]:    # pooled report: per-realism-dir outputs live in sibling dirs
        if (src / 'PROBS.json').exists(): P.update(json.loads((src / 'PROBS.json').read_text()))
        if (src / 'SIGNS.json').exists(): S.update(json.loads((src / 'SIGNS.json').read_text()))
    out.mkdir(parents=True, exist_ok=True)
    val = {r['id']: dict(P.get(r['id'], {}), **S.get(r['id'], {})) for r in R}
    real_by = {}
    for r in R:
        if r['arm'] == 'real':
            case = r['matched_to'].split('_', 1)[1][len(r['first_run']) + 1:]            # SYN_<first run>_<case dir>
            real_by.setdefault((r['realism_dir'], case), []).append(r['id'])
    syn = [r for r in R if r['arm'] == 'synthetic']
    res = dict(paired={}, unpaired={}, n_real=sum(1 for r in R if r['arm'] == 'real'))
    for arm in sorted({'field' if r['run'].endswith('_field') else 'difftumor' for r in syn}):
        A = [r for r in syn if ('field' if r['run'].endswith('_field') else 'difftumor') == arm]
        for grp in sorted({r['cls'] for r in A}) + ['all']:
            G = [r for r in A if grp == 'all' or r['cls'] == grp]
            d = {}
            for k in METRICS:
                diffs, sv, rv = [], [], []
                for r in G:
                    reals = real_by.get((r['realism_dir'], r['case']), [])
                    x = val[r['id']].get(k); y = [val[i].get(k) for i in reals if val[i].get(k) is not None]
                    if x is not None: sv.append(x)
                    rv += y
                    if x is not None and y: diffs.append(x - float(np.median(y)))
                d[k] = dict(diff=boot_med(diffs), syn=boot_med(sv), real=boot_med(rv))
            res['paired']['%s|%s' % (arm, grp)] = d
    # iso check: drawing operator (blur-free intrinsic delta) vs class operator (image delta) on REAL TRAIN iso lesions, and the
    # same pair on the synthetic iso cases
    lt = json.loads(_site.inp('lesion_targets').read_text())
    iso = {}
    for ph in ('Non-contrast', 'Arterial', 'Venous'):
        L = [l for l in lt['lesions'] if l['cls'] == 'iso' and l['phase'] == ph and l.get('m') and l['m'].get('delta_intr') is not None]
        iso[ph] = dict(n=len(L), image_delta=boot_med([l['delta'] for l in L]), intrinsic_delta=boot_med([l['m']['delta_intr'] for l in L]),
                       image_minus_intrinsic=boot_med([l['delta'] - l['m']['delta_intr'] for l in L if l['delta'] is not None]),
                       share_image_delta_gt0=float(np.mean([l['delta'] > 0 for l in L if l['delta'] is not None])) if L else None,
                       image_delta_q=[float(v) for v in np.percentile([l['delta'] for l in L if l['delta'] is not None], [5, 25, 50, 75, 95])] if L else None)
    synth_iso = []
    for r in syn:
        if r['cls'] != 'iso': continue
        cdir = Path(r['ct']).parent
        slot = json.loads((cdir / 'meta_v2.json').read_text())['slot']
        cal = json.loads((cdir / 'render_v2.json').read_text())['calibration']
        synth_iso.append(dict(id=r['id'], phase=r['phase'], ml=r['ml'], drawn_delta_intr=slot.get('delta_target'),
                              intrinsic_target_HU=cal.get('intrinsic_target_HU'), ring_HU_render=cal.get('ring_HU'),
                              image_delta=val[r['id']].get('delta'), detected=r['detected'], p_max=val[r['id']].get('p_max')))
    res['iso'] = dict(real_train=iso, synthetic=synth_iso)
    (out / 'DIAG.json').write_text(json.dumps(res, indent=1, default=float))
    L = ['REALISM DIAG (paired: synthetic - median of its matched real; median [95 % CI] over synthetic cases)',
         'p_* on REAL lesions: seen in training (fold_all official weights trained on all PanTS TRAIN) - reported only, never a '
         'reference; model-based comparison is synthetic arm vs synthetic arm only. delta = ring - lesion (> 0 darker).']
    f = lambda s: '-' if s['median'] is None else '%.2f [%.2f, %.2f] n%d' % (s['median'], s['ci95'][0], s['ci95'][1], s['n'])
    for key, d in res['paired'].items():
        L.append('== %s' % key)
        for k in METRICS:
            tag = '  [real: seen in training (fold_all); not a reference]' if k.startswith('p_') else ''
            L.append('  %-24s diff %-28s syn %-28s real %s%s' % (k, f(d[k]['diff']), f(d[k]['syn']), f(d[k]['real']), tag))
    L.append('== iso: REAL TRAIN image delta (class operator) vs blur-free intrinsic delta (drawing operator)')
    for ph, v in iso.items():
        L.append('  %-12s n %3d image %s intrinsic %s image-intrinsic %s share image delta > 0: %s q5..q95 %s' % (
            ph, v['n'], f(v['image_delta']), f(v['intrinsic_delta']), f(v['image_minus_intrinsic']),
            None if v['share_image_delta_gt0'] is None else round(v['share_image_delta_gt0'], 2),
            v['image_delta_q'] and [round(x, 1) for x in v['image_delta_q']]))
    for s in synth_iso:
        L.append('  synthetic %s %s ml %.1f drawn delta_intr %s image delta %s detected %s p_max %s' % (
            s['id'][-28:], s['phase'], s['ml'], s['drawn_delta_intr'], s['image_delta'], s['detected'],
            None if s['p_max'] is None else round(s['p_max'], 3)))
    (out / 'DIAG.txt').write_text('\n'.join(L) + '\n'); print('\n'.join(L))


# ---------------------------------------------------------------------------------------------------------------- operators
# Does the drawing operator (blur-free intrinsic delta, fieldca.calib.lesion_targets: ring 2-6 mm pancreas - core at depth
# >= D) reproduce the class operator (image delta, lesion_calib / lesion_signs: ring 1-5 mm pancreas - whole-label median)?
# Per rendered synthetic lesion: drawn delta_intr (slot), realised intrinsic (render calibration), delta_intr re-measured
# with the TRAIN operator (lesion_targets.measure_case) and the image delta (lesion_signs.lesion_ops). Compared with REAL
# TRAIN lesions of the same class x phase: (image - intrinsic) shift, and the position of each synthetic image delta in
# the TRAIN image-delta distribution of its class x phase x size bin (PIT = share of TRAIN lesions with delta <= value;
# uniform on [0, 1] with median 0.5 when the synthetic distribution matches).
def _op_one(d):
    from fieldca.calib import lesion_signs as LS
    from fieldca.calib import lesion_targets as LTm
    try:
        meta = json.loads((d / 'meta_v2.json').read_text()); slot = meta['slot']
        rr = json.loads((d / 'render_v2.json').read_text()); cal = rr.get('calibration') or {}
        ct, lab, sp = LS.load(d / 'ct_v2.nii.gz', d / 'label_v2.nii.gz')
        tf = lesion_component(lab, None)
        sl, C, L, G, lap, grad, D, case = LS.case_arrays(ct, lab, sp)
        o = LS.lesion_ops(C, L, tf[sl], sp, D, G, lap, grad)
        from scipy import ndimage as ndi
        cc, _ = ndi.label(lab == TUM, np.ones((3, 3, 3)))
        comp = int(np.argmax(np.bincount(cc.ravel())[1:]) + 1)
        Dd = LTm.core_depth(_site.inp('psf_train'))['depth_mm']
        _, m = LTm.measure_case((d.name, str(d / 'ct_v2.nii.gz'), str(d / 'label_v2.nii.gz'), [comp], Dd))
        m = m.get(comp, {})
        return dict(run=d.parent.parent.name, case=d.name, cls=slot['att_class'], phase=slot['phase'], ml=o.get('ml') or m.get('ml'),
                    ml_label=m.get('ml'), drawn_delta_intr=slot.get('delta_target'), drawn_core_HU=slot.get('core_HU_target'),
                    render_ring_HU=cal.get('ring_HU'), render_intrinsic_HU=cal.get('intrinsic_target_HU'),
                    render_delta_intr=(cal['ring_HU'] - cal['intrinsic_target_HU']) if cal.get('intrinsic_target_HU') is not None else None,
                    clamped=cal.get('intrinsic_clamped'), measured_delta_intr=m.get('delta_intr'), measured_core_HU=m.get('core_HU'),
                    image_delta=o.get('delta'), image_HU_med=o.get('HU_med'), image_ring_HU=o.get('ring_HU'),
                    interior=(rr.get('interior') or {}).get('model'))
    except Exception as e:
        return dict(case=d.name, run=d.parent.parent.name, error=repr(e))


def operators(out, runs, nproc=16):
    from fieldca.calib.attenuation import SIZE_BINS
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    ds = []
    for r in runs:
        for d in sorted((Path(r) / 'cases').iterdir()):
            if (d / 'ct_v2.nii.gz').exists() and (d / 'render_v2.json').exists() and \
                    json.loads((d / 'render_v2.json').read_text()).get('status') == 'RENDERED':
                ds.append(d)
    with Pool(nproc) as p:
        rows = p.map(_op_one, ds, chunksize=1)
    lt = json.loads(_site.inp('lesion_targets').read_text())['lesions']
    sbin = lambda ml: next(b for b, lo, hi in SIZE_BINS if lo <= ml < hi)
    for r in rows:
        if 'error' in r or r['image_delta'] is None or r['cls'] == 'cyst': continue
        ml = r['ml_label'] or 0.0
        T = [l['delta'] for l in lt if l['cls'] == r['cls'] and l['phase'] == r['phase'] and l.get('delta') is not None
             and sbin(l['ml']) == sbin(ml)]
        lvl = 'size_bin'
        if len(T) < 10:
            T = [l['delta'] for l in lt if l['cls'] == r['cls'] and l['phase'] == r['phase'] and l.get('delta') is not None]; lvl = 'phase'
        r['pit'] = float(np.mean(np.asarray(T) <= r['image_delta'])) if T else None
        r['pit_level'] = lvl; r['pit_n_train'] = len(T)
    res = dict(rows=rows, by_cell={})
    for cls in ('hypo', 'iso', 'hyper'):
        for ph in ('Non-contrast', 'Arterial', 'Venous'):
            S = [r for r in rows if 'error' not in r and r['cls'] == cls and r['phase'] == ph]
            Tl = [l for l in lt if l['cls'] == cls and l['phase'] == ph and l.get('delta') is not None]
            Tq = [l for l in Tl if l.get('m') and l['m'].get('delta_intr') is not None]
            if not S and not Tl: continue
            res['by_cell']['%s|%s' % (cls, ph)] = dict(
                n_syn=len(S), n_train=len(Tl),
                train_image_delta=boot_med([l['delta'] for l in Tl]),
                syn_image_delta=boot_med([r['image_delta'] for r in S]),
                train_intrinsic=boot_med([l['m']['delta_intr'] for l in Tq]),
                syn_drawn_intrinsic=boot_med([r['drawn_delta_intr'] for r in S]),
                syn_measured_intrinsic=boot_med([r['measured_delta_intr'] for r in S]),
                train_image_minus_intrinsic=boot_med([l['delta'] - l['m']['delta_intr'] for l in Tq]),
                syn_image_minus_measured_intrinsic=boot_med([r['image_delta'] - r['measured_delta_intr'] for r in S
                                                             if r['measured_delta_intr'] is not None]),
                syn_measured_minus_drawn_intrinsic=boot_med([r['measured_delta_intr'] - r['drawn_delta_intr'] for r in S
                                                             if r['measured_delta_intr'] is not None and r['drawn_delta_intr'] is not None]),
                pit=boot_med([r['pit'] for r in S if r.get('pit') is not None]))
    for cls in ('hypo', 'iso', 'hyper', 'all'):
        S = [r for r in rows if 'error' not in r and r.get('pit') is not None and (cls == 'all' or r['cls'] == cls)]
        res['by_cell']['%s|PIT pooled' % cls] = dict(n_syn=len(S), pit=boot_med([r['pit'] for r in S]),
                                                     share_pit_lt_0_5=float(np.mean([r['pit'] < 0.5 for r in S])) if S else None)
    (out / 'OPERATORS.json').write_text(json.dumps(res, indent=1, default=float))
    f = lambda s: '-' if s['median'] is None else '%.1f [%.1f, %.1f] n%d' % (s['median'], s['ci95'][0], s['ci95'][1], s['n'])
    L = ['OPERATORS: drawing (intrinsic, ring 2-6 mm - core >= D) vs class (image, ring 1-5 mm - label median); HU, > 0 darker']
    for k, v in res['by_cell'].items():
        if 'PIT pooled' in k:
            L.append('%-22s n_syn %3d  PIT median %s  share < 0.5 %s' % (k, v['n_syn'], f(v['pit']) if v['pit']['median'] is not None else '-',
                                                                     None if v['share_pit_lt_0_5'] is None else round(v['share_pit_lt_0_5'], 2)))
            continue
        L.append('%-22s TRAIN image %s | syn image %s | TRAIN intr %s | syn drawn %s | syn re-measured %s' % (
            k, f(v['train_image_delta']), f(v['syn_image_delta']), f(v['train_intrinsic']), f(v['syn_drawn_intrinsic']),
            f(v['syn_measured_intrinsic'])))
        L.append('%-22s   image-intr TRAIN %s | syn %s | syn re-measured - drawn %s | PIT %s' % (
            '', f(v['train_image_minus_intrinsic']), f(v['syn_image_minus_measured_intrinsic']),
            f(v['syn_measured_minus_drawn_intrinsic']), f(v['pit'])))
    L.append('per synthetic lesion (run case class phase ml drawn render_intr re-measured image PIT):')
    for r in rows:
        if 'error' in r: L.append('  ERROR %s %s %s' % (r['run'], r['case'], r['error'])); continue
        g = lambda x: '-' if x is None else '%.1f' % x
        L.append('  %-20s %-26s %-5s %-12s %6s  %6s %6s %6s %6s  %s' % (r['run'][:20], r['case'][:26], r['cls'], r['phase'], g(r['ml_label']),
                 g(r['drawn_delta_intr']), g(r['render_delta_intr']), g(r['measured_delta_intr']), g(r['image_delta']),
                 '-' if r.get('pit') is None else '%.2f' % r['pit']))
    (out / 'OPERATORS.txt').write_text('\n'.join(L) + '\n'); print('\n'.join(L))


if __name__ == '__main__':
    mode, out, dirs = sys.argv[1], sys.argv[2], sys.argv[3:]
    {'probs': probs, 'signs': signs, 'report': report, 'operators': operators}[mode](out, dirs)
