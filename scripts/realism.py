"""Model-response realism test (smoke / pilot size; inference only, never used to tune the generator).

The official PanTS model (inputs.official_model: edomerli/nnUNet-PanTS-regions, fold 'all', checkpoint_final.pth; same predictor
settings as the official evaluation: tile step 0.5, Gaussian, mirroring TTA as stored in the checkpoint) is run on
  synthetic   every rendered case of the given staging run(s) (cases/*/ct_v2.nii.gz; lesion = largest 26-connected component of 28)
  real        K REAL TRAIN lesions per synthetic case of the FIRST run (LESION_TARGETS.json 'lesions'): same class x phase,
              nearest volume (|log ml|), one lesion per real case, each real case used once (greedy in synthetic case order).
              Further runs (e.g. the field arm rendered on the same masks) are compared with the same real set.
Per lesion: detected = any predicted 28 voxel inside the lesion component; lesion Dice = Dice(lesion component, predicted 28
voxels in the components of the prediction that overlap it) (0 when not detected). Per class and overall: detection rate
and median Dice, bootstrap 95 % CI (2000 resamples of lesions); synthetic 'inside the real range' = synthetic estimate inside
the real 95 % CI (reported, not gated).
Caveat: the official model was trained on PanTS training cases; the REAL TRAIN lesions (and the tumour-free hosts) may be in its
training set, which biases the real arm upward.
usage: python scripts/realism.py OUT_DIR RUN_DIR [RUN_DIR ...] [--k 3] [--notta] [--name TAG]"""
import json, os, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fieldca import site as _site            # noqa: E402

TUM = 28


def plan(runs, k):
    LT = json.loads(_site.inp('lesion_targets').read_text())['lesions']
    MAN = {r['case_id']: r for r in json.loads(_site.inp('panvasc_manifest').read_text())['real_train']}
    syn, used_case = [], set()
    for run in runs:
        for d in sorted((Path(run) / 'cases').iterdir()):
            if not (d / 'ct_v2.nii.gz').exists() or not (d / 'render_v2.json').exists(): continue
            if json.loads((d / 'render_v2.json').read_text()).get('status') != 'RENDERED': continue
            meta = json.loads((d / 'meta_v2.json').read_text()); s = meta['slot']
            syn.append(dict(id='SYN_%s_%s' % (Path(run).name, d.name), arm='synthetic', run=Path(run).name, case=d.name,
                            ct=str(d / 'ct_v2.nii.gz'), label=str(d / 'label_v2.nii.gz'), comp=None, cls=s['att_class'],
                            phase=s['phase'], cat=s['cat'], ml=float((meta.get('shape') or {}).get('volume_ml') or 0)))
    real = []
    first = Path(runs[0]).name
    for s in [x for x in syn if x['run'] == first]:
        cand = [l for l in LT if l['cls'] == s['cls'] and l['phase'] == s['phase'] and l['case'] in MAN and l['case'] not in used_case]
        cand.sort(key=lambda l: abs(np.log(max(l['ml'], 1e-3) / max(s['ml'], 1e-3))))
        for l in cand[:k]:
            used_case.add(l['case'])
            real.append(dict(id='REAL_%s_c%d' % (l['case'], l['comp']), arm='real', case=l['case'], ct=MAN[l['case']]['ct'],
                             label=MAN[l['case']]['label'], comp=l['comp'], cls=l['cls'], phase=l['phase'], ml=l['ml'],
                             grade=l.get('grade'), matched_to=s['id']))
        s['n_real_matched'] = len(cand[:k])
    return syn + real


def infer(items, out, notta=False):
    os.environ.setdefault('nnUNet_compile', 'false')
    for k in ('nnUNet_raw', 'nnUNet_preprocessed', 'nnUNet_results'):
        os.environ.setdefault(k, str(_site.root('scratch')))
    import torch
    import nnunetv2.inference.predict_from_raw_data as PR
    from nnunetv2.training.nnUNetTrainer.variants.data_augmentation.nnUNetTrainerNoMirroring import nnUNetTrainer_onlyMirror01
    _orig = PR.recursive_find_trainer_class_by_name     # official trainer stub only overrides the dataloaders (official_infer)
    PR.recursive_find_trainer_class_by_name = lambda n, *a, **kw: (nnUNetTrainer_onlyMirror01 if n == 'nnUNetTrainer_onlyMirror01_PanCrop'
                                                                   else _orig(n, *a, **kw))
    pd, ind = out / 'pred', out / 'in'
    pd.mkdir(parents=True, exist_ok=True); ind.mkdir(parents=True, exist_ok=True)
    todo = {}
    for it in items:
        key = it['ct']
        pid = it['id'] if it['arm'] == 'synthetic' else 'REAL_%s' % it['case']
        it['pred'] = str(pd / (pid + '.nii.gz'))
        if not Path(it['pred']).exists(): todo[pid] = key
    pred = PR.nnUNetPredictor(tile_step_size=0.5, use_gaussian=True, use_mirroring=not notta, perform_everything_on_device=True,
                              device=torch.device('cuda', 0), verbose=False, verbose_preprocessing=False, allow_tqdm=False)
    pred.initialize_from_trained_model_folder(str(_site.inp('official_model')), use_folds=('all',), checkpoint_name='checkpoint_final.pth')
    print('MIRROR_AXES', pred.allowed_mirroring_axes, 'use_mirroring', not notta, 'todo', len(todo), flush=True)
    for pid, ct in sorted(todo.items()):
        t0 = time.time()
        src = ind / (pid + '_0000.nii.gz')
        if not src.exists(): os.symlink(ct, src)
        pred.predict_from_files([[str(src)]], [str(pd / pid)], save_probabilities=False, overwrite=False,
                                num_processes_preprocessing=2, num_processes_segmentation_export=2)
        print('PRED', pid, round(time.time() - t0, 1), flush=True)


def score_one(it):
    import nibabel as nib
    from scipy import ndimage as ndi
    from fieldca.io.grid import on_ct_grid
    ct = nib.load(it['ct'])
    p, l, rec = on_ct_grid(nib.load(it['pred']), nib.load(it['label']), ct)
    cc, n = ndi.label(l == TUM, np.ones((3, 3, 3)))
    if it['comp'] is None:
        comp = int(np.argmax(np.bincount(cc.ravel())[1:]) + 1)
    else:
        comp = it['comp']
    t = cc == comp
    pm = p == TUM
    pc, _ = ndi.label(pm, np.ones((3, 3, 3)))
    hit = np.unique(pc[t & pm]); hit = hit[hit > 0]
    sel = np.isin(pc, hit) if len(hit) else np.zeros(t.shape, bool)
    dice = float(2 * (sel & t).sum() / (sel.sum() + t.sum())) if len(hit) else 0.0
    return dict(it, detected=bool(len(hit)), dice=dice, pred_lesion_vox_total=int(pm.sum()), grid=rec,
                lesion_vox=int(t.sum()))


def boot(x, f, n=2000, seed=0):
    x = np.asarray(x, float)
    if not len(x): return dict(n=0, est=None, ci95=None)
    b = [f(x[i]) for i in np.random.default_rng(seed).integers(0, len(x), (n, len(x)))]
    return dict(n=int(len(x)), est=float(f(x)), ci95=[float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))])


def _arm(A):
    return dict(detection=boot([r['detected'] for r in A], np.mean), dice=boot([r['dice'] for r in A], np.median),
                dice_detected=boot([r['dice'] for r in A if r['detected']], np.median))


def summarise(rows):
    """{run: {class | 'all': {synthetic, real, inside flags}}}; the real set is shared by every run."""
    res = {}
    for run in sorted({r['run'] for r in rows if r['arm'] == 'synthetic'}):
        res[run] = {}
        S = [r for r in rows if r['arm'] == 'synthetic' and r['run'] == run]
        for grp in sorted({r['cls'] for r in S}) + ['all']:
            d = dict(synthetic=_arm([r for r in S if grp == 'all' or r['cls'] == grp]),
                     real=_arm([r for r in rows if r['arm'] == 'real' and (grp == 'all' or r['cls'] == grp)]))
            for m in ('detection', 'dice'):
                s_, r_ = d['synthetic'][m], d['real'][m]
                d['synthetic_inside_real_ci_' + m] = None if (s_['est'] is None or r_['ci95'] is None) else \
                    bool(r_['ci95'][0] <= s_['est'] <= r_['ci95'][1])
            res[run][grp] = d
    return res


def table(res):
    L = ['%-22s %-6s | %-26s | %-26s | %-24s | %-24s | inside' % ('run', 'class', 'detection syn', 'detection real', 'Dice syn', 'Dice real')]
    f = lambda s: '-' if s['est'] is None else '%.2f [%.2f, %.2f] n%d' % (s['est'], s['ci95'][0], s['ci95'][1], s['n'])
    for run, rr in res.items():
        for g, d in rr.items():
            L.append('%-22s %-6s | %-26s | %-26s | %-24s | %-24s | det %s dice %s' % (
                run[:22], g, f(d['synthetic']['detection']), f(d['real']['detection']), f(d['synthetic']['dice']),
                f(d['real']['dice']), d['synthetic_inside_real_ci_detection'], d['synthetic_inside_real_ci_dice']))
    return '\n'.join(L)


def main(argv):
    k = int(argv[argv.index('--k') + 1]) if '--k' in argv else 3
    skip = {argv.index('--k') + 1} if '--k' in argv else set()
    out = Path(argv[0]); runs = [a for i, a in enumerate(argv) if i > 0 and i not in skip and not a.startswith('--')]
    out.mkdir(parents=True, exist_ok=True)
    items = plan(runs, k)
    (out / 'REALISM_PLAN.json').write_text(json.dumps(items, indent=1))
    infer(items, out, notta='--notta' in argv)
    rows = [score_one(it) for it in items]
    res = summarise(rows)
    (out / 'REALISM.json').write_text(json.dumps(dict(runs=[Path(r).name for r in runs], k=k, rows=rows, summary=res,
                                                      caveat='official model trained on PanTS training cases: real TRAIN lesions '
                                                             'and hosts may be in its training set (real arm biased upward)'),
                                                 indent=1, default=float))
    t = table(res); (out / 'REALISM.txt').write_text(t + '\n'); print(t)
    for r in rows:
        print('  %-5s %-45s %-5s %-12s ml %6.2f det %d dice %.2f' % (r['arm'][:5], r['id'][:45], r['cls'], r['phase'], r['ml'], r['detected'], r['dice']))


if __name__ == '__main__':
    main(sys.argv[1:])
