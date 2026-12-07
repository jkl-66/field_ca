"""Fine-tuning of the official full-PanTS model (edomerli/nnUNet-PanTS-regions: Dataset003_PanTS_regions, 28-class regions,
nnUNetResEncUNetMPlansIso1x1x1 / 3d_fullres, trainer nnUNetTrainer_onlyMirror01_PanCrop, fold 'all'). NOT run on the
development cluster; Slurm templates in slurm/ft_official.sh.

Arms
  FT_REAL  real official-TRAIN labelled cases only (tumour + tumour-free; test ids 9001-9901 refused)
  FT_SYN   FT_REAL + the exported synthetic dataset (fieldca.gen.layout MANIFEST.json)
Both arms: identical recipe and seed; only the case list and the sampling weights differ.

Recipe (the official one, except where stated): plans / dataset.json / fingerprint copied from the official model folder
(dataset name renamed), DefaultPreprocessor, the official trainer class (PanCrop pancreas-centred crops, mirroring axes 0/1),
SGD momentum 0.99 nesterov wd 3e-5, poly LR, DC+CE with deep supervision, 250 iterations / epoch.
  init       official checkpoint_final.pth (sha256 checked), strict load
  lr         --lr, default 1e-3 = 1/10 of the official initial LR 1e-2 (fine-tuning from converged weights; a choice, not a
             TRAIN-derived number - flagged in docs/DESIGN.md)
  epochs     --epochs (no default: set per run)
  sampling   per-case probabilities (nnU-Net DataLoader sampling_probabilities): real cases weight 1; synthetic cases the
             MANIFEST sampling_weight (p_TRAIN(cell) / p_SYN(cell), tiny x3) rescaled so that synthetic cases receive
             --syn_share of all draws (default 0.25; a choice, flagged)
  monitor    --n_monitor real TRAIN tumour cases held out as nnU-Net validation (monitoring only; never test cases)
usage:
  python -m fieldca.train.ft_official prepare --arm FT_SYN --dataset_id 911 --raw RAW --syn DATASET_DIR [--n_monitor 30]
  python -m fieldca.train.ft_official preprocess --dataset_id 911 --raw RAW --pre PRE [--np 8]
  python -m fieldca.train.ft_official train --dataset_id 911 --raw RAW --pre PRE --results RES --epochs E [--lr 1e-3]
                                         [--syn_share 0.25] [--seed 0] [--save_every 10]"""
import argparse, hashlib, json, os, shutil, sys, time, types
from pathlib import Path

from fieldca import site as _site

PLANS_ID, CONFIG, TRAINER = 'nnUNetResEncUNetMPlansIso1x1x1', '3d_fullres', 'nnUNetTrainer_onlyMirror01_PanCrop'
CK_SHA = 'ab7df5e58dd5225575769baa752b826b7d2ddeceec1c7e50b2b216e6976c199c'   # official checkpoint_final.pth (DOWNLOAD_RECEIPT)


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 23), b''): h.update(b)
    return h.hexdigest()


def dname(i, arm=None):
    return 'Dataset%03d_PanTSFT%s' % (i, ('_' + arm) if arm else '')


def find_dataset(root, i):
    c = sorted(Path(root).glob('Dataset%03d_*' % i))
    assert len(c) == 1, ('dataset id ambiguous / missing', i, c)
    return c[0]


def prepare(a):
    from fieldca.io import pants_metadata as M
    rows = M.load(_site.inp('pants_metadata'))
    img, lab = _site.inp('pants_images'), _site.inp('pants_labels')
    staged_mark = img / '.fieldca_staged.npz' if img.suffix != '.nii.gz' else None
    if staged_mark is None and list(img.glob('*_gt.npz')):
        staged_mark = img / '.fieldca_staged.npz'
    if staged_mark is not None and img.exists():
        npz_files = list(img.glob('*_gt.npz'))
        if npz_files:
            from fieldca.io.pants_npz import stage
            staged = Path(a.raw).parent / 'fieldca_pants_stage'
            n, img, lab = stage(img, _site.inp('pants_metadata'), staged)
            print('NPZ_STAGED', n, 'images', img, 'labels', lab)
    real = [r['case_id'] for r in rows if not M.is_test(r['case_id'])
            and (lab / r['case_id'] / 'combined_labels.nii.gz').exists() and (img / r['case_id'] / 'ct.nii.gz').exists()]
    tum = {r['case_id']: r['tumor'] for r in rows}
    if a.limit_real:      # smoke only: a deterministic handful of real cases (tumour first, so the monitor split is non-empty)
        real = sorted(real, key=lambda c: (not tum.get(c), hashlib.sha256(c.encode()).hexdigest()))[:a.limit_real]
    d = Path(a.raw) / dname(a.dataset_id, a.arm)
    assert not d.exists(), 'refuse reuse: %s' % d
    (d / 'imagesTr').mkdir(parents=True); (d / 'labelsTr').mkdir()
    ids, src = [], {}
    for c in real:
        os.symlink(img / c / 'ct.nii.gz', d / 'imagesTr' / (c + '_0000.nii.gz'))
        os.symlink(lab / c / 'combined_labels.nii.gz', d / 'labelsTr' / (c + '.nii.gz'))
        ids.append(c); src[c] = 'real'
    syn_w = {}
    if a.arm == 'FT_SYN':
        man = json.loads((Path(a.syn) / 'MANIFEST.json').read_text())
        for r in (man['cases'][:a.limit_syn] if a.limit_syn else man['cases']):
            c = r['case_id']
            os.symlink(Path(a.syn) / r['ct'], d / 'imagesTr' / (c + '_0000.nii.gz'))
            os.symlink(Path(a.syn) / r['label'], d / 'labelsTr' / (c + '.nii.gz'))
            ids.append(c); src[c] = 'synthetic'; syn_w[c] = float(r['sampling_weight'])
    dj = json.loads((_site.inp('official_model') / 'dataset.json').read_text())
    dj.update(numTraining=len(ids), name=d.name, fieldca=dict(arm=a.arm, n_real=sum(v == 'real' for v in src.values()),
                                                               n_synthetic=sum(v == 'synthetic' for v in src.values())))
    (d / 'dataset.json').write_text(json.dumps(dj, indent=1))
    # monitor: real TRAIN tumour cases, deterministic pick (sha order), never used for training
    tumour_real = sorted((c for c in real if tum.get(c)), key=lambda c: hashlib.sha256(c.encode()).hexdigest())
    mon = sorted(tumour_real[:a.n_monitor])
    train = [c for c in ids if c not in set(mon)]
    (d / 'splits_final.json').write_text(json.dumps([dict(train=train, val=mon)], indent=1))
    (d / 'SOURCES.json').write_text(json.dumps(dict(source=src, synthetic_weight=syn_w, monitor=mon), indent=1))
    print('PREPARED', d, len(ids), 'monitor', len(mon))


def preprocess(a):
    raw = find_dataset(a.raw, a.dataset_id)
    os.environ.update(nnUNet_raw=str(Path(a.raw)), nnUNet_preprocessed=str(Path(a.pre)), nnUNet_results='/nonexistent')
    pre = Path(a.pre) / raw.name; pre.mkdir(parents=True, exist_ok=False)
    om = _site.inp('official_model')
    plans = json.loads((om / 'plans.json').read_text()); plans['dataset_name'] = raw.name
    (pre / (PLANS_ID + '.json')).write_text(json.dumps(plans, indent=1))
    shutil.copyfile(om / 'dataset_fingerprint.json', pre / 'dataset_fingerprint.json')
    shutil.copyfile(raw / 'dataset.json', pre / 'dataset.json')
    shutil.copyfile(raw / 'splits_final.json', pre / 'splits_final.json')
    from nnunetv2.experiment_planning.plan_and_preprocess_api import preprocess as nn_pre
    nn_pre([a.dataset_id], plans_identifier=PLANS_ID, configurations=[CONFIG], num_processes=[a.np], verbose=False)
    print('PREPROCESSED', pre)


def load_official_trainer():
    """The official trainer class from the PanTS fork source (inputs.official_code/nnunetv2/custom_code), registered as
    nnunetv2.custom_code on top of the installed nnunetv2 (same version family as the fork; checked by the import)."""
    import importlib, nnunetv2
    cc = _site.inp('official_code') / 'nnunetv2' / 'custom_code'
    if 'nnunetv2.custom_code' not in sys.modules:
        pkg = types.ModuleType('nnunetv2.custom_code'); pkg.__path__ = [str(cc)]
        sys.modules['nnunetv2.custom_code'] = pkg; nnunetv2.custom_code = pkg
    return importlib.import_module('nnunetv2.custom_code.nnUNetTrainerPanCrop').nnUNetTrainer_onlyMirror01_PanCrop


def sampling_weights(raw, train_ids, syn_share):
    import numpy as np
    s = json.loads((raw / 'SOURCES.json').read_text())
    real = [c for c in train_ids if s['source'][c] == 'real']; syn = [c for c in train_ids if s['source'][c] == 'synthetic']
    w = {c: 1.0 for c in real}
    if syn:
        sw = np.array([s['synthetic_weight'][c] for c in syn], float)
        sw = sw / sw.sum() * len(real) * syn_share / (1 - syn_share)          # synthetic total = syn_share of all draws
        w.update(dict(zip(syn, sw.tolist())))
    return w


def train(a):
    import random
    import numpy as np
    import torch
    raw = find_dataset(a.raw, a.dataset_id)
    os.environ.update(nnUNet_raw=str(Path(a.raw)), nnUNet_preprocessed=str(Path(a.pre)), nnUNet_results=str(Path(a.results)),
                      nnUNet_compile='false')
    ck = _site.inp('official_model') / 'fold_all' / 'checkpoint_final.pth'
    assert sha(ck) == CK_SHA, 'official checkpoint sha256'
    Base = load_official_trainer()
    pre = Path(a.pre) / raw.name
    plans = json.loads((pre / (PLANS_ID + '.json')).read_text()); dj = json.loads((pre / 'dataset.json').read_text())
    split = json.loads((pre / 'splits_final.json').read_text())[0]
    w = sampling_weights(raw, split['train'], a.syn_share)
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)
    report = dict(arm=raw.name, init=str(ck), init_sha256=CK_SHA, lr=a.lr, epochs=a.epochs, seed=a.seed, syn_share=a.syn_share,
                  n_train=len(split['train']), n_monitor=len(split['val']), started=time.time(), job=os.environ.get('SLURM_JOB_ID'))

    # weighted sampling: the official trainer builds nnUNetDataLoaderPanCrop from its module namespace; replace that name by a
    # subclass that sets sampling_probabilities for the training identifiers (same mechanism as the legacy train_ft.py)
    import importlib
    mod = importlib.import_module('nnunetv2.custom_code.nnUNetTrainerPanCrop')
    DL = mod.nnUNetDataLoaderPanCrop
    train_set = set(split['train'])

    class WeightedPanCrop(DL):
        def __init__(self, data, *args, **kw):
            super().__init__(data, *args, **kw)
            ids = list(data.identifiers)
            if set(ids) == train_set:
                p = np.array([w.get(i, 1.0) for i in ids], float)
                self.sampling_probabilities = p / p.sum()
                report['sampling'] = dict(n=len(ids), n_weighted=int((p != 1).sum()), share_nonunit=float(p[p != 1].sum() / p.sum()))
    mod.nnUNetDataLoaderPanCrop = WeightedPanCrop
    FT = Base

    trainer = FT(plans, CONFIG, 0, dj, device=torch.device('cuda', 0))
    trainer.num_epochs = a.epochs
    trainer.initial_lr = a.lr
    if a.iters_per_epoch: trainer.num_iterations_per_epoch = a.iters_per_epoch      # smoke only (official: 250)
    if a.val_iters is not None: trainer.num_val_iterations_per_epoch = a.val_iters  # smoke only (official: 50)
    report.update(iters_per_epoch=trainer.num_iterations_per_epoch, val_iters=trainer.num_val_iterations_per_epoch,
                  total_train_iterations=a.epochs * trainer.num_iterations_per_epoch)
    _ts = trainer.train_step; times = []

    def _timed(batch):
        t0 = time.time(); r = _ts(batch)
        if torch.cuda.is_available(): torch.cuda.synchronize()
        times.append(time.time() - t0); return r
    trainer.train_step = _timed
    trainer.save_every = a.save_every            # checkpoint_latest.pth every N epochs (default 10; official: 50), for resume
    trainer.initialize()
    out = Path(trainer.output_folder); out.mkdir(parents=True, exist_ok=True)
    latest = out / 'checkpoint_latest.pth'
    if latest.exists() and not (out / 'checkpoint_final.pth').exists():
        # resume after a time limit or a crash: weights, optimizer state, epoch counter and log come from the checkpoint
        trainer.load_checkpoint(str(latest))
        report['resumed_from_epoch'] = int(trainer.current_epoch)
        print('RESUME from %s at epoch %d of %d' % (latest, trainer.current_epoch, a.epochs), flush=True)
    else:
        sd = torch.load(str(ck), map_location='cpu', weights_only=False)['network_weights']
        trainer.network.load_state_dict(sd)
    (out / 'FT_RECEIPT.json').write_text(json.dumps(report, indent=1))
    trainer.run_training()
    import statistics
    report.update(sec_per_iteration_median=statistics.median(times[2:] or times) if times else None, n_timed=len(times),
                  sec_per_iteration_first=times[0] if times else None)
    report.update(finished=time.time(), epochs_completed=trainer.current_epoch,
                  checkpoint_final_sha256=sha(out / 'checkpoint_final.pth') if (out / 'checkpoint_final.pth').exists() else None)
    (out / 'FT_RECEIPT.json').write_text(json.dumps(report, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['prepare', 'preprocess', 'train'])
    ap.add_argument('--arm', choices=['FT_REAL', 'FT_SYN'])
    ap.add_argument('--dataset_id', type=int, required=True)
    ap.add_argument('--raw', required=True); ap.add_argument('--pre'); ap.add_argument('--results'); ap.add_argument('--syn')
    ap.add_argument('--n_monitor', type=int, default=30); ap.add_argument('--np', type=int, default=8)
    ap.add_argument('--epochs', type=int); ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--syn_share', type=float, default=0.25); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--limit_real', type=int, default=0); ap.add_argument('--limit_syn', type=int, default=0)
    ap.add_argument('--save_every', type=int, default=10); ap.add_argument('--iters_per_epoch', type=int, default=0); ap.add_argument('--val_iters', type=int, default=None)
    a = ap.parse_args()
    {'prepare': prepare, 'preprocess': preprocess, 'train': train}[a.cmd](a)


if __name__ == '__main__':
    main()
