#!/usr/bin/env python3
"""Fine-tune the standard baseline (arm A, checkpoint_final) on an experiment root, everything else as the frozen
PanVasc recipe: same nnU-Net source pin, plans, dataset, label map, PlainConvUNet, SGD (momentum 0.99, nesterov,
wd 3e-5), poly LR, DC+CE with deep supervision, 250 iterations/epoch, batch 2, final checkpoint.
Changes (and only these): network initialised from --init; --epochs and --lr; --seed; optional per-case sampling
weights (--weights JSON {case_id: weight}, used for the real-only hard-case oversampling control);
optional --tumour_focus (forced-foreground patches centred on the tumour class instead of a uniformly random
foreground class: tumour-centred patches ~7% -> ~50%); optional --tumour_ce_weight w (CE weight of the tumour class).
Input validation (manifest/splits/cache/plans/labels) is the original train_panvasc.validate_inputs.
usage: train_ft.py --root R --cache C --results OUT --arm A|B --init CK --epochs N --lr X --seed S --tag T [--weights W]"""
import argparse
import copy
import importlib.util
import json
import os
import random
import sys
import time
import traceback
import zipfile
from pathlib import Path

from fieldca.train.legacy import train_panvasc as tp
require = tp.require


def run(a, report):
    require(os.environ.get('SLURM_JOB_ID'), 'needs a Slurm allocation')
    root, cache, results = (Path(x).resolve() for x in (a.root, a.cache, a.results))
    plans, dataset, splits, pools, binding = tp.validate_inputs(root, cache)
    real, synthetic, monitor, test = pools
    report.update(binding=binding, counts=dict(real=len(real), synthetic=len(synthetic), monitor=len(monitor), test=len(test)))
    fold = {'A': 0, 'B': 1}[a.arm]
    output = results / tp.DATASET / ('nnUNetTrainer__' + tp.PLANS + '__' + tp.CONFIG) / ('fold_' + str(fold))
    require(not output.exists(), 'refuse reuse: ' + str(output))
    os.environ.update(nnUNet_raw=str(root / 'nnUNet_raw'), nnUNet_preprocessed=str(cache),
                      nnUNet_results=str(results), nnUNet_compile='false')
    os.environ.pop('nnUNet_extTrainer', None)
    sys.path.insert(0, str(tp.REPO))
    import numpy as np
    import torch
    import nnunetv2.training.nnUNetTrainer.nnUNetTrainer as T
    from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    torch.cuda.manual_seed_all(a.seed)
    torch.set_num_threads(4)
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1, 'exactly one visible GPU')
    weights = json.loads(Path(a.weights).read_text()) if a.weights else None
    if weights or a.tumour_focus:
        train_ids = set(splits[fold]['train'])
        require(not weights or set(weights) <= train_ids, 'weights for non-training IDs')
        Base = T.nnUNetDataLoader

        class WeightedDL(Base):
            def __init__(self, data, *args, **kw):
                super().__init__(data, *args, **kw)
                ids = list(data.identifiers)
                self._focus = bool(a.tumour_focus) and set(ids) == train_ids
                if weights and set(ids) == train_ids:
                    w = np.array([float(weights.get(i, 1.0)) for i in ids])
                    self.sampling_probabilities = w / w.sum()
                    report['weighted_sampling'] = dict(n_up=int((w != 1).sum()), share_up=float(w[w != 1].sum() / w.sum()))
                if self._focus:
                    report['tumour_focus'] = True

            def get_bbox(self, data_shape, force_fg, class_locations, overwrite_class=None, verbose=False):
                if self._focus and force_fg and overwrite_class is None:
                    overwrite_class = 7   # used only if the case has tumour voxels (nnU-Net falls back otherwise)
                return super().get_bbox(data_shape, force_fg, class_locations, overwrite_class, verbose)
        T.nnUNetDataLoader = WeightedDL
    trainer = nnUNetTrainer(copy.deepcopy(dict(plans, continue_training=False)), tp.CONFIG, fold, dataset,
                            device=torch.device('cuda', 0))
    require(Path(trainer.output_folder).resolve() == output, 'unexpected output path')
    trainer.num_epochs = a.epochs
    trainer.initial_lr = a.lr
    trainer.save_every = 25
    tp.install_atomic_checkpoints(trainer)
    if a.final_only:   # shared-filesystem quota: keep only checkpoint_final (best/latest are never used by the evaluation)
        _atomic_save = trainer.save_checkpoint

        def _final_only(filename, _save=_atomic_save):
            if Path(filename).name == 'checkpoint_final.pth':
                return _save(filename)
        trainer.save_checkpoint = _final_only
        report['final_only'] = True
    trainer.initialize()
    require(trainer.label_manager.num_segmentation_heads == 8, '8 heads')
    ck = torch.load(a.init, map_location='cpu', weights_only=False)
    sd = ck['network_weights']
    trainer.network.load_state_dict(sd)          # strict: identical architecture
    report['init'] = dict(path=a.init, sha256=tp.sha_file(a.init), loaded_weights_sha256=tp.weights_sha(trainer.network))
    if a.tumour_ce_weight != 1.0:
        ce = trainer.loss.loss.ce
        w = torch.ones(8, dtype=torch.float32, device=torch.device('cuda', 0)); w[7] = a.tumour_ce_weight
        ce.weight = w
        report['tumour_ce_weight'] = a.tumour_ce_weight
    for g in trainer.optimizer.param_groups:
        require(abs(g['lr'] - a.lr) < 1e-12 and g['momentum'] == .99 and g['nesterov'] and g['weight_decay'] == 3e-5,
                'optimizer differs from recipe')
    train_keys, val_keys = trainer.do_split()
    require(list(train_keys) == splits[fold]['train'], 'split not consumed')
    report.update(output_folder=str(output), epochs=a.epochs, lr=a.lr, seed=a.seed, fold=fold, n_train=len(train_keys))
    tp.atomic_json(results / ('FT_RECEIPT_' + a.tag + '.json'), report)
    trainer.run_training()
    require(trainer.current_epoch == a.epochs, 'ended early')
    final = output / 'checkpoint_final.pth'
    require(final.is_file() and zipfile.is_zipfile(final), 'final checkpoint missing')
    report['checkpoint_final'] = dict(path=str(final), sha256=tp.sha_file(final))
    report['epochs_completed'] = trainer.current_epoch
    for name in ('dataloader_train', 'dataloader_val'):
        loader = getattr(trainer, name, None)
        if hasattr(loader, '_finish'):
            loader._finish()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ('root', 'cache', 'results', 'init', 'tag'):
        ap.add_argument('--' + k, required=True)
    ap.add_argument('--arm', required=True, choices=('A', 'B'))
    ap.add_argument('--epochs', type=int, required=True)
    ap.add_argument('--lr', type=float, required=True)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--weights', default=None)
    ap.add_argument('--tumour_focus', action='store_true')
    ap.add_argument('--tumour_ce_weight', type=float, default=1.0)
    ap.add_argument('--final_only', action='store_true')
    a = ap.parse_args()
    Path(a.results).mkdir(parents=True, exist_ok=True)
    rp = Path(a.results) / ('FT_RECEIPT_' + a.tag + '.json')
    require(not rp.exists(), 'receipt exists: ' + str(rp))
    report = dict(status='RUNNING', tag=a.tag, arm=a.arm, job=os.environ.get('SLURM_JOB_ID'),
                  node=os.environ.get('SLURMD_NODENAME'), started=time.time(), weights=a.weights)
    try:
        run(a, report)
        report['status'] = 'PASS'
    except BaseException as e:
        report.update(status='FAIL', error=repr(e), traceback=traceback.format_exc())
        raise
    finally:
        report['finished'] = time.time()
        tp.atomic_json(rp, report)
        print(json.dumps({k: report.get(k) for k in ('status', 'tag', 'epochs_completed', 'checkpoint_final')}), flush=True)


if __name__ == '__main__':
    main()
