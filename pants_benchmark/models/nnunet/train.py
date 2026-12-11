#!/usr/bin/env python3
"""nnU-Net v2 training on fold `all`: the same calls as `nnUNetv2_train DATASET 3d_fullres all -tr TRAINER -p PLANS --c`, except
that the stock command finally predicts all training cases (validation = training set for fold `all`); that pass is skipped.
Continues from checkpoint_latest; a finished training returns at once. Checkpoints are written every 10 epochs (stock: 50)."""
import argparse, multiprocessing, os, sys

import torch
from torch.backends import cudnn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True); ap.add_argument('--trainer', required=True); ap.add_argument('--plans', required=True)
    a = ap.parse_args()
    from nnunetv2.run.run_training import get_trainer_from_args, maybe_load_checkpoint
    tr = get_trainer_from_args(a.dataset, '3d_fullres', 'all', a.trainer, a.plans, continue_training=True, device=torch.device('cuda'))
    final = os.path.join(tr.output_folder, 'checkpoint_final.pth')
    if os.path.isfile(final): print('TRAINING ALREADY FINISHED:', final); return
    tr.save_every = 10
    maybe_load_checkpoint(tr, True, False, None)
    cudnn.deterministic = False; cudnn.benchmark = True
    print('%s: epochs %d, iterations per epoch %d, lr %s' % (a.trainer, tr.num_epochs, tr.num_iterations_per_epoch, tr.initial_lr), flush=True)
    tr.run_training()
    assert os.path.isfile(final), 'training returned without ' + final
    print('TRAINING FINISHED: %s (peak GPU memory %.1f GB)' % (final, torch.cuda.max_memory_reserved() / 2 ** 30), flush=True)
    for p in multiprocessing.active_children(): p.terminate()
    sys.stdout.flush(); os._exit(0)          # with torch.compile the normal interpreter exit aborts with code 134 although all is saved


if __name__ == '__main__':
    main()
