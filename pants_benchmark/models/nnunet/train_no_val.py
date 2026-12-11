#!/usr/bin/env python3
"""nnU-Net v2 training on fold `all` without the final validation pass.

Identical to `nnUNetv2_train DATASET 3d_fullres all -tr TRAINER -p PLANS --c` (the official PanTS command) up to and
including `run_training()`. The stock entry point then calls `perform_actual_validation()`, which for fold `all` predicts
every training case; that step is skipped here (test-set inference is `stage.sh predict`).
Resume is automatic (checkpoint_final -> nothing to do; checkpoint_latest/best -> continue), as with `--c`.
Smoke-test switches (never for benchmark numbers): --smoke_epochs N --smoke_iters M --smoke_batch B (small GPUs).
"""
import argparse, os, sys

import torch
from torch.backends import cudnn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True); ap.add_argument('--trainer', required=True); ap.add_argument('--plans', required=True)
    ap.add_argument('--configuration', default='3d_fullres'); ap.add_argument('--smoke_epochs', type=int, default=0)
    ap.add_argument('--smoke_iters', type=int, default=0); ap.add_argument('--smoke_batch', type=int, default=0)
    a = ap.parse_args()
    from nnunetv2.run.run_training import get_trainer_from_args, maybe_load_checkpoint
    tr = get_trainer_from_args(a.dataset, a.configuration, 'all', a.trainer, a.plans, continue_training=True, device=torch.device('cuda'))
    if os.path.isfile(os.path.join(tr.output_folder, 'checkpoint_final.pth')):
        print('TRAINING ALREADY FINISHED:', tr.output_folder); return
    if a.smoke_epochs: tr.num_epochs = a.smoke_epochs
    if a.smoke_iters: tr.num_iterations_per_epoch = a.smoke_iters; tr.num_val_iterations_per_epoch = max(1, a.smoke_iters // 5)
    if a.smoke_batch: tr.configuration_manager.configuration['batch_size'] = a.smoke_batch   # read by initialize()
    maybe_load_checkpoint(tr, True, False, None)
    if torch.cuda.is_available():
        cudnn.deterministic = False; cudnn.benchmark = True
    print('TRAINER %s epochs %d iters/epoch %d lr %s' % (a.trainer, tr.num_epochs, tr.num_iterations_per_epoch, tr.initial_lr), flush=True)
    tr.run_training()
    final = os.path.join(tr.output_folder, 'checkpoint_final.pth')
    assert os.path.isfile(final), 'run_training returned without %s' % final
    print('TRAINING FINISHED:', tr.output_folder, flush=True)
    # Leave without interpreter teardown. With torch.compile enabled (the nnU-Net default, as in the official run) the
    # process otherwise aborts at exit ("terminate called without an active exception", exit code 134) although training
    # is complete and every file is written; Slurm would then mark the job FAILED and cancel prediction and evaluation.
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(0)


if __name__ == '__main__':
    main()
