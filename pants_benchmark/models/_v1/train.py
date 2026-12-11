#!/usr/bin/env python3
"""nnU-Net v1 training on fold `all`: the same calls as the package's own `nnUNet_train 3d_fullres TRAINER TASK all -p PLANS
--use_compressed_data` (mixed precision on, not deterministic), except that the final prediction of all training cases is
skipped (for fold `all` the validation set is the training set). Continues from model_latest; a finished training returns at
once. Checkpoints are written every 10 epochs (stock: 50).
usage: train.py --pkg nnunet|nnunet_mednext --trainer CLASS --task TaskXXX_NAME --plans PLANS"""
import argparse, importlib, os

import torch


def main():
    ap = argparse.ArgumentParser()
    for x in ('pkg', 'trainer', 'task', 'plans'): ap.add_argument('--' + x, required=True)
    a = ap.parse_args()
    cfg = importlib.import_module(a.pkg + '.run.default_configuration')
    # the UNet++ fork returns a 7th value that the trainer does not use
    plans_file, out, data, batch_dice, stage, cls = cfg.get_default_configuration('3d_fullres', a.task, a.trainer, a.plans)[:6]
    assert cls is not None, 'trainer %s not found' % a.trainer
    final = os.path.join(out, 'all', 'model_final_checkpoint.model')
    if os.path.isfile(final): print('TRAINING ALREADY FINISHED:', final); return
    tr = cls(plans_file, 'all', output_folder=out, dataset_directory=data, batch_dice=batch_dice, stage=stage, unpack_data=False,
             deterministic=False, fp16=True)
    tr.save_every = 10
    tr.initialize(True)
    if os.path.isfile(os.path.join(tr.output_folder, 'model_latest.model')):
        tr.load_latest_checkpoint(); print('CONTINUED at epoch', tr.epoch)
    print('%s: epochs %d, iterations per epoch %d, lr %s, patch %s, batch %d' % (a.trainer, tr.max_num_epochs, tr.num_batches_per_epoch,
          tr.initial_lr, list(tr.patch_size), tr.batch_size), flush=True)
    tr.run_training()
    assert os.path.isfile(final), 'training returned without ' + final
    print('TRAINING FINISHED: %s (peak GPU memory %.1f GB)' % (final, torch.cuda.max_memory_reserved() / 2 ** 30))


if __name__ == '__main__':
    main()
