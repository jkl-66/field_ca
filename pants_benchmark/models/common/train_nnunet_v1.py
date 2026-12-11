#!/usr/bin/env python3
"""Train an nnU-Net v1-family trainer (UNet++ fork: package `nnunet`; MedNeXt: package `nnunet_mednext`) on fold `all`.

Same calls as the package's own run_training.main() with its default flags (mixed precision on, not deterministic), except:
  * the final `trainer.validate()` is NOT run. With fold `all` the validation set equals the training set, so the stock
    entry point would run sliding-window inference on every training case after the last epoch. Test-set inference is a
    separate stage (stage.sh predict).
  * resume is automatic: model_final_checkpoint.model present -> nothing to do; model_latest.model present -> continue.
  * --pretrained_weights/--resample_weights (MedNeXt UpKern) are honoured only when a training starts from scratch.
Smoke-test switches (never for benchmark numbers): --smoke_epochs N --smoke_iters M --smoke_batch B (small GPUs).

usage: python train_nnunet_v1.py --pkg nnunet|nnunet_mednext --trainer CLASS --task TaskXXX_NAME --plans PLANS_ID
                                 [--network 3d_fullres] [--use_compressed_data] [--pretrained_weights F [--resample_weights]]
"""
import argparse, importlib, os, sys


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--pkg', required=True, choices=['nnunet', 'nnunet_mednext']); ap.add_argument('--trainer', required=True)
    ap.add_argument('--task', required=True); ap.add_argument('--plans', required=True); ap.add_argument('--network', default='3d_fullres')
    ap.add_argument('--use_compressed_data', action='store_true'); ap.add_argument('--pretrained_weights', default=None)
    ap.add_argument('--resample_weights', action='store_true')
    ap.add_argument('--smoke_epochs', type=int, default=0); ap.add_argument('--smoke_iters', type=int, default=0)
    ap.add_argument('--smoke_batch', type=int, default=0)
    a = ap.parse_args()
    cfg = importlib.import_module(a.pkg + '.run.default_configuration')
    # the UNet++ fork appends a 7th value (`domain`, unused by the trainer constructor); MedNeXt returns 6
    plans_file, out, dataset_directory, batch_dice, stage, cls = cfg.get_default_configuration(a.network, a.task, a.trainer, a.plans)[:6]
    if cls is None: sys.exit('trainer class %s not found in %s.training.network_training' % (a.trainer, a.pkg))
    if os.path.isfile(os.path.join(out, 'all', 'model_final_checkpoint.model')):
        print('TRAINING ALREADY FINISHED:', out); return
    tr = cls(plans_file, 'all', output_folder=out, dataset_directory=dataset_directory, batch_dice=batch_dice, stage=stage,
             unpack_data=not a.use_compressed_data, deterministic=False, fp16=True)
    if a.smoke_epochs: tr.max_num_epochs = a.smoke_epochs
    if a.smoke_iters: tr.num_batches_per_epoch = a.smoke_iters; tr.num_val_batches_per_epoch = max(1, a.smoke_iters // 5)
    if a.smoke_batch:                                     # the plans set the batch size inside initialize(): override it there
        _pp = tr.process_plans

        def process_plans(plans):
            _pp(plans); tr.batch_size = a.smoke_batch
        tr.process_plans = process_plans
    tr.initialize(True)
    if os.path.isfile(os.path.join(tr.output_folder, 'model_latest.model')):
        tr.load_latest_checkpoint(); print('RESUMED at epoch', tr.epoch, flush=True)
    elif a.pretrained_weights:
        lw = importlib.import_module(a.pkg + '.run.load_pretrained_weights')
        fn = getattr(lw, 'load_pretrained_weights_resampling' if a.resample_weights else 'load_pretrained_weights')
        fn(tr.network, a.pretrained_weights); print('INITIALISED from', a.pretrained_weights, 'resample', a.resample_weights, flush=True)
    print('TRAINER %s epochs %d iters/epoch %d lr %s patch %s batch %s' % (a.trainer, tr.max_num_epochs, tr.num_batches_per_epoch,
          tr.initial_lr, list(tr.patch_size), tr.batch_size), flush=True)
    tr.run_training()
    print('TRAINING FINISHED:', tr.output_folder)


if __name__ == '__main__':
    main()
