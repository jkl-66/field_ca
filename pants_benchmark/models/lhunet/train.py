#!/usr/bin/env python3
"""= `nnUNetv2_train 901 3d_fullres all -tr lhunetPanTSTrainer --c` of LHU-Net's modified nnU-Net, without the final prediction
of all training cases. Continues from checkpoint_latest; a finished training returns at once."""
import multiprocessing, os, sys
from types import SimpleNamespace

import torch
from torch.backends import cudnn


def main():
    from nnunetv2.run.run_training import get_trainer_from_args, maybe_load_checkpoint
    args = SimpleNamespace(dataset_name_or_id='901', configuration='3d_fullres', fold='all', tr='lhunetPanTSTrainer', p='nnUNetPlans', amp=False)
    torch.set_num_threads(1)
    tr = get_trainer_from_args('901', '3d_fullres', 'all', 'lhunetPanTSTrainer', 'nnUNetPlans', device=torch.device('cuda'), parser_args=args)
    final = os.path.join(tr.output_folder, 'checkpoint_final.pth')
    if os.path.isfile(final): print('TRAINING ALREADY FINISHED:', final); return
    maybe_load_checkpoint(tr, True, False, None)
    cudnn.deterministic = False; cudnn.benchmark = True
    print('lhunetPanTSTrainer: epochs %d, iterations per epoch %d, lr %s' % (tr.num_epochs, tr.num_iterations_per_epoch, tr.initial_lr), flush=True)
    tr.run_training()
    assert os.path.isfile(final), 'training returned without ' + final
    print('TRAINING FINISHED: %s (peak GPU memory %.1f GB)' % (final, torch.cuda.max_memory_reserved() / 2 ** 30), flush=True)
    for p in multiprocessing.active_children(): p.terminate()
    sys.stdout.flush(); os._exit(0)


if __name__ == '__main__':
    main()
