#!/usr/bin/env python3
"""nnU-Net v1 `plan_and_preprocess` (crop, fingerprint, plan, preprocess) for the v1 forks; -pl2d None. Same code and results as
the stock command, with one saving: only the full-resolution stage, the one `3d_fullres` trains on, is written. The stock
command also writes a low-resolution copy of the whole dataset that is used by the 3D cascade only.
usage: nnunet_v1_preprocess.py --pkg nnunet|nnunet_mednext --task 901 --planner CLASS --np N"""
import argparse, importlib, os, shutil
from pathlib import Path


def full_resolution_only(module):
    G = importlib.import_module(module).GenericPreprocessor
    stock = G.run
    if getattr(stock, '_full_only', False): return

    def run(self, target_spacings, inp, out, ident, num_threads=8, force_separate_z=None):
        last = len(target_spacings) - 1; th = num_threads[-1] if isinstance(num_threads, (list, tuple)) else num_threads
        dst = Path(out) / ('%s_stage%d' % (ident, last)); tmp = Path(out) / ('%s_tmp_stage0' % ident)
        for d in (dst, tmp): shutil.rmtree(str(d), ignore_errors=True)
        stock(self, [target_spacings[-1]], inp, out, ident + '_tmp', th, force_separate_z)
        os.rename(str(tmp), str(dst))
    run._full_only = True
    G.run = run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pkg', required=True); ap.add_argument('--task', type=int, required=True); ap.add_argument('--planner', required=True)
    ap.add_argument('--np', type=int, required=True); a = ap.parse_args(); P = a.pkg
    full_resolution_only(P + '.preprocessing.preprocessing')
    if P == 'nnunet_mednext': full_resolution_only('nnunet.preprocessing.preprocessing')      # MedNeXt takes the class from stock nnunet
    stock = importlib.import_module(P + '.experiment_planning.nnUNet_plan_and_preprocess')
    import sys
    sys.argv = ['plan_and_preprocess', '-t', str(a.task), '-pl3d', a.planner, '-pl2d', 'None', '-tl', str(a.np), '-tf', str(a.np)]
    stock.main()
    paths = importlib.import_module(P + '.paths')
    for d in Path(paths.nnUNet_cropped_data).glob('Task%03d_*' % a.task): shutil.rmtree(str(d))    # intermediate copy, no longer needed


if __name__ == '__main__':
    main()
