#!/usr/bin/env python3
"""nnU-Net v1 `plan_and_preprocess` (crop, fingerprint, plan, preprocess) for the v1 forks; -pl2d None. Same code and results as
the stock command, with one saving: only the full-resolution stage, the one `3d_fullres` trains on, is written. The stock
command also writes a low-resolution copy of the whole dataset that is used by the 3D cascade only.
usage: nnunet_v1_preprocess.py --pkg nnunet|nnunet_mednext --task 901 --planner CLASS --np N"""
import argparse, importlib, os, pickle, shutil
from collections import OrderedDict
from multiprocessing import Pool
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryFile

import numpy as np


def _sample_ct_case(args):
    path, modality = args
    with np.load(path) as archive:
        data = archive['data']
    return data[modality][data[-1] > 0][::10].copy()


def _disk_stats(stream, dtype):
    if not stream.tell():
        return (np.nan,) * 7
    stream.flush()
    samples = np.memmap(stream, dtype=dtype, mode='r+')
    try:
        mean = samples.mean(dtype=np.float64)
        squared = 0.0
        for start in range(0, samples.size, 1_000_000):
            delta = samples[start:start + 1_000_000].astype(np.float64) - mean
            squared += np.dot(delta, delta)
        mn, mx = samples.min(), samples.max()
        low, med, high = np.percentile(samples, (0.5, 50, 99.5), overwrite_input=True)
        return med, mean, np.sqrt(squared / samples.size), mn, mx, high, low
    finally:
        del samples


def use_disk_intensity_stats(module):
    """Keep stock foreground sampling and exact quantiles, without holding all cases in RAM."""
    analyzer = importlib.import_module(module).DatasetAnalyzer
    stock = analyzer.collect_intensity_properties
    keys = ('median', 'mean', 'sd', 'mn', 'mx', 'percentile_99_5', 'percentile_00_5')

    def collect(self, num_modalities):
        cache = Path(self.intensityproperties_file)
        if not self.overwrite and cache.is_file():
            return stock(self, num_modalities)

        folder = Path(self.folder_with_cropped_data)
        cases = self.patient_identifiers
        results = OrderedDict()
        batch_size = 2 * self.num_processes
        with Pool(self.num_processes) as pool:
            for modality in range(num_modalities):
                local = OrderedDict()
                dtype = None
                with TemporaryFile(dir=folder) as samples:
                    for start in range(0, len(cases), batch_size):
                        batch = cases[start:start + batch_size]
                        arrays = pool.map(_sample_ct_case, [(folder / (case + '.npz'), modality) for case in batch])
                        for case, values in zip(batch, arrays):
                            dtype = values.dtype if dtype is None else dtype
                            if values.dtype != dtype:
                                raise ValueError(f'Inconsistent CT sample dtype for {case}: {values.dtype} != {dtype}')
                            values.tofile(samples)
                            local[case] = OrderedDict(zip(keys, self._compute_stats(values)))
                        if start // batch_size % 32 == 0:
                            print(f'CT modality {modality}: sampled {start + len(batch)}/{len(cases)} cases', flush=True)
                    results[modality] = OrderedDict(zip(keys, _disk_stats(samples, dtype)))
                    results[modality]['local_props'] = local

        tmp = NamedTemporaryFile(dir=cache.parent, delete=False)
        staging = Path(tmp.name)
        try:
            with tmp:
                pickle.dump(results, tmp)
            staging.replace(cache)
        finally:
            staging.unlink(missing_ok=True)
        return results

    analyzer.collect_intensity_properties = collect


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
    ap.add_argument('--np', type=int, required=True)
    ap.add_argument('--disk-intensity-stats', action='store_true')
    a = ap.parse_args(); P = a.pkg
    if a.np < 1:
        ap.error('--np must be positive')
    full_resolution_only(P + '.preprocessing.preprocessing')
    if P == 'nnunet_mednext': full_resolution_only('nnunet.preprocessing.preprocessing')      # MedNeXt takes the class from stock nnunet
    if a.disk_intensity_stats:
        use_disk_intensity_stats(P + '.experiment_planning.DatasetAnalyzer')
    stock = importlib.import_module(P + '.experiment_planning.nnUNet_plan_and_preprocess')
    import sys
    sys.argv = ['plan_and_preprocess', '-t', str(a.task), '-pl3d', a.planner, '-pl2d', 'None', '-tl', str(a.np), '-tf', str(a.np)]
    stock.main()
    paths = importlib.import_module(P + '.paths')
    for d in Path(paths.nnUNet_cropped_data).glob('Task%03d_*' % a.task): shutil.rmtree(str(d))    # intermediate copy, no longer needed


if __name__ == '__main__':
    main()
