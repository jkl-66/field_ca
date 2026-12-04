#!/usr/bin/env python3
"""Prepare Dataset875 on a Slurm compute node, never on the shared filesystem.

Use the pinned env_v1/bin/python. PLAN fingerprints ONLY real_train and publishes
three small immutable JSON files to --root. PREPROCESS uses those frozen A-only
statistics for the union cache. No test case is materialized. Fold 0 is A (real),
fold 1 is B (real + synthetic); monitor_ids are shared real TRAINING cases, not an
independent validation set. The parent supplies/protects the held-out test list.

Cached dataset.json is byte-identical to the frozen root dataset.json:
numTraining denotes the REAL FINGERPRINT POOL, not the union cache cardinality.
Actual train/monitor membership is exclusively specified by splits_final.json.
READY.json and all per-case artifacts are written beneath --local only.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import importlib.metadata
import json
import multiprocessing
import os
from pathlib import Path
import re
import shutil
import socket
import sys
import tempfile

from fieldca import site as _site
REPO = _site.inp('nnunet_repo')
ENV = REPO.parent / 'env_v1'
DATASET = 'Dataset875_PanVascAB'
PLANS = 'nnUNetPlans'
CONFIG = '3d_fullres'
REMAP = {5: 1, 26: 2, 27: 3, 19: 4, 18: 5, 20: 6, 28: 7}
LABELS = {'background': 0, 'CA': 1, 'SMA': 2, 'regional_veins': 3,
          'pancreas_head': 4, 'pancreas_body': 5, 'pancreas_tail': 6,
          'tumor': 7}
FROZEN = ('dataset.json', 'plans.json', 'dataset_fingerprint.json')


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def json_bytes(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + chr(10)).encode()


def publish(path, data, immutable=False):
    """Atomically publish small metadata, refusing changed frozen inputs."""
    path = Path(path)
    require(not path.is_symlink(), f'Refusing metadata symlink: {path}')
    if path.exists() and immutable:
        require(path.read_bytes() == data, f'Frozen metadata differs: {path}; use a new root/local directory')
        return
    fd, tmp = tempfile.mkstemp(prefix='.' + path.name + '.', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def check_space_budget(free_bytes, reserved_bytes=0, new_bytes=0):
    required = 20 * 1024 ** 3 + reserved_bytes + new_bytes
    require(free_bytes >= required,
            f'Low node-local space: free={free_bytes / 1024**3:.2f} GiB, '
            f'required={required / 1024**3:.2f} GiB (20 GiB floor + concurrent output reservations)')


@contextmanager
def reserve_case_space(local, estimated_bytes):
    """Reserve conservative output bytes across workers without serializing work.

    In-progress bytes are conservatively counted twice once physically written.
    Stale reservations after a killed worker fail closed; use a fresh local tree.
    This does not protect against unrelated processes filling the same mount.
    """
    import fcntl
    local = Path(local)
    ledger = local / 'DISK_RESERVATIONS.json'
    require(not ledger.is_symlink(), f'Refusing reservation symlink: {ledger}')
    token = str(os.getpid())
    with ledger.open('a+', encoding='utf-8') as lock:
        def read_locked():
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            lock.seek(0)
            return json.loads(lock.read() or '{}')

        def write_unlock(claims):
            lock.seek(0)
            lock.truncate()
            lock.write(json.dumps(claims))
            lock.flush()
            os.fsync(lock.fileno())
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)

        claims = read_locked()
        require(token not in claims, 'Stale/nested disk reservation; use a fresh local tree')
        check_space_budget(shutil.disk_usage(local).free, sum(claims.values()), estimated_bytes)
        claims[token] = int(estimated_bytes)
        write_unlock(claims)
        try:
            yield
        finally:
            claims = read_locked()
            claims.pop(token, None)
            write_unlock(claims)
    check_space_budget(shutil.disk_usage(local).free)


def preprocessed_output_budget(entry, manager, configuration):
    """Header-only uncropped output estimate: float32 CT + int16 seg, 50% overhead."""
    import nibabel as nib
    import numpy as np
    image = nib.load(entry['ct'])
    permutation = np.argsort(nib.orientations.io_orientation(image.affine)[:, 0])
    shape = np.asarray(image.shape)[permutation][::-1][manager.transpose_forward]
    spacing = np.asarray(image.header.get_zooms())[permutation][::-1][manager.transpose_forward]
    target = np.asarray(configuration.spacing)
    require(np.isfinite(target).all() and (target > 0).all(), 'Invalid target spacing')
    upper_shape = np.ceil(shape * spacing / target).astype(np.int64) + 1
    return 9 * int(np.prod(upper_shape)) + 64 * 1024 ** 2


def local_filesystem(path):
    """Fail closed on shared/unknown mounts, including symlinks into the shared filesystem."""
    path = Path(path).resolve()
    require(not str(path).startswith(str(_site.root('shared_fs'))), f'--local must not resolve into the shared file system: {path}')
    candidates = []
    for line in Path('/proc/self/mountinfo').read_text().splitlines():
        before, after = line.split(' - ', 1)
        mount_text = before.split()[4]
        for octal, character in [('040', ' '), ('011', chr(9)), ('012', chr(10)), ('134', chr(92))]:
            mount_text = mount_text.replace(chr(92) + octal, character)
        mount = Path(mount_text).resolve()
        if path == mount or mount in path.parents:
            candidates.append((len(str(mount)), after.split()[0], str(mount)))
    require(bool(candidates), f'Cannot identify filesystem for {path}')
    _, fs, mount = max(candidates)
    require(fs in {'ext2', 'ext3', 'ext4', 'xfs', 'tmpfs', 'btrfs', 'overlay', 'zfs'},
            f'--local must be node-local; detected {fs} at {mount}')
    return {'type': fs, 'mount': mount}


def check_compute():
    require(sys.platform == 'linux', 'Preparation requires Linux on a Slurm compute node')
    require(os.environ.get('SLURM_JOB_ID') and os.environ.get('SLURMD_NODENAME'),
            'Run preparation only inside a Slurm compute allocation (JOB_ID and SLURMD_NODENAME required)')
    require('login' not in socket.gethostname().lower(), 'Refusing preparation on a login node')
    require(Path(sys.prefix).resolve() == ENV.resolve(), f'Use {ENV}/bin/python, not {sys.executable}')


def setup_imports(local):
    sys.path.insert(0, str(REPO))
    for key, directory in [('nnUNet_raw', 'nnUNet_raw'),
                           ('nnUNet_preprocessed', 'nnUNet_preprocessed'),
                           ('nnUNet_results', 'nnUNet_results')]:
        os.environ[key] = str(local / directory)
    # Spawned workers inherit paths and thread limits. No neural-network training here.
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[key] = '1'
    import nnunetv2
    require(Path(nnunetv2.__file__).resolve().is_relative_to(REPO.resolve()), 'nnunetv2 did not load from pinned repo')
    require(importlib.metadata.version('nnunetv2') == '2.8.1', 'Expected nnunetv2==2.8.1')


def load_manifest(root):
    data = json.loads((root / 'MANIFEST.json').read_text())
    real, synth = data['real_train'], data['synthetic']
    require(isinstance(real, list) and isinstance(synth, list) and real, 'Manifest requires nonempty real_train and synthetic list')
    require(type(data['expected_real_count']) is int and len(real) == data['expected_real_count'], 'Real count disagrees with expected_real_count')
    ids = []
    for entry in real + synth:
        cid = entry['case_id']
        require(isinstance(cid, str) and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', cid), f'Unsafe case ID: {cid!r}')
        require(not cid.endswith('_seg'), f'Case ID conflicts with Blosc2 segmentation suffix: {cid}')
        ids.append(cid)
        for field in ('ct', 'label'):
            p = Path(entry[field])
            require(p.is_absolute() and p.is_file() and str(p).endswith('.nii.gz'), f'Expected existing absolute .nii.gz {field}: {p}')
    require(len(ids) == len(set(ids)), 'Duplicate real/synthetic case IDs')
    real_ids = [e['case_id'] for e in real]
    monitor, test = data['monitor_ids'], data['test_ids']
    require(isinstance(monitor, list) and monitor and len(monitor) == len(set(monitor)), 'monitor_ids must be a nonempty unique list')
    require(isinstance(test, list) and test and len(test) == len(set(test)), 'test_ids must be a nonempty unique list')
    require(set(monitor) <= set(real_ids), 'Every monitor ID must be a real_train ID; never synthetic')
    require(not set(ids).intersection(test), 'Held-out test IDs overlap training/cache IDs')
    return data


def geometry_equal(a, b):
    import numpy as np
    return (a.shape == b.shape and np.allclose(a.affine, b.affine, rtol=0, atol=1e-5)
            and a.header.get_xyzt_units() == b.header.get_xyzt_units()
            and np.allclose(a.header.get_zooms(), b.header.get_zooms(), rtol=0, atol=1e-6))


def canonical_geometry_matches(a, b):
    """Compare RAS geometry without loading/reorienting pixels or changing units.

    Audited CTs and native labels can use different raw orientations and unit
    tags (CT mm, label unknown); matching uses canonical shape/affine only.
    The image reader applies standard reorientation later, not header repair.
    """
    import nibabel as nib
    import numpy as np
    if a.ndim != 3 or b.ndim != 3:
        return False
    canonical = []
    for image in (a, b):
        orientation = nib.orientations.io_orientation(image.affine)
        if not np.isfinite(orientation).all():
            return False
        shape = tuple(np.asarray(image.shape)[np.argsort(orientation[:, 0])])
        affine = image.affine @ nib.orientations.inv_ornt_aff(orientation, image.shape)
        canonical.append((shape, affine))
    return (canonical[0][0] == canonical[1][0]
            and np.allclose(canonical[0][1], canonical[1][1], rtol=0, atol=1e-4))


def materialize_one(entry, raw):
    import nibabel as nib
    import numpy as np
    raw = Path(raw)
    check_space_budget(shutil.disk_usage(raw).free)
    cid = entry['case_id']
    image_dest = raw / 'imagesTr' / (cid + '_0000.nii.gz')
    label_dest = raw / 'labelsTr' / (cid + '.nii.gz')
    ct, source = nib.load(entry['ct']), nib.load(entry['label'])
    require(canonical_geometry_matches(ct, source), f'CT/label canonical geometry mismatch: {cid}; no correction is performed')
    require(np.isfinite(source.affine).all(), f'Nonfinite affine: {cid}')
    values = np.asanyarray(source.dataobj)
    require(np.isfinite(values).all() and np.equal(values, np.rint(values)).all(), f'Nonintegral/nonfinite native labels: {cid}')
    mapped = np.zeros(values.shape, dtype=np.uint8)
    for old, new in REMAP.items():
        mapped[values == old] = new
    del values
    if image_dest.is_symlink():
        require(image_dest.resolve() == Path(entry['ct']).resolve(), f'Wrong existing image symlink: {cid}')
    else:
        require(not image_dest.exists(), f'Expected image symlink, found file: {image_dest}')
        image_dest.symlink_to(Path(entry['ct']).resolve())
    require(not label_dest.is_symlink(), f'Refusing remapped-label symlink: {label_dest}')
    if not label_dest.exists():
        header = source.header.copy()
        header.set_data_dtype(np.uint8)
        header.set_slope_inter(1, 0)
        output = source.__class__(mapped, source.affine.copy(), header=header)
        # Retain original qform/sform codes and matrices; never repair affine/units.
        for key in ('qform_code', 'sform_code', 'quatern_b', 'quatern_c', 'quatern_d',
                    'qoffset_x', 'qoffset_y', 'qoffset_z', 'srow_x', 'srow_y', 'srow_z', 'pixdim', 'xyzt_units'):
            output.header[key] = source.header[key]
        # uint8 NIfTI + generous gzip/header overhead; concurrent writers reserve separately.
        budget = 2 * int(mapped.nbytes) + 16 * 1024 ** 2
        with reserve_case_space(raw.parents[1], budget):
            nib.save(output, str(label_dest))
    saved = nib.load(str(label_dest))
    require(geometry_equal(source, saved), f'Remapped label changed geometry: {cid}')
    for key in ('qform_code', 'sform_code', 'xyzt_units'):
        require(np.array_equal(source.header[key], saved.header[key]), f'Header field changed: {cid}/{key}')
    require(np.array_equal(np.asanyarray(saved.dataobj), mapped), f'Remapped label content mismatch: {cid}')
    return {'case_id': cid, 'raw_label_sha256': sha256(label_dest), 'geometry_preserved': True}


def run_parallel(function, arguments, workers):
    results = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        pending = {pool.submit(function, *args): args[0] for args in arguments}
        for future in as_completed(pending):
            result = future.result()
            results.append(result)
            print(json.dumps({'completed': len(results), 'total': len(pending), 'case_id': result['case_id']}), flush=True)
    return sorted(results, key=lambda row: row['case_id'])


def assert_raw_members(raw, entries):
    ids = {r['case_id'] for r in entries}
    require({p.name for p in (raw / 'imagesTr').iterdir()} == {i + '_0000.nii.gz' for i in ids}, 'Unexpected raw image membership (synthetic/test/stale data)')
    require({p.name for p in (raw / 'labelsTr').iterdir()} == {i + '.nii.gz' for i in ids}, 'Unexpected raw label membership')


def validate_plans(plans, dataset):
    require(plans['dataset_name'] == DATASET, 'Wrong planned dataset')
    require(plans['plans_name'] == PLANS and plans['experiment_planner_used'] == 'ExperimentPlanner', 'Requires standard ExperimentPlanner')
    require(plans['image_reader_writer'] == 'NibabelIOWithReorient', 'Unexpected image IO')
    cfg = plans['configurations'][CONFIG]
    require(cfg['batch_size'] == 2, 'Expected batch size 2')
    require(cfg['architecture']['network_class_name'] == 'dynamic_network_architectures.architectures.unet.PlainConvUNet', 'Requires standard PlainConvUNet')
    require(cfg['preprocessor_name'] == 'DefaultPreprocessor', 'Requires standard preprocessing')
    require(cfg['normalization_schemes'] == ['CTNormalization'], 'Expected CT normalization')
    require(dataset['labels'] == LABELS and dataset['channel_names'] == {'0': 'CT'}, 'Frozen dataset schema changed')
    return cfg


def plan(root, local, manifest, workers, target):
    from nnunetv2.experiment_planning.dataset_fingerprint.fingerprint_extractor import DatasetFingerprintExtractor
    from nnunetv2.experiment_planning.experiment_planners.default_experiment_planner import ExperimentPlanner
    raw, cache = local / 'nnUNet_raw' / DATASET, local / 'nnUNet_preprocessed' / DATASET
    metadata = {'channel_names': {'0': 'CT'}, 'labels': LABELS,
                'numTraining': len(manifest['real_train']), 'file_ending': '.nii.gz',
                'overwrite_image_reader_writer': 'NibabelIOWithReorient',
                'description': 'PanVasc AB: numTraining is real-only fingerprint pool; union cache membership is in explicit splits.',
                'panvasc_ab': {'manifest_sha256': sha256(root / 'MANIFEST.json'), 'planner_gpu_memory_target_gb': target,
                               'native_label_remap': {str(k): v for k, v in REMAP.items()},
                               'trainer': 'nnUNetTrainer', 'monitor_is_independent_validation': False}}
    publish(raw / 'dataset.json', json_bytes(metadata), immutable=True)
    run_parallel(materialize_one, [(e, str(raw)) for e in manifest['real_train']], workers)
    assert_raw_members(raw, manifest['real_train'])
    extractor = DatasetFingerprintExtractor(DATASET, num_processes=workers, verbose=False)
    extractor.run(overwrite_existing=True)
    planner = ExperimentPlanner(DATASET, gpu_memory_target_in_gb=target, plans_name=PLANS)
    plans = planner.plan_experiment()
    cfg = plans['configurations'][CONFIG]
    require(cfg['batch_size'] >= 2, 'Planner did not establish a batch>=2 memory budget')
    cfg['batch_size'] = 2  # Never raises batch size, so stays inside the conservative 8/12GB estimate.
    validate_plans(plans, metadata)
    estimate = planner.static_estimate_VRAM_usage(cfg['patch_size'], 1, len(LABELS),
                cfg['architecture']['network_class_name'], cfg['architecture']['arch_kwargs'],
                cfg['architecture']['_kw_requires_import'])
    require(estimate <= planner.UNet_reference_val_3d * target / planner.UNet_reference_val_corresp_GB,
            'Planned patch exceeds requested conservative GPU-memory proxy')
    plans['panvasc_ab'] = {'manifest_sha256': sha256(root / 'MANIFEST.json'),
                          'planner_gpu_memory_target_gb': target, 'training_gpu_budget_gb': 24,
                          'batch_size_forced_to': 2, 'memory_is_planner_estimate_not_runtime_measurement': True}
    publish(cache / (PLANS + '.json'), json_bytes(plans))
    payloads = {'dataset.json': json_bytes(metadata), 'plans.json': json_bytes(plans),
                'dataset_fingerprint.json': (cache / 'dataset_fingerprint.json').read_bytes()}
    # Validate every existing destination before publishing any frozen file.
    for name, data in payloads.items():
        if (root / name).exists():
            require((root / name).read_bytes() == data, f'Frozen output differs: {root / name}')
    for name, data in payloads.items():
        publish(root / name, data, immutable=True)
    print(json.dumps({'mode': 'plan', 'real_count': len(manifest['real_train']),
                      'patch_size': cfg['patch_size'], 'batch_size': 2,
                      'sha256': {name: sha256(root / name) for name in FROZEN}}), flush=True)


def preprocess_one(entry, raw, output, plans_file, dataset_file):
    import numpy as np
    from nnunetv2.preprocessing.preprocessors.default_preprocessor import DefaultPreprocessor
    from nnunetv2.training.dataloading.nnunet_dataset import nnUNetDatasetBlosc2
    from nnunetv2.utilities.plans_handling.plans_handler import PlansManager
    cid = entry['case_id']
    prefix = Path(output) / cid
    files = [Path(str(prefix) + suffix) for suffix in ('.b2nd', '_seg.b2nd', '.pkl')]
    require(not any(p.exists() for p in files), f'Existing/partial cache for {cid}; use a fresh --local directory')
    manager = PlansManager(plans_file)
    dataset = json.loads(Path(dataset_file).read_text())
    configuration = manager.get_configuration(CONFIG)
    budget = preprocessed_output_budget(entry, manager, configuration)
    with reserve_case_space(Path(raw).parents[1], budget):
        DefaultPreprocessor(verbose=False).run_case_save(str(prefix),
            [str(Path(raw) / 'imagesTr' / (cid + '_0000.nii.gz'))],
            str(Path(raw) / 'labelsTr' / (cid + '.nii.gz')),
            manager, configuration, dataset)
        require(sum(p.stat().st_size for p in files if p.exists()) <= budget,
                f'Preprocessed output exceeded conservative storage estimate: {cid}')
    require(all(p.is_file() and p.stat().st_size > 0 for p in files), f'Incomplete cache: {cid}')
    data, seg, _, props = nnUNetDatasetBlosc2(output, identifiers=[cid]).load_case(cid)
    require(len(data.shape) == 4 and data.shape[0] == 1 and data.shape == seg.shape, f'Invalid cached shapes: {cid}')
    # Decode every slab, not just the header, to detect truncated/corrupt artifacts.
    for z in range(data.shape[1]):
        image_slab = data[:, z:z + 1]
        label_slab = seg[:, z:z + 1]
        require(np.isfinite(image_slab).all(), f'Nonfinite preprocessed image: {cid}')
        require(np.isin(label_slab, [-1, *range(8)]).all(), f'Unexpected preprocessed labels: {cid}')
    require(all(k in props for k in ('spacing', 'shape_before_cropping', 'bbox_used_for_cropping', 'class_locations')), f'Incomplete properties: {cid}')
    return {'case_id': cid, 'complete': True, 'shape': list(data.shape),
            'artifacts': {p.name: {'bytes': p.stat().st_size, 'sha256': sha256(p)} for p in files}}


def preprocess(root, local, manifest, workers):
    raw, cache = local / 'nnUNet_raw' / DATASET, local / 'nnUNet_preprocessed' / DATASET
    frozen = {name: (root / name).read_bytes() for name in FROZEN}
    metadata, plans = json.loads(frozen['dataset.json']), json.loads(frozen['plans.json'])
    require(metadata['numTraining'] == len(manifest['real_train']), 'Frozen fingerprint count differs')
    require(metadata['panvasc_ab']['manifest_sha256'] == sha256(root / 'MANIFEST.json'), 'Manifest changed after planning')
    cfg = validate_plans(plans, metadata)
    require(plans['foreground_intensity_properties_per_channel'] == json.loads(frozen['dataset_fingerprint.json'])['foreground_intensity_properties_per_channel'], 'Normalization differs from frozen A fingerprint')
    for name, data in frozen.items():
        publish(cache / ((PLANS + '.json') if name == 'plans.json' else name), data, immutable=True)
    publish(raw / 'dataset.json', frozen['dataset.json'], immutable=True)
    union = manifest['real_train'] + manifest['synthetic']
    raw_records = run_parallel(materialize_one, [(e, str(raw)) for e in union], workers)
    assert_raw_members(raw, union)
    output = cache / cfg['data_identifier']
    require(output.parent == cache and output.name == PLANS + '_3d_fullres', 'Unsafe/unexpected cache data identifier')
    require(not output.exists(), f'Preprocess cache already exists: {output}; no deletion or reuse of partial caches')
    output.mkdir()
    gt = cache / 'gt_segmentations'
    gt.mkdir(exist_ok=True)
    for entry in union:
        name = entry['case_id'] + '.nii.gz'
        dest, source = gt / name, raw / 'labelsTr' / name
        require(not dest.exists() and not dest.is_symlink(), f'Existing GT artifact: {dest}')
        dest.symlink_to(source)
    real_ids = [e['case_id'] for e in manifest['real_train']]
    union_ids = [e['case_id'] for e in union]
    splits = [{'train': real_ids, 'val': manifest['monitor_ids']},
              {'train': union_ids, 'val': manifest['monitor_ids']}]
    publish(cache / 'splits_final.json', json_bytes(splits), immutable=True)
    records = run_parallel(preprocess_one, [(e, str(raw), str(output), str(cache / (PLANS + '.json')),
                                            str(cache / 'dataset.json')) for e in union], workers)
    from nnunetv2.training.dataloading.nnunet_dataset import nnUNetDatasetBlosc2
    require(set(nnUNetDatasetBlosc2.get_identifiers(str(output))) == set(union_ids), 'Cache ID set mismatch')
    for name, data in frozen.items():
        require((root / name).read_bytes() == data, f'Frozen root metadata changed during preprocessing: {name}')
        local_name = (PLANS + '.json') if name == 'plans.json' else name
        require((cache / local_name).read_bytes() == data, f'Cached frozen metadata changed: {name}')
    require(metadata['panvasc_ab']['manifest_sha256'] == sha256(root / 'MANIFEST.json'), 'Manifest changed during preprocessing')
    raw_by_id = {row['case_id']: row for row in raw_records}
    for row in records:
        row.update(raw_by_id[row['case_id']])
    ready = {'schema_version': 1, 'dataset': DATASET, 'configuration': CONFIG, 'plans_identifier': PLANS,
             'trainer': 'nnUNetTrainer', 'architecture': cfg['architecture']['network_class_name'],
             'manifest_sha256': sha256(root / 'MANIFEST.json'),
             'frozen_sha256': {name: sha256(root / name) for name in FROZEN},
             'splits_sha256': sha256(cache / 'splits_final.json'),
             'real_count': len(real_ids), 'synthetic_count': len(manifest['synthetic']), 'cache_count': len(union_ids),
             'monitor_count': len(manifest['monitor_ids']), 'test_count_cached': 0,
             'monitor_is_independent_validation': False, 'numTraining_means': 'real-only fingerprint pool',
             'folds': {'A': 0, 'B': 1}, 'batch_size': 2, 'host': socket.gethostname(),
             'slurm_job_id': os.environ['SLURM_JOB_ID'], 'local': str(local),
             'preprocessed_dataset': str(cache), 'case_verification': records}
    publish(local / 'READY.json', json_bytes(ready), immutable=True)
    print(json.dumps({'mode': 'preprocess', 'ready': str(local / 'READY.json'),
                      'cache_count': len(records), 'ready_sha256': sha256(local / 'READY.json')}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('plan', 'preprocess'), required=True)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--local', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--gpu-memory-target', type=int, choices=(8, 12), default=8)
    parser.add_argument('--min-free-gb', type=float, default=300, help='Required node-local free GiB before materialization')
    args = parser.parse_args()
    check_compute()
    require(args.workers > 0 and args.min_free_gb >= 0, 'Invalid workers/free-space threshold')
    root, local = args.root.resolve(), args.local.resolve()
    require(root.is_dir() and (root / 'MANIFEST.json').is_file(), 'Missing root/MANIFEST.json')
    require(root != local and root not in local.parents and local not in root.parents, 'Shared root and local must be separate trees')
    mount = local_filesystem(local)
    local.mkdir(parents=True, exist_ok=True)
    require(shutil.disk_usage(local).free >= args.min_free_gb * 1024 ** 3, f'Need >= {args.min_free_gb} GiB free node-local storage')
    manifest = load_manifest(root)
    marker = {'manifest_sha256': sha256(root / 'MANIFEST.json'), 'dataset': DATASET, 'filesystem': mount}
    publish(local / 'PREPARE_STATE.json', json_bytes(marker), immutable=True)
    for base in ('nnUNet_raw', 'nnUNet_preprocessed'):
        folder = local / base / DATASET
        folder.mkdir(parents=True, exist_ok=True)
        require(folder.resolve().is_relative_to(local), f'Dataset path escapes local storage: {folder}')
        local_filesystem(folder)
    for name in ('imagesTr', 'labelsTr'):
        folder = local / 'nnUNet_raw' / DATASET / name
        folder.mkdir(exist_ok=True)
        require(folder.resolve().is_relative_to(local), f'Raw path escapes local storage: {folder}')
    setup_imports(local)
    if args.mode == 'plan':
        plan(root, local, manifest, args.workers, args.gpu_memory_target)
    else:
        preprocess(root, local, manifest, args.workers)


if __name__ == '__main__':
    main()
