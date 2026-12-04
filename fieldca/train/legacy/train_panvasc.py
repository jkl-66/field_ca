#!/usr/bin/env python3
"""Fresh-scratch PanVasc A/B: standard 3D fullres nnU-Net, seven classes.

Scientific execution is restricted to XEC Slurm compute allocations. --help and
stdlib-only validation helpers are safe to inspect locally. No jobs are submitted.
--cache is the nnUNet_preprocessed root containing Dataset875_PanVascAB.
Use different --results roots for smoke and train; arms may share a results root.
Both smoke PASS receipts are mandatory before either full training invocation.
The shared real-only 'val' pool is TRAINING-SET MONITORING, not held-out validation.
"""
import argparse
import copy
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import tempfile
import time
import traceback
import types
import zipfile

from fieldca import site as _site
REPO = _site.inp('nnunet_repo')
REPO_PIN = '1e75e5b9d996e5cc5036fc26019f52711f77e431'
DATASET = 'Dataset875_PanVascAB'
PLANS = 'nnUNetPlans'
CONFIG = '3d_fullres'
SEED = 20261101
EPOCHS = 1000
TRAIN_BATCHES = 250
MONITOR_BATCHES = 50
SCHEMA = 'panvasc-vanilla-ab-v1'


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def object_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def atomic_json(path, value):
    """Atomic replacement, only used for this invocation's owned status artifacts."""
    path = Path(path)
    fd, temporary = tempfile.mkstemp(prefix=path.name + '.tmp.', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write(chr(10))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def ids(values, label):
    require(isinstance(values, list), label + ' must be a list')
    require(all(isinstance(x, str) and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', x)
                for x in values), label + ' contains invalid case IDs')
    require(len(values) == len(set(values)), label + ' contains duplicates')
    return values


def validate_manifest(manifest, splits):
    """Validate intentional monitor overlap and absolute test/synthetic isolation."""
    real = ids([row['case_id'] for row in manifest['real_train']], 'real_train')
    synthetic = ids([row['case_id'] for row in manifest['synthetic']], 'synthetic')
    monitor = ids(manifest['monitor_ids'], 'monitor_ids')
    test = ids(manifest['test_ids'], 'test_ids')
    expected = manifest['expected_real_count']
    require(type(expected) is int and expected > 0, 'expected_real_count must be a positive integer')
    require(len(real) == expected, 'Real training count differs from expected_real_count')
    require(len(test) == manifest.get('expected_test_count', 151), 'Unexpected held-out test count')
    require(bool(synthetic), 'B requires at least one synthetic training case')
    require(set(real) == set(monitor), 'Monitoring must use exactly ALL real training cases')
    require(not set(real) & set(synthetic), 'Real and synthetic case IDs overlap')
    require(not (set(real) | set(synthetic)) & set(test), 'Test case ID leakage')
    require(not set(monitor) & set(synthetic), 'Synthetic case in monitoring')
    # Source-patient/group leakage audit remains the preparation manifest's duty;
    # these checks cover case IDs, not a claim that renamed patients are disjoint.
    require(isinstance(splits, list) and len(splits) == 2, 'Exactly two explicit arm splits required')
    for fold, expected_train in enumerate((real, real + synthetic)):
        train = ids(splits[fold]['train'], 'split train')
        val = ids(splits[fold]['val'], 'split val')
        require(set(train) == set(expected_train), 'Incorrect training IDs in fold ' + str(fold))
        require(set(val) == set(real), 'Incorrect real-only monitoring IDs')
    require(splits[0]['val'] == splits[1]['val'], 'Both arms must use identical ordered monitoring IDs')
    return real, synthetic, monitor, test


def validate_inputs(root, cache):
    manifest = read_json(root / 'MANIFEST.json')
    plans = read_json(root / 'plans.json')
    dataset = read_json(root / 'dataset.json')
    base = cache / DATASET
    splits = read_json(base / 'splits_final.json')
    real, synthetic, monitor, test = validate_manifest(manifest, splits)
    require(plans['dataset_name'] == DATASET and plans['plans_name'] == PLANS,
            'Wrong dataset/plans name')
    require(read_json(base / (PLANS + '.json')) == plans, 'Cached plans differ from shared plans')
    require(read_json(base / 'dataset.json') == dataset, 'Cached dataset differs from shared dataset')
    require((base / 'dataset_fingerprint.json').is_file(), 'Cached fingerprint is missing')
    labels = dataset['labels']
    expected_labels = dict(background=0, CA=1, SMA=2, regional_veins=3,
                           pancreas_head=4, pancreas_body=5, pancreas_tail=6, tumor=7)
    require(labels == expected_labels and all(type(v) is int for v in labels.values()),
            'Exact PanVasc label names/IDs required: ' + str(expected_labels))
    require('regions_class_order' not in dataset and 'ignore' not in labels,
            'Region/ignore-label training is not allowed')
    require(dataset['channel_names'] == {'0': 'CT'}, 'Require single-channel CT')
    cm = plans['configurations'][CONFIG]
    require(cm['architecture']['network_class_name'] ==
            'dynamic_network_architectures.architectures.unet.PlainConvUNet',
            'Require standard PlainConvUNet, not ResEnc/PanCrop')
    require(cm.get('previous_stage') is None, 'Cascaded configuration is not allowed')
    require(type(cm['batch_size']) is int and cm['batch_size'] >= 1, 'Invalid planned batch size')
    require(len(cm['patch_size']) == 3, 'Require a 3D patch')
    binding = {
        'schema': SCHEMA, 'dataset': DATASET, 'plans_name': PLANS, 'configuration': CONFIG,
        'repo_pin': REPO_PIN, 'seed': SEED, 'epochs': EPOCHS,
        'train_batches_per_epoch': TRAIN_BATCHES, 'monitor_batches_per_epoch': MONITOR_BATCHES,
        'manifest_sha256': sha_file(root / 'MANIFEST.json'),
        'plans_sha256': sha_file(root / 'plans.json'),
        'dataset_sha256': sha_file(root / 'dataset.json'),
        'splits_content_sha256': object_sha(splits),
        'fingerprint_content_sha256': object_sha(read_json(base / 'dataset_fingerprint.json')),
        'wrapper_sha256': sha_file(Path(__file__)),
        'batch_size': cm['batch_size'], 'patch_size': cm['patch_size'],
    }
    return plans, dataset, splits, (real, synthetic, monitor, test), binding


def require_smokes(root, binding):
    records = []
    for arm in ('A', 'B'):
        receipt = read_json(root / ('RECEIPT_' + arm + '_smoke.json'))
        initial = read_json(root / ('INIT_' + arm + '_smoke.json'))
        require(receipt['status'] == 'PASS' and receipt['arm'] == arm
                and receipt['mode'] == 'smoke', 'Both smoke receipts must be PASS')
        require(receipt['binding'] == binding and initial['binding'] == binding,
                'Smoke binding differs from current experiment/source')
        require(initial['arm'] == arm and initial['mode'] == 'smoke', 'Wrong initialization record')
        require(receipt['train_steps'] == 2 and receipt['validation_steps'] == 2
                and receipt['optimizer_steps'] == 2 and receipt['finite'] is True,
                'Smoke did not perform two successful optimizer steps plus two monitor batches')
        require(receipt['initial_weights_sha256'] == initial['initial_weights_sha256'],
                'Smoke receipt/initialization mismatch')
        records.append(receipt)
    require(records[0]['initial_weights_sha256'] == records[1]['initial_weights_sha256'],
            'A/B scratch initializations differ')
    return records


def weights_sha(network):
    digest = hashlib.sha256()
    for name, tensor in sorted(network.state_dict().items()):
        array = tensor.detach().cpu().contiguous().numpy()
        digest.update(name.encode() + b'\0')
        digest.update(str(array.dtype).encode() + b'\0')
        digest.update(str(array.shape).encode() + b'\0')
        digest.update(array.tobytes())
    return digest.hexdigest()


def install_atomic_checkpoints(trainer):
    original_save = trainer.save_checkpoint
    output = Path(trainer.output_folder).resolve()

    def safe_save(self, filename):
        path = Path(filename).resolve()
        require(path.parent == output and path.name in {
            'checkpoint_latest.pth', 'checkpoint_best.pth', 'checkpoint_final.pth'},
            'Unexpected checkpoint destination')
        if self.disable_checkpointing:
            return
        fd, temporary = tempfile.mkstemp(prefix=path.name + '.tmp.', dir=path.parent)
        os.close(fd)
        try:
            original_save(temporary)
            require(Path(temporary).stat().st_size > 0, 'Empty checkpoint')
            with open(temporary, 'rb') as stream:
                os.fsync(stream.fileno())
            os.replace(temporary, path)
            directory_fd = os.open(str(path.parent), os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)

    trainer.save_checkpoint = types.MethodType(safe_save, trainer)


def run(args, report):
    require(os.name != 'nt' and os.environ.get('SLURM_JOB_ID')
            and os.environ.get('SLURMD_NODENAME'), 'Scientific execution requires XEC Slurm compute allocation')
    require(int(os.environ.get('WORLD_SIZE', '1')) == 1, 'Single GPU/process training only')
    root, cache, results = (Path(x).resolve() for x in (args.root, args.cache, args.results))
    plans, dataset, splits, pools, binding = validate_inputs(root, cache)
    report['binding'] = binding
    real, synthetic, monitor, test = pools
    report['counts'] = dict(real=len(real), synthetic=len(synthetic), monitor=len(monitor), test=len(test))
    report['monitoring_semantics'] = 'real-only training-set patch monitoring; NOT held-out validation'
    repo_head = subprocess.check_output(['git', '-C', str(REPO), 'rev-parse', 'HEAD'], text=True).strip()
    require(repo_head == REPO_PIN, 'Unexpected nnUNet source revision')
    require(not subprocess.check_output(['git', '-C', str(REPO), 'status', '--porcelain',
                                         '--untracked-files=no'], text=True).strip(),
            'Pinned nnUNet tracked source is modified')
    smokes = require_smokes(root, binding) if args.mode == 'train' else None
    fold = {'A': 0, 'B': 1}[args.arm]
    output = results / DATASET / ('nnUNetTrainer__' + PLANS + '__' + CONFIG) / ('fold_' + str(fold))
    require(not output.exists(), 'Refuse resume/reuse: result fold already exists: ' + str(output))
    os.environ.update(nnUNet_raw=str(root / 'nnUNet_raw'), nnUNet_preprocessed=str(cache),
                      nnUNet_results=str(results), nnUNet_compile='false')
    os.environ.pop('nnUNet_extTrainer', None)
    sys.path.insert(0, str(REPO))
    import numpy as np
    import torch
    from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
    from dynamic_network_architectures.architectures.unet import PlainConvUNet
    from nnunetv2.training.dataloading.nnunet_dataset import nnUNetDatasetBlosc2
    require(Path(inspect.getfile(nnUNetTrainer)).resolve().is_relative_to(REPO.resolve()),
            'Trainer imported from wrong source tree')
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.set_num_threads(min(4, int(os.environ.get('SLURM_CPUS_PER_TASK', '4'))))
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1,
            'Exactly one visible CUDA device required')
    report.update(torch_version=torch.__version__, cuda_version=torch.version.cuda,
                  gpu=torch.cuda.get_device_name(0), initialization='fresh scratch, no pretrained weights',
                  deterministic_initialization=True, deterministic_augmentation=False,
                  trainer_source=str(inspect.getfile(nnUNetTrainer)))
    transient_plans = copy.deepcopy(plans)
    transient_plans['continue_training'] = False  # Required by pinned fork's MetaLogger.
    trainer = None
    try:
        trainer = nnUNetTrainer(transient_plans, CONFIG, fold, dataset, device=torch.device('cuda', 0))
        require(Path(trainer.output_folder).resolve() == output, 'Unexpected output path')
        report['output_folder'] = str(output)
        require((trainer.num_epochs, trainer.num_iterations_per_epoch, trainer.num_val_iterations_per_epoch)
                == (EPOCHS, TRAIN_BATCHES, MONITOR_BATCHES), 'Unexpected trainer schedule')
        require(trainer.current_epoch == 0 and trainer.initial_lr == .01
                and trainer.weight_decay == 3e-5, 'Unexpected fresh trainer defaults')
        trainer.save_every = 50
        install_atomic_checkpoints(trainer)
        trainer.initialize()
        require(type(trainer.network) is PlainConvUNet, 'Network is not standard PlainConvUNet')
        require(trainer.label_manager.num_segmentation_heads == 8
                and not trainer.label_manager.has_regions, 'Require eight softmax segmentation heads')
        require(trainer.batch_size == binding['batch_size'] and trainer.enable_deep_supervision,
                'Batch size or deep supervision differs from plan')
        require(trainer.grad_scaler is not None and not trainer._do_i_compile(), 'Expected AMP without compile')
        require(all(p.requires_grad for p in trainer.network.parameters()), 'Frozen network parameter found')
        require(isinstance(trainer.optimizer, torch.optim.SGD), 'Expected SGD')
        for group in trainer.optimizer.param_groups:
            require(group['lr'] == .01 and group['momentum'] == .99 and group['nesterov']
                    and group['weight_decay'] == 3e-5, 'Unexpected optimizer configuration')
        train_keys, val_keys = trainer.do_split()
        require(list(train_keys) == splits[fold]['train'] and list(val_keys) == splits[fold]['val'],
                'Trainer did not consume the explicit arm split')
        require(trainer.dataset_class is nnUNetDatasetBlosc2,
                'Shared cache must use b2nd: its unpack_dataset is a no-op (no cache writes)')
        cached_ids = trainer.dataset_class.get_identifiers(trainer.preprocessed_dataset_folder)
        require(set(cached_ids) == set(real) | set(synthetic),
                'Preprocessed cache must contain exactly real+synthetic IDs, no test IDs')
        for case in cached_ids:
            for suffix in ('.b2nd', '_seg.b2nd', '.pkl'):
                path = Path(trainer.preprocessed_dataset_folder) / (case + suffix)
                require(path.is_file() and path.stat().st_size > 0, 'Missing/empty cached file: ' + str(path))
        initial = weights_sha(trainer.network)
        report['initial_weights_sha256'] = initial
        report['parameters'] = sum(p.numel() for p in trainer.network.parameters())
        initial_record = dict(schema=SCHEMA, arm=args.arm, mode=args.mode, binding=binding,
                              initial_weights_sha256=initial, parameters=report['parameters'])
        atomic_json(root / ('INIT_' + args.arm + '_' + args.mode + '.json'), initial_record)
        if args.mode == 'smoke':
            other_arm = 'B' if args.arm == 'A' else 'A'
            other_path = root / ('INIT_' + other_arm + '_smoke.json')
            if other_path.exists():
                other = read_json(other_path)
                require(other['binding'] == binding and other['initial_weights_sha256'] == initial,
                        'Other arm smoke initialization/binding differs')
        else:
            require(initial == smokes[0]['initial_weights_sha256'], 'Full-run initialization differs from smoke')
        print(json.dumps(initial_record, sort_keys=True), flush=True)
        if args.mode == 'smoke':
            trainer.disable_checkpointing = True
            trainer.on_train_start()
            optimizer_steps = []
            losses, timings = [], []
            handle = trainer.optimizer.register_step_post_hook(lambda *_: optimizer_steps.append(1))
            try:
                trainer.network.train()
                for _ in range(2):
                    batch = next(trainer.dataloader_train)
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    losses.append(float(trainer.train_step(batch)['loss']))
                    torch.cuda.synchronize()
                    timings.append(time.perf_counter() - start)
            finally:
                handle.remove()
            require(len(optimizer_steps) == 2, 'AMP skipped an optimizer update in smoke')
            trainer.network.eval()
            with torch.no_grad():
                for _ in range(2):
                    losses.append(float(trainer.validation_step(next(trainer.dataloader_val))['loss']))
            require(all(math.isfinite(loss) for loss in losses)
                    and all(bool(torch.isfinite(p).all().item()) for p in trainer.network.parameters()),
                    'Nonfinite smoke loss or network parameter')
            report.update(train_steps=2, validation_steps=2, optimizer_steps=2, finite=True,
                          losses=losses, train_step_seconds=timings, epochs_completed=0,
                          peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                          peak_reserved_bytes=torch.cuda.max_memory_reserved())
        else:
            trainer.run_training()
            report['epochs_completed'] = trainer.current_epoch
            require(trainer.current_epoch == EPOCHS, 'Training ended before 1000 completed epochs')
            final = output / 'checkpoint_final.pth'
            require(final.is_file() and final.stat().st_size > 0, 'Final checkpoint missing or empty')
            require(zipfile.is_zipfile(final), 'Final checkpoint is not a torch ZIP archive')
            with zipfile.ZipFile(final) as archive:
                require(archive.testzip() is None, 'Final checkpoint ZIP checksum failed')
            require(all(bool(torch.isfinite(p).all().item()) for p in trainer.network.parameters()),
                    'Nonfinite final network parameter')
            report['checkpoint_final'] = dict(path=str(final), bytes=final.stat().st_size,
                                              sha256=sha_file(final), selection='fixed final epoch 1000')
    finally:
        cleanup_errors = []
        if trainer is not None:
            report['epochs_completed'] = trainer.current_epoch
            for name in ('dataloader_train', 'dataloader_val'):
                loader = getattr(trainer, name, None)
                if hasattr(loader, '_finish'):
                    try:
                        loader._finish()
                    except Exception as error:
                        cleanup_errors.append(name + ': ' + repr(error))
        if cleanup_errors:
            report['cleanup_errors'] = cleanup_errors
            if sys.exc_info()[0] is None:
                raise RuntimeError('Dataloader cleanup failed: ' + '; '.join(cleanup_errors))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, help='Shared experiment root with MANIFEST.json/plans.json/dataset.json')
    parser.add_argument('--arm', required=True, choices=('A', 'B'))
    parser.add_argument('--mode', required=True, choices=('smoke', 'train'))
    parser.add_argument('--cache', required=True, help='Local nnUNet_preprocessed root')
    parser.add_argument('--results', required=True, help='Fresh result root or unused arm fold; separate smoke/train roots')
    args = parser.parse_args()
    for name in ('root', 'cache', 'results'):
        require(Path(getattr(args, name)).is_absolute(), '--' + name + ' must be absolute')
    root = Path(args.root)
    require(root.is_dir(), 'Shared experiment root does not exist')
    receipt = root / ('RECEIPT_' + args.arm + '_' + args.mode + '.json')
    initial = root / ('INIT_' + args.arm + '_' + args.mode + '.json')
    require(not receipt.exists() and not initial.exists(),
            'Existing receipt/initialization artifact: refuse accidental rerun; use a fresh experiment root')
    # O_EXCL lock is an ownership marker, deliberately kept after completion/failure.
    lock = root / ('RUN_' + args.arm + '_' + args.mode + '.lock')
    with lock.open('x', encoding='utf-8') as stream:
        stream.write(json.dumps(dict(pid=os.getpid(), job_id=os.environ.get('SLURM_JOB_ID'))))
    started = time.time()
    report = dict(schema=SCHEMA, status='RUNNING', arm=args.arm, mode=args.mode,
                  fold={'A': 0, 'B': 1}[args.arm], seed=SEED,
                  job_id=os.environ.get('SLURM_JOB_ID'), node=os.environ.get('SLURMD_NODENAME'),
                  started_unix=started, epochs_completed=0)
    atomic_json(receipt, report)
    try:
        run(args, report)
        report['status'] = 'PASS'
    except BaseException as error:
        report.update(status='FAIL', error=repr(error), traceback=traceback.format_exc())
        raise
    finally:
        report.update(finished_unix=time.time(), elapsed_seconds=time.time() - started)
        atomic_json(receipt, report)
        print(json.dumps(report, sort_keys=True, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
