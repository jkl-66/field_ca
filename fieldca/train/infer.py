"""Inference with the official PanTS model or a fine-tuned copy (fieldca.train.ft_official output), 28-class label maps.
Generalised from the official-model inference used for the OFF baseline: model folder, fold and checkpoint are arguments;
the official trainer name nnUNetTrainer_onlyMirror01_PanCrop only changes training dataloaders, so for inference it resolves
to its parent nnUNetTrainer_onlyMirror01 (network identical). Mirroring TTA as stored in the checkpoint unless --notta.
Inputs are symlinked into node-local scratch (roots.scratch); predictions are written as <case_id>.nii.gz.
usage: python -m fieldca.train.infer MODEL_DIR FOLD SET(test|normal) OUT_DIR SHARD NSHARD [--checkpoint checkpoint_final.pth]
                                     [--notta] [--cpu] [--limit N  (first N cases of the set; smoke only)]"""
import json, os, shutil, sys, time
from pathlib import Path

from fieldca import site as _site


def cases(which):
    key = 'test_set' if which == 'test' else 'normal_set'
    return [(c['case_id'], c['ct']) for c in json.loads(_site.inp(key).read_text())['cases']]


def main():
    model, fold, which, out = Path(sys.argv[1]), sys.argv[2], sys.argv[3], Path(sys.argv[4])
    shard, nshard = int(sys.argv[5]), int(sys.argv[6])
    ckn = sys.argv[sys.argv.index('--checkpoint') + 1] if '--checkpoint' in sys.argv else 'checkpoint_final.pth'
    notta, cpu = '--notta' in sys.argv, '--cpu' in sys.argv
    os.environ.setdefault('nnUNet_compile', 'false')
    for k in ('nnUNet_raw', 'nnUNet_preprocessed', 'nnUNet_results'):
        os.environ.setdefault(k, '/nonexistent')
    import torch
    import nnunetv2.inference.predict_from_raw_data as PR
    from nnunetv2.training.nnUNetTrainer.variants.data_augmentation.nnUNetTrainerNoMirroring import nnUNetTrainer_onlyMirror01
    _orig = PR.recursive_find_trainer_class_by_name
    PR.recursive_find_trainer_class_by_name = lambda n, *a, **k: nnUNetTrainer_onlyMirror01 if n == 'nnUNetTrainer_onlyMirror01_PanCrop' else _orig(n, *a, **k)
    allc = cases(which)
    if '--limit' in sys.argv: allc = allc[:int(sys.argv[sys.argv.index('--limit') + 1])]
    sel = [c for i, c in enumerate(allc) if i % nshard == shard]
    out.mkdir(parents=True, exist_ok=True)
    sel = [c for c in sel if not (out / (c[0] + '.nii.gz')).exists()]
    tmp = _site.root('scratch') / ('fieldca_infer_%s_%d' % (os.environ.get('SLURM_JOB_ID', 'x'), shard))
    (tmp / 'in').mkdir(parents=True, exist_ok=True)
    if cpu: torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK', '16')))
    pred = PR.nnUNetPredictor(tile_step_size=0.5, use_gaussian=True, use_mirroring=not notta, perform_everything_on_device=not cpu,
                              device=torch.device('cpu') if cpu else torch.device('cuda', 0), verbose=False,
                              verbose_preprocessing=False, allow_tqdm=False)
    f = fold if fold == 'all' else int(fold)
    pred.initialize_from_trained_model_folder(str(model), use_folds=(f,), checkpoint_name=ckn)
    rec = []
    try:
        for cid, ct in sel:
            t0 = time.time(); src = tmp / 'in' / (cid + '_0000.nii.gz')
            if not src.exists(): os.symlink(ct, src)
            pred.predict_from_files([[str(src)]], [str(out / cid)], save_probabilities=False, overwrite=False,
                                    num_processes_preprocessing=2, num_processes_segmentation_export=2)
            rec.append(dict(case_id=cid, sec=round(time.time() - t0, 1))); print('PRED', cid, rec[-1]['sec'], flush=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        (out / ('INFER_%s_%d_of_%d.json' % (which, shard, nshard))).write_text(json.dumps(
            dict(model=str(model), fold=fold, checkpoint=ckn, notta=notta, cpu=cpu, done=rec), indent=1))


if __name__ == '__main__':
    main()
