"""One 4-GPU job: preprocess the v5 root once on node-local disk, then four fine-tunes from baseline A in parallel.
  C0  arm A (real 872), uniform sampling                         -> control for 'more training'
  C1  arm A (real 872), real tiny + bright train cases up-weighted -> control for 'emphasis on hard real cases'
  S1a arm B (real 872 + synth_v5), uniform sampling, seed 1
  S1b arm B (real 872 + synth_v5), uniform sampling, seed 2
usage: launch_ft.py ROOT_NAME EPOCHS LR TAGS(comma, e.g. C0,C1)  -- one GPU per tag"""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from fieldca import site as _site
R8 = _site.inp('ft_root')
HERE = Path(__file__).resolve().parent
PY = _site.python()
G5 = _site.inp('weights_dir')
A_CK = _site.inp('basea_results') / 'Dataset875_PanVascAB/nnUNetTrainer__nnUNetPlans__3d_fullres/fold_0/checkpoint_final.pth'
ROOT = EPOCHS = LR = RUNS = TAGS = None     # set by configure() from the command line
SPEC = {'C0': ('A', 1, None, []), 'C1': ('A', 1, str(G5 / 'C1_WEIGHTS.json'), []), 'S1a': ('B', 1, None, []),
        'S1b': ('B', 2, None, []), 'C0b': ('A', 2, None, []), 'C2': ('A', 1, None, ['--tumour_focus']),
        'C3': ('A', 1, None, ['--tumour_ce_weight', '3']), 'S2': ('B', 1, None, ['--tumour_focus']),
        'S3': ('B', 1, None, ['--tumour_ce_weight', '3']),
        'S5a': ('B', 1, None, []), 'S5b': ('B', 2, None, []), 'S5c': ('B', 1, None, ['--tumour_ce_weight', '3']),
        'S1b2': ('B', 2, None, []), 'S5a2': ('B', 1, None, []), 'S5b2': ('B', 2, None, []),
        'S5c2': ('B', 1, None, ['--tumour_ce_weight', '3']),
        'S6a': ('B', 1, None, ['--final_only']), 'S6b': ('B', 2, None, ['--final_only']),
        'S7a': ('B', 1, str(G5 / 'V5_TINY_W3.json'), ['--final_only']), 'S7b': ('B', 2, str(G5 / 'V5_TINY_W3.json'), ['--final_only']),
        'S8a': ('B', 1, None, ['--final_only']), 'S8b': ('B', 2, None, ['--final_only']),
        'C6': ('B', 1, None, ['--final_only'])}   # C6: real872 + synth_v8 encasement (GEN_V8_20261128)


def configure(root_name, epochs, lr, tags):
    global ROOT, EPOCHS, LR, RUNS, TAGS
    ROOT = R8 / root_name
    EPOCHS, LR = int(epochs), float(lr)
    RUNS = [(tag,) + SPEC[tag] for tag in tags.split(',')]
    TAGS = tags.replace(',', '_')


def status(v):
    (ROOT / ('FT_EXECUTION_%s.json' % TAGS)).write_text(json.dumps(v, indent=2, sort_keys=True))


def main():
    job = os.environ['SLURM_JOB_ID']
    gpus = os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',')
    assert len(gpus) == len(RUNS), (gpus, RUNS)
    with (ROOT / ('FT_GPU_ONCE_%s.lock' % TAGS)).open('x') as h:
        h.write(job)
    local = Path('/tmp') / ('jhu_ca_ftv5_' + job)
    st0 = None
    local.mkdir()
    assert shutil.disk_usage(local).free >= 80 * 1024 ** 3   # cache of 1083 cases is ~39 GB
    st = dict(status='RUNNING', job=job, node=os.environ.get('SLURMD_NODENAME'), started=time.time(), epochs=EPOCHS, lr=LR)
    status(st)
    try:
        with (ROOT / ('FT_PREPROCESS_%s.log' % TAGS)).open('x') as log:
            rc = subprocess.call([str(PY), '-B', '-u', str(HERE / 'prepare_panvasc.py'), '--mode', 'preprocess', '--root', str(ROOT),
                                  '--local', str(local), '--workers', '16', '--min-free-gb', '80'], stdout=log, stderr=subprocess.STDOUT)
        assert rc == 0, 'preprocess failed'
        st['ready'] = json.loads((local / 'READY.json').read_text())
        status(st)
        cache = local / 'nnUNet_preprocessed'
        # smoke: 1 epoch of arm B (synthetic split) before committing four GPUs for the full schedule
        sm = local / 'smoke' / 'results_B'   # node-local: smoke checkpoints never touch the shared-filesystem quota
        sm.mkdir(parents=True, exist_ok=False)
        with (R8 / ('FTV5_SMOKE_%s_%s.log' % (job, TAGS))).open('x') as log:
            rc = subprocess.call([str(PY), '-B', '-u', str(HERE / 'train_ft.py'), '--root', str(ROOT), '--cache', str(cache),
                                  '--results', str(sm), '--arm', 'B', '--init', str(A_CK), '--epochs', '1', '--lr', str(LR),
                                  '--seed', '1', '--tag', 'SMOKE', '--weights', str(G5 / 'C1_WEIGHTS.json'),
                                  '--tumour_focus', '--tumour_ce_weight', '3'],
                                 stdout=log, stderr=subprocess.STDOUT,
                                 env=dict(os.environ, CUDA_VISIBLE_DEVICES=gpus[0], nnUNet_n_proc_DA='5', OMP_NUM_THREADS='2'))
        smoke = json.loads((sm / 'FT_RECEIPT_SMOKE.json').read_text())
        assert rc == 0 and smoke['status'] == 'PASS', 'smoke failed'
        st['smoke'] = {k: smoke.get(k) for k in ('status', 'init', 'n_train', 'weighted_sampling', 'epochs_completed')}
        status(st)
        procs = []
        for (tag, arm, seed, w, extra), gpu in zip(RUNS, gpus):
            res = R8 / ('FTV5_' + tag) / ('results_' + arm)
            res.mkdir(parents=True, exist_ok=False)
            cmd = [str(PY), '-B', '-u', str(HERE / 'train_ft.py'), '--root', str(ROOT), '--cache', str(cache), '--results', str(res),
                   '--arm', arm, '--init', str(A_CK), '--epochs', str(EPOCHS), '--lr', str(LR), '--seed', str(seed), '--tag', tag]
            if w:
                cmd += ['--weights', w]
            cmd += extra
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, nnUNet_n_proc_DA='5', OMP_NUM_THREADS='2')
            log = (R8 / ('FTV5_' + tag) / 'train.log').open('x')
            procs.append((tag, subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env), log))
            time.sleep(20)
        rcs = {}
        for tag, p, log in procs:
            rcs[tag] = p.wait()
            log.close()
        st.update(status='COMPLETE' if not any(rcs.values()) else 'PARTIAL', rcs=rcs, finished=time.time())
        status(st)
        if any(rcs.values()):
            sys.exit('training failed: %s' % rcs)   # make dependent inference jobs fail cleanly
    except BaseException as e:
        st.update(status='FAILED', error=repr(e), finished=time.time())
        status(st)
        raise
    finally:
        shutil.rmtree(local, ignore_errors=True)   # node-local preprocessing cache of this job only


if __name__ == '__main__':
    configure(*sys.argv[1:5])
    main()
