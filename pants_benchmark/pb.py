#!/usr/bin/env python3
"""pants_benchmark job helper: every path, environment and Slurm setting comes from configs/site.yaml (never from this repo).

Where the settings come from
  slurm.*               configs/site.yaml: account, qos, partition_cpu, partition_gpu, gpu_gres, extra_directives
  dataset and outputs   each key is resolved as: configs/site.yaml `benchmark.<key>`  >  environment variable  >
                        pants_benchmark/configs/discovery.yaml (the dataset paths used so far on the Discovery cluster)
    npz_dir     PANTS_NPZ_DIR     npz cache: <ID>.npz, <ID>_gt.npz (and list/label_names.yaml when present)
    train_csv   PANTS_TRAIN_CSV   CSV listing the official training ids (column "BDMAP ID")
    test_csv    PANTS_TEST_CSV    CSV listing the official test ids
    work        PB_WORK_ROOT      output root of everything this folder writes; default <roots.work_root>/pants_benchmark
    gpu_time    -                 wall time of one GPU training job (default 48:00:00); training resumes from its checkpoint
    segments    -                 how many chained training jobs to submit per model (default 4)
  environments          `benchmark.envs.<name>` in site.yaml = a shell line that activates it. Without that entry the
                        environment created by envs/<name>.sh at its default place, <work>/envs/pb_<name>, is used.
                        Names: base, nnunet, unetpp, mednext.

commands
  pb.py vars [ENV]                      print the `export ...` lines (and the activation line of ENV) used inside jobs
  pb.py submit --name N --env ENV [--gpu] [--cpus 8] [--mem 32G] [--time 02:00:00] [--array 0-7] [--after ID[:ID]]
               [--afterany ID] [--dry] -- COMMAND ...
        writes <work>/slurm/<N>.sbatch and submits it; prints the job id only (for chaining). --dry prints the script.
        The job runs `cd <repo>`, exports the PB_* variables, activates ENV, then runs COMMAND with bash -euo pipefail.
  pb.py check                           verify that the configured paths exist and print what is missing
  pb.py get KEY [DEFAULT]               print the resolved value of KEY (npz_dir, train_csv, test_csv, work, gpu_time, segments);
                                        `pb.py get env_prefix NAME` prints the default location of environment NAME
Every PB_* variable set in the submitting shell (options such as PB_DATASET_ID, PB_LIMIT, PB_V1_UNPACK) is written into
the job script. Exported in every job: PB_REPO, PB_ROOT (= <repo>/pants_benchmark), PB_WORK, PB_NPZ_DIR, PB_TRAIN_CSV, PB_TEST_CSV,
PB_NIFTI (= <work>/nifti), PB_REPORTS (= <work>/reports), PB_THIRD (= <repo>/pants_benchmark/third_party).
"""
import argparse, os, shlex, subprocess, sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
ROOT = REPO / 'pants_benchmark'


# PB_* variables of the submitting shell are options of the stage scripts (PB_DATASET_ID, PB_LIMIT, PB_SMOKE_*, PB_PARTS,
# PB_V1_UNPACK, PB_MEDNEXT_*, ...): render() writes them into the job script. These are not options / are set by pb.py:
NOT_OPTIONS = {'PB_PYTHON', 'PB_SBATCH', 'PB_AFTER', 'PB_WORK_ROOT', 'PB_PRE_CPUS', 'PB_PRE_MEM', 'PB_TRAIN_CPUS', 'PB_TRAIN_MEM',
               'PB_GPU_TIME', 'PB_SEGMENTS', 'PB_TORCH_INDEX', 'PB_INSPECT_N'}
RESERVED = {'PB_REPO', 'PB_ROOT', 'PB_WORK', 'PB_NPZ_DIR', 'PB_TRAIN_CSV', 'PB_TEST_CSV', 'PB_NIFTI', 'PB_REPORTS', 'PB_THIRD', 'PB_CPUS'}
ENV_VARS = {'npz_dir': 'PANTS_NPZ_DIR', 'train_csv': 'PANTS_TRAIN_CSV', 'test_csv': 'PANTS_TEST_CSV', 'work': 'PB_WORK_ROOT'}
_BENCH = None


def cfg():
    import yaml
    p = Path(os.environ.get('FIELDCA_SITE') or REPO / 'configs' / 'site.yaml')
    if not p.exists():
        sys.exit('site config %s not found: copy configs/site.example.yaml to configs/site.yaml and fill in `slurm:` '
                 'and `roots.work_root` (the dataset paths have defaults, see pants_benchmark/configs/discovery.yaml)' % p)
    return yaml.safe_load(p.read_text()) or {}


def bench(c=None):
    """Resolved settings: site.yaml benchmark.* > environment variables > configs/discovery.yaml."""
    global _BENCH
    if _BENCH is not None and c is None: return _BENCH
    import yaml
    c = c or cfg()
    b = dict(yaml.safe_load((ROOT / 'configs' / 'discovery.yaml').read_text()) or {})
    for k, e in ENV_VARS.items():
        if os.environ.get(e): b[k] = os.environ[e]
    b.update({k: v for k, v in (c.get('benchmark') or {}).items() if v not in (None, '', {})})
    if not b.get('work'):
        wr = (c.get('roots') or {}).get('work_root')
        if not wr: sys.exit('no output root: set benchmark.work or roots.work_root in site.yaml, or PB_WORK_ROOT')
        b['work'] = str(Path(wr) / 'pants_benchmark')
    for k in ('npz_dir', 'train_csv', 'test_csv'):
        if not b.get(k): sys.exit('%s is not set (site.yaml benchmark.%s, $%s or configs/discovery.yaml)' % (k, k, ENV_VARS[k]))
    _BENCH = b
    return b


def env_prefix(env, c=None):
    return Path(bench(c)['work']) / 'envs' / ('pb_' + env)


def exports(c=None):
    b = bench(c); w = Path(b['work'])
    v = dict(PB_REPO=REPO, PB_ROOT=ROOT, PB_WORK=w, PB_NPZ_DIR=b['npz_dir'], PB_TRAIN_CSV=b['train_csv'], PB_TEST_CSV=b['test_csv'],
             PB_NIFTI=w / 'nifti', PB_REPORTS=w / 'reports', PB_THIRD=ROOT / 'third_party')
    return ['export %s=%s' % (k, shlex.quote(str(x))) for k, x in v.items()]


def activation(env, c=None):
    line = (bench(c).get('envs') or {}).get(env)
    if line: return line
    pre = env_prefix(env, c)
    if (pre / 'bin' / 'python').exists():
        return 'export PATH=%s:$PATH' % shlex.quote(str(pre / 'bin'))
    sys.exit('environment `%s` not found: run `bash pants_benchmark/envs/%s.sh` (creates %s) or set benchmark.envs.%s in site.yaml'
             % (env, env, pre, env))


def render(name, cmd, env, gpu=False, cpus=8, mem='32G', time='02:00:00', array=None, after=None, afterany=None):
    c = cfg(); s = c.get('slurm') or {}; w = Path(bench(c)['work'])
    logs = w / 'logs'; logs.mkdir(parents=True, exist_ok=True)
    part = s.get('partition_gpu' if gpu else 'partition_cpu') or s.get('partition_gpu')
    h = ['#!/bin/bash', '#SBATCH --job-name=%s' % name]
    if part: h.append('#SBATCH --partition=%s' % part)
    if s.get('account'): h.append('#SBATCH --account=%s' % s['account'])
    if s.get('qos'): h.append('#SBATCH --qos=%s' % s['qos'])
    h += ['#SBATCH --cpus-per-task=%d' % cpus, '#SBATCH --mem=%s' % mem, '#SBATCH --time=%s' % time,
          '#SBATCH --output=%s' % (logs / ('%s_%s.out' % (name, '%A_%a' if array else '%j')))]
    if gpu: h.append('#SBATCH --gres=%s' % (s.get('gpu_gres') or 'gpu:1'))
    h += ['#SBATCH %s' % x for x in (s.get('extra_directives') or [])]
    if array: h.append('#SBATCH --array=%s' % array)
    dep = []
    if after: dep.append('afterok:%s' % after)
    if afterany: dep.append('afterany:%s' % afterany)
    if dep: h.append('#SBATCH --dependency=%s' % ','.join(dep))
    if after: h.append('#SBATCH --kill-on-invalid-dep=yes')
    opts = ['export %s=%s' % (k, shlex.quote(v)) for k, v in sorted(os.environ.items())
            if k.startswith('PB_') and k not in NOT_OPTIONS and k not in RESERVED]
    body = ['set -eo pipefail', 'cd %s' % shlex.quote(str(REPO))] + exports(c) + opts + [activation(env, c), 'set -u',
            'export OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PB_CPUS=%d' % cpus,
            'echo "[pb] job $SLURM_JOB_ID %s on $(hostname) at $(date -Is)"' % name, cmd,
            'echo "[pb] done %s at $(date -Is)"' % name]
    return '\n'.join(h + body) + '\n'


def main():
    argv = sys.argv[1:]
    if not argv or argv[0] in ('-h', '--help'): sys.exit(__doc__)
    if argv[0] == 'vars':
        print('\n'.join(exports() + ([activation(argv[1])] if len(argv) > 1 else []))); return
    if argv[0] == 'get':
        print(env_prefix(argv[2]) if argv[1] == 'env_prefix' else bench().get(argv[1], argv[2] if len(argv) > 2 else '')); return
    if argv[0] == 'check':
        b = bench(); bad = 0
        for k in ('npz_dir', 'train_csv', 'test_csv'):
            ok = Path(b[k]).exists(); bad += not ok; print('%-10s %s %s' % (k, 'ok     ' if ok else 'MISSING', b[k]))
        Path(b['work']).mkdir(parents=True, exist_ok=True); print('work       ok      %s' % b['work'])
        print('gpu_time   %s   segments %s' % (b.get('gpu_time', '48:00:00'), b.get('segments', 4)))
        for e in ('base', 'nnunet', 'unetpp', 'mednext'):
            line = (b.get('envs') or {}).get(e); pre = env_prefix(e)
            state = 'site.yaml' if line else ('found   ' if (pre / 'bin' / 'python').exists() else 'MISSING ')
            print('env %-8s %s %s' % (e, state, line or pre))
        third = sorted(p.name for p in (ROOT / 'third_party').iterdir() if p.is_dir() and any(p.iterdir())) if (ROOT / 'third_party').exists() else []
        print('third_party checked out: %s' % (', '.join(third) or 'NONE (run bash pants_benchmark/setup/fetch_code.sh)'))
        s_ = cfg().get('slurm') or {}
        print('slurm      account=%s qos=%s cpu=%s gpu=%s gres=%s' % tuple(s_.get(k) or '-' for k in ('account', 'qos', 'partition_cpu', 'partition_gpu', 'gpu_gres')))
        sys.exit(1 if bad else 0)
    if argv[0] != 'submit' or '--' not in argv: sys.exit(__doc__)
    i = argv.index('--')
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', required=True); ap.add_argument('--env', required=True); ap.add_argument('--gpu', action='store_true')
    ap.add_argument('--cpus', type=int, default=8); ap.add_argument('--mem', default='32G'); ap.add_argument('--time', default='02:00:00')
    ap.add_argument('--array', default=None); ap.add_argument('--after', default=None); ap.add_argument('--afterany', default=None)
    ap.add_argument('--dry', action='store_true')
    a = ap.parse_args(argv[1:i])
    txt = render(a.name, ' '.join(argv[i + 1:]), a.env, a.gpu, a.cpus, a.mem, a.time, a.array, a.after, a.afterany)
    if a.dry:
        print(txt); return
    f = Path(bench()['work']) / 'slurm' / (a.name + '.sbatch'); f.parent.mkdir(parents=True, exist_ok=True)
    f.write_bytes(txt.encode())
    sb = shlex.split(os.environ.get('PB_SBATCH', 'sbatch'))                 # PB_SBATCH: another submit command (tests)
    print(subprocess.check_output(sb + ['--parsable', str(f)], text=True).strip().split(';')[0])


if __name__ == '__main__':
    main()
