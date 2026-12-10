#!/usr/bin/env python3
"""pants_benchmark job helper: every path, environment and Slurm setting comes from configs/site.yaml (never from this repo).

site.yaml keys used (see configs/site.example.yaml, sections `slurm:` and `benchmark:`):
  slurm.account, slurm.qos, slurm.partition_cpu, slurm.partition_gpu, slurm.gpu_gres, slurm.extra_directives
  benchmark.npz_dir     npz cache: <ID>.npz, <ID>_gt.npz (and list/label_names.yaml when present)
  benchmark.train_csv   CSV listing the official training ids (column "BDMAP ID")
  benchmark.test_csv    CSV listing the official test ids
  benchmark.work        output root for everything this folder writes (needs a lot of space, see README section 3)
  benchmark.envs        {name: "shell line that activates that environment"}; names used so far: base, nnunet, unetpp, mednext (see envs/)
  benchmark.gpu_time    wall time of one GPU training job (default 48:00:00); training resumes from its checkpoint
  benchmark.segments    how many chained training jobs to submit per model (default 4)

commands
  pb.py vars [ENV]                      print the `export ...` lines (and the activation line of ENV) used inside jobs
  pb.py submit --name N --env ENV [--gpu] [--cpus 8] [--mem 32G] [--time 02:00:00] [--array 0-7] [--after ID[:ID]]
               [--afterany ID] [--dry] -- COMMAND ...
        writes <work>/slurm/<N>.sbatch and submits it; prints the job id only (for chaining). --dry prints the script.
        The job runs `cd <repo>`, exports the PB_* variables, activates ENV, then runs COMMAND with bash -euo pipefail.
  pb.py check                           verify that the configured paths exist and print what is missing
  pb.py get KEY DEFAULT                 print benchmark.KEY from site.yaml (or DEFAULT)
Exported in every job: PB_REPO, PB_ROOT (= <repo>/pants_benchmark), PB_WORK, PB_NPZ_DIR, PB_TRAIN_CSV, PB_TEST_CSV,
PB_NIFTI (= <work>/nifti), PB_REPORTS (= <work>/reports), PB_THIRD (= <repo>/pants_benchmark/third_party).
"""
import argparse, os, shlex, subprocess, sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
ROOT = REPO / 'pants_benchmark'


def cfg():
    import yaml
    p = Path(os.environ.get('FIELDCA_SITE') or REPO / 'configs' / 'site.yaml')
    if not p.exists():
        sys.exit('site config %s not found: copy configs/site.example.yaml to configs/site.yaml and fill in `benchmark:`' % p)
    c = yaml.safe_load(p.read_text()) or {}
    if not c.get('benchmark'):
        sys.exit('%s has no `benchmark:` section (see configs/site.example.yaml)' % p)
    return c


def bench(c=None):
    b = (c or cfg())['benchmark']
    for k in ('npz_dir', 'train_csv', 'test_csv', 'work'):
        if not b.get(k): sys.exit('benchmark.%s missing in site.yaml' % k)
    return b


def exports(c=None):
    b = bench(c); w = Path(b['work'])
    v = dict(PB_REPO=REPO, PB_ROOT=ROOT, PB_WORK=w, PB_NPZ_DIR=b['npz_dir'], PB_TRAIN_CSV=b['train_csv'], PB_TEST_CSV=b['test_csv'],
             PB_NIFTI=w / 'nifti', PB_REPORTS=w / 'reports', PB_THIRD=ROOT / 'third_party')
    return ['export %s=%s' % (k, shlex.quote(str(x))) for k, x in v.items()]


def activation(env, c=None):
    envs = bench(c).get('envs') or {}
    if env not in envs or not envs[env]:
        sys.exit('benchmark.envs.%s missing in site.yaml (create the environment with pants_benchmark/envs/%s.sh first)' % (env, env))
    return envs[env]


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
    body = ['set -eo pipefail', 'cd %s' % shlex.quote(str(REPO))] + exports(c) + [activation(env, c), 'set -u',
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
        print(bench().get(argv[1], argv[2] if len(argv) > 2 else '')); return
    if argv[0] == 'check':
        b = bench(); bad = 0
        for k in ('npz_dir', 'train_csv', 'test_csv'):
            ok = Path(b[k]).exists(); bad += not ok; print('%-10s %s %s' % (k, 'ok     ' if ok else 'MISSING', b[k]))
        Path(b['work']).mkdir(parents=True, exist_ok=True); print('work       ok      %s' % b['work'])
        for e in ('base', 'nnunet', 'unetpp', 'mednext'):
            print('env %-8s %s' % (e, 'configured' if (b.get('envs') or {}).get(e) else 'not configured'))
        third = sorted(p.name for p in (ROOT / 'third_party').iterdir() if p.is_dir() and any(p.iterdir())) if (ROOT / 'third_party').exists() else []
        print('third_party checked out: %s' % (', '.join(third) or 'NONE (run pants_benchmark/setup/fetch_code.sh)'))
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
    print(subprocess.check_output(['sbatch', '--parsable', str(f)], text=True).strip().split(';')[0])


if __name__ == '__main__':
    main()
