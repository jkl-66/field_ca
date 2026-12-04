"""Write (and optionally submit) a Slurm batch script whose header comes from configs/site.yaml (slurm.*), so no account,
partition or path is ever hard-coded in the repo.
usage: sbatch.py --name NAME [--gpu] [--cpus 16] [--mem 80G] [--time 01:00:00] [--array 0-7] [--after ID[:ID]] [--submit] -- COMMAND ...
  COMMAND may use {py} (site python) and {repo} (repo root); the script is written to <work_root>/slurm/<NAME>.sbatch and
  logs go to <work_root>/logs/<NAME>_%j.out (array: %A_%a). Without --submit the script is only written and printed.
  The site QOS job limit (slurm.max_jobs) is the user's responsibility; this helper never cancels anything."""
import argparse, shlex, subprocess, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fieldca import site  # noqa: E402


def render(name, cmd, gpu=False, cpus=16, mem='80G', time='01:00:00', array=None, after=None, logs=None):
    s = site.slurm()
    logs = Path(logs) if logs else site.work('logs'); logs.mkdir(parents=True, exist_ok=True)
    part = s.get('partition_gpu' if gpu else 'partition_cpu') or s.get('partition_gpu')
    tag = '%A_%a' if array else '%j'
    h = ['#!/bin/bash', '#SBATCH --job-name=%s' % name, '#SBATCH --partition=%s' % part]
    if s.get('account'): h.append('#SBATCH --account=%s' % s['account'])
    if s.get('qos'): h.append('#SBATCH --qos=%s' % s['qos'])
    h += ['#SBATCH --cpus-per-task=%d' % cpus, '#SBATCH --mem=%s' % mem, '#SBATCH --time=%s' % time,
          '#SBATCH --output=%s' % (logs / ('%s_%s.out' % (name, tag)))]
    if gpu: h.append('#SBATCH --gres=%s' % (s.get('gpu_gres') or 'gpu:1'))
    if s.get('extra_directives'): h += ['#SBATCH %s' % x for x in s['extra_directives']]
    if array: h.append('#SBATCH --array=%s%s' % (array, ('%%%d' % int(s['array_max'])) if s.get('array_max') and '%' not in array else ''))
    if after: h += ['#SBATCH --dependency=afterok:%s' % after, '#SBATCH --kill-on-invalid-dep=yes']   # failed upstream -> cancelled
    prof = (site.cfg().get('generator') or {}).get('profile')
    h += ([site.cfg()['env_activate']] if site.cfg().get('env_activate') else []) + ['set -euo pipefail'] + [
          'export OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 FIELDCA_SITE=%s%s' % (shlex.quote(str(site.config_path())),
          (' FIELDCA_PROFILE=%s' % shlex.quote(str(prof))) if prof else ''),
          'cd %s' % shlex.quote(str(site.repo())),
          cmd.format(py=shlex.quote(site.python()), repo=shlex.quote(str(site.repo())))]
    return '\n'.join(h) + '\n'


if __name__ == '__main__':
    argv = sys.argv[1:]
    if '--' not in argv:
        sys.exit(__doc__)
    i = argv.index('--')
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', required=True); ap.add_argument('--gpu', action='store_true')
    ap.add_argument('--cpus', type=int, default=16); ap.add_argument('--mem', default='80G')
    ap.add_argument('--time', default='01:00:00'); ap.add_argument('--array', default=None); ap.add_argument('--after', default=None)
    ap.add_argument('--submit', action='store_true')
    a = ap.parse_args(argv[:i])
    txt = render(a.name, ' '.join(argv[i + 1:]), a.gpu, a.cpus, a.mem, a.time, a.array, a.after)
    f = site.work('slurm', a.name + '.sbatch'); f.parent.mkdir(parents=True, exist_ok=True); f.write_text(txt)
    if a.submit:
        print(subprocess.check_output(['sbatch', '--parsable', str(f)], text=True).strip())   # job id only (for chaining)
    else:
        print(txt)
