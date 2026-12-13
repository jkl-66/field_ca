#!/usr/bin/env python3
"""Submit one job (or a chain of resuming jobs) without any cluster-specific setting. Standard library only.

Partition, GPU type, account and QOS are found automatically:
  1. the `slurm:` section of <repo>/configs/site.yaml, when that file exists and Slurm accepts it
     (keys partition_cpu, partition_gpu, gpu_gres, account, qos, extra_directives);
  2. otherwise every partition reported by `sinfo`, combined with the user's accounts (`sacctmgr`).
Each candidate is checked with `sbatch --test-only` before it is used, and the requested CPUs, memory and time are reduced
to what its nodes allow. A submission refused only because of a job-count limit is retried until it is accepted.

usage: slurm.py --name N --env ENV_PREFIX --cpus C --mem GB --hours H [--gpu-mem GB] [--afterok ID] [--chain] -- COMMAND
prints the job id.
--chain (training): one job is submitted. When it starts, it queues its own successor (one waiting job, never more). If the training
finishes or fails, the successor is cancelled; only when the job is stopped by the time limit does the successor continue the training.
Markers in $PB_WORK/status: <name>.done, <name>.failed (stops the chain), <name>.links (number of jobs so far, at most MAX_LINKS).
"""
import argparse, math, os, re, shlex, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT.parent
# memory (GB) of GPU models as they appear in Slurm gres names; unknown names are accepted
GPU_GB = [('h200', 141), ('gh200', 96), ('h100', 80), ('h800', 80), ('a100', 40), ('a800', 80), ('l40', 48), ('a40', 48), ('6000', 48),
          ('4090', 24), ('3090', 24), ('a5000', 24), ('a30', 24), ('v100', 16), ('a4000', 16), ('a16', 16), ('p100', 16), ('t4', 16),
          ('2080', 11), ('1080', 11), ('k80', 12)]
SKIP = re.compile(r'debug|interact|express|test|mig|class|jupyter|viz|visual|desktop', re.I)
MAX_HOURS = 72                       # never ask for more than this in one job, even if the partition has no limit
MAX_LINKS = 30                       # a training is never continued more often than this


def run(cmd):
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
    out, err = p.communicate()
    return p.returncode, out, err


def hours(t):
    """Slurm time limit -> hours ('infinite' -> inf)."""
    if t in ('infinite', 'UNLIMITED', 'n/a'): return math.inf
    d = 0
    if '-' in t: d, t = t.split('-'); d = int(d)
    p = [int(x) for x in t.split(':')]
    p = [0] * (3 - len(p)) + p
    return d * 24 + p[0] + p[1] / 60.0


def hms(h):
    m = int(h * 60)
    return '%02d:%02d:00' % (m // 60, m % 60)


def gpu_gb(name):
    if re.search(r'b[23]00|5090|5080|pro[_-]?[456]000|blackwell', name, re.I): return 0     # too new for PyTorch 2.5.1
    for k, gb in GPU_GB:
        if k in name.lower(): return gb
    return None


def partitions():
    rc, out, err = run(['sinfo', '-h', '-o', '%P|%a|%l|%G|%D|%m|%c|%t'])
    if rc: sys.exit('sinfo failed: ' + err)
    P = {}
    for line in out.splitlines():
        name, avail, limit, gres, nodes, mem, cpus, state = [x.strip() for x in line.split('|')]
        name = name.rstrip('*')
        if avail != 'up' or re.match(r'down|drain|fail|maint', state): continue
        num = lambda s: int(re.match(r'\d+', s).group(0))
        p = P.setdefault(name, dict(limit=hours(limit), nodes=0, free=0, mem=0, cpus=0, gpus={}))
        p['nodes'] += num(nodes); p['free'] += num(nodes) * (state.startswith(('idle', 'mix')))
        p['mem'] = max(p['mem'], num(mem) // 1024); p['cpus'] = max(p['cpus'], num(cpus))
        for g in re.findall(r'gpu(?::([A-Za-z][\w.\-]*))?:(\d+)', gres):
            p['gpus'][g[0]] = max(p['gpus'].get(g[0], 0), int(g[1]))
    return P


def site():
    """The flat `slurm:` block of configs/site.yaml (no YAML package needed)."""
    f = REPO / 'configs' / 'site.yaml'; s = {}
    if not f.exists(): return s
    on = False
    for line in f.read_text().splitlines():
        if re.match(r'\S', line): on = line.startswith('slurm:')
        m = on and re.match(r'\s+(\w+):\s*(.*?)\s*(#.*)?$', line)
        if m:
            v = m.group(2).strip()
            s.setdefault(m.group(1), re.findall(r'"([^"]+)"|\'([^\']+)\'', v) if v.startswith('[') else v.strip('"\''))
    s['extra'] = [a or b for a, b in s.get('extra_directives', [])] if isinstance(s.get('extra_directives'), list) else []
    return s


def header(a, c, P, cap):
    """#SBATCH lines of candidate c, with the request reduced to the partition's limits."""
    ps = [P[x] for x in c['part'].split(',') if x in P]
    limit = min([p['limit'] for p in ps] or [MAX_HOURS]); cpus, mem = a.cpus, a.mem
    if ps:
        cpus = min([cpus] + [p['cpus'] for p in ps]); mem = min([mem] + [int(p['mem'] * 0.9) for p in ps])
        if a.gpu_mem:                # default: cap CPUs by one-GPU share; can be disabled for CPU-heavy input pipelines
            if os.environ.get('PB_GPU_CPU_SHARE_CAP', '1') != '0':
                share = min(p['cpus'] // max(list(p['gpus'].values()) or [1]) for p in ps)
                cpus = min(cpus, max(8, share), min(p['cpus'] for p in ps))
            else:
                cpus = min(cpus, min(p['cpus'] for p in ps))
    h = min(limit, cap, MAX_HOURS if a.chain else a.hours)
    L = ['--partition=' + c['part'], '--nodes=1', '--ntasks=1', '--cpus-per-task=%d' % cpus, '--mem=%dG' % mem, '--time=' + hms(h)]
    if c.get('account'): L.append('--account=' + c['account'])
    if c.get('qos'): L.append('--qos=' + c['qos'])
    if a.gpu_mem: L.append('--gres=' + c['gres'])
    return L + c.get('extra', []), h, cpus


def candidates(a, P):
    s = site(); out = []
    sp = s.get('partition_gpu' if a.gpu_mem else 'partition_cpu') or s.get('partition_gpu')
    gt = (a.gpu_type or '').lower()
    if sp and all(x in P for x in sp.split(',')) and (not a.gpu_mem or gt in (s.get('gpu_gres') or '').lower()):
        out.append(dict(part=sp, account=s.get('account'), qos=s.get('qos'), gres=s.get('gpu_gres') or 'gpu:1', extra=s['extra'], src='site.yaml'))
    rc, o, _ = run(['sacctmgr', '-nP', 'show', 'assoc', 'user=' + os.environ.get('USER', ''), 'format=account,qos'])
    acc = [(None, None)]
    for line in (o.splitlines() if rc == 0 else []):
        ac, _, q = line.partition('|')
        acc += [(ac, None)] + [(ac, x) for x in q.split(',') if x]
    parts = []
    for n, p in P.items():
        if SKIP.search(n): continue
        if a.gpu_mem:
            ok = {t: k for t, k in p['gpus'].items() if (gpu_gb(t) is None or gpu_gb(t) >= a.gpu_mem) and (not gt or (t and gt in t.lower()))}
            if not ok: continue
            best = max(ok, key=lambda t: (gpu_gb(t) or 30, ok[t]))
            typed = bool(gt) or len(ok) < len(p['gpus'])    # type requested or mixed partition: name the type, otherwise any GPU of it is fine
            parts.append((-(p['limit'] >= 24), -p['free'], n, ('gpu:%s:1' % best) if typed else 'gpu:1'))
        else:
            parts.append((bool(p['gpus']), -(p['limit'] >= 24), -p['free'], n, None))
    for x in sorted(parts, key=lambda t: tuple(str(v) if isinstance(v, str) else v for v in t[:-1])):
        for ac, q in acc:
            out.append(dict(part=x[-2], account=ac, qos=q, gres=x[-1], extra=s.get('extra', []), src='sinfo'))
    return out


LIMIT = re.compile(r'(Max|limit).*(Submit|Job)|(Submit|Job).*limit', re.I)


def wait(err):
    """After a refusal that mentions limits: wait while the user has jobs in the queue (they count against the limit)."""
    n = len(run(['squeue', '-h', '-r', '-u', os.environ.get('USER', ''), '-o', '%i'])[1].split())
    if not LIMIT.search(err) or not n: return False
    print('the cluster accepts no more jobs at the moment (%d in the queue); trying again every 2 minutes, leave this running' % n, file=sys.stderr, flush=True)
    time.sleep(120); return True


def choose(a, P):
    while True:
        errs = []
        for cap in (MAX_HOURS, 48, 24, 12):            # an account may allow less time than the partition
            for c in candidates(a, P):
                L, h, cpus = header(a, c, P, cap)
                rc, _, err = run(['sbatch', '--test-only'] + L + ['--wrap', 'true'])
                if rc == 0: return L, h, cpus
                errs.append('%s: %s' % (' '.join(L), err.strip().splitlines()[-1] if err.strip() else rc))
        if not wait(' '.join(errs)): break
    sys.exit('no usable %s partition found. Tried:\n  %s' % (('GPU (type %s)' % a.gpu_type if a.gpu_type else 'GPU') if a.gpu_mem else 'CPU', '\n  '.join(dict.fromkeys(errs)) or 'nothing (see sinfo)'))


def submit(path, dep):
    while True:
        rc, out, err = run(['sbatch', '--parsable'] + dep + [str(path)])
        if rc == 0: return out.strip().split(';')[0]
        if not wait(err): sys.exit('sbatch failed: ' + err)


def main():
    i = sys.argv.index('--') if '--' in sys.argv else sys.exit(__doc__)
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', required=True); ap.add_argument('--env', required=True); ap.add_argument('--cpus', type=int, required=True)
    ap.add_argument('--mem', type=int, required=True); ap.add_argument('--hours', type=float, required=True)
    ap.add_argument('--gpu-mem', type=int, default=0); ap.add_argument('--gpu-type', default=''); ap.add_argument('--afterok'); ap.add_argument('--chain', action='store_true')
    a = ap.parse_args(sys.argv[1:i]); cmd = ' '.join(sys.argv[i + 1:])
    W = Path(os.environ['PB_WORK']); (W / 'logs').mkdir(parents=True, exist_ok=True); (W / 'status').mkdir(exist_ok=True)
    L, h, cpus = choose(a, partitions())
    keep = ['PB_ROOT', 'PB_WORK', 'PB_DATA_DIR', 'PB_TRAIN_CSV', 'PB_TEST_CSV', 'PB_NIFTI', 'PB_THIRD', 'PB_WEIGHTS']
    body = ['#!/bin/bash', '#SBATCH --job-name=' + a.name, '#SBATCH --output=%s' % (W / 'logs' / (a.name + '_%j.out'))]
    body += ['#SBATCH ' + x for x in L] + ['set -eo pipefail', 'unset PYTHONPATH PYTHONHOME LD_LIBRARY_PATH']
    body += ['export %s=%s' % (k, shlex.quote(os.environ[k])) for k in keep]
    body += ['export PB_CPUS=%d PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONUTF8=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1' % cpus,
             'export PATH=%s:$PATH' % shlex.quote(a.env + '/bin'), 'cd ' + shlex.quote(str(REPO)), 'ulimit -n 65535 2>/dev/null || ulimit -n $(ulimit -Hn) || true',
             'echo "job $SLURM_JOB_ID %s on $(hostname), $(date)"' % a.name]
    f = W / 'status' / (a.name + '.sbatch'); S = shlex.quote(str(W / 'status' / a.name)); gpu = []
    if a.gpu_mem:
        gpu = ['nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader',
               'python -c "import torch; x = torch.ones(8, 8).cuda(); print(torch.__version__, torch.cuda.get_device_name(0), (x @ x).sum().item())"']
    if not a.chain:
        body += gpu + [cmd, 'echo "finished %s, $(date)"' % a.name]
    else:
        body += ['S=' + S, 'if [ -f $S.done ]; then echo "the training is already finished"; exit 0; fi',
                 'if [ -f $S.failed ]; then echo "an earlier job of this training failed (see its log); after a fix, run the train/ script again"; exit 1; fi',
                 'n=$(( $(cat $S.links 2>/dev/null || echo 0) + 1 )); echo $n > $S.links; NEXT=""',
                 'if [ $n -lt %d ]; then NEXT=$(sbatch --parsable --dependency=afterany:$SLURM_JOB_ID %s 2>&1 | grep -oE "^[0-9]+" || true); fi' % (MAX_LINKS, shlex.quote(str(f))),
                 'if [ -n "$NEXT" ]; then echo "job $n of this training; job $NEXT waits and continues only if this one reaches the time limit"; '
                 'else echo "job $n of this training; no further job could be queued: if this one reaches the time limit, run the train/ script again"; fi',
                 'stop() { [ -n "$NEXT" ] && scancel $NEXT 2>/dev/null || true; }',
                 'trap \'echo "stopped by Slurm (time limit or scancel), $(date)"; exit 143\' TERM            # no marker: the next job continues']
        body += ['if ! { %s; }; then echo "this GPU cannot be used"; touch $S.failed; stop; exit 1; fi' % ' && '.join(gpu)] if gpu else []
        body += ['set +e; %s; rc=$?; set -e' % cmd,
                 'if [ $rc -eq 0 ]; then touch $S.done; echo "finished %s, $(date)"; else touch $S.failed; echo "FAILED (exit $rc): the next job is cancelled"; fi' % a.name,
                 'stop; exit $rc']
    f.write_text('\n'.join(body) + '\n')
    dep = ['--dependency=afterok:' + a.afterok, '--kill-on-invalid-dep=yes'] if a.afterok else []
    print(submit(f, dep), flush=True)


if __name__ == '__main__':
    main()
