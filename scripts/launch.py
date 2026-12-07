"""One-click launcher: a chain of dependent Slurm jobs, submitted directly (no preflight, no tests). Called by scripts/launch.sh.

  generation   hosts (once per work_root) -> plan -> grow (array, resumable) -> render (array) -> per-case QC
               -> cohort report / gate -> export (nnU-Net-ready organised dataset + MANIFEST.json, relative paths)
  --finetune   after the gate: for FT_REAL (real TRAIN only) and FT_SYN (real + synthetic; same recipe and seed):
               prepare -> preprocess -> train from the official full-PanTS checkpoint -> inference on TEST and NORMAL
               (official code) -> patient-level evaluation; then the paired FT_SYN vs FT_REAL comparison
  --finetune-only --synthetic DIR   the fine-tune chain on an existing exported synthetic dataset (DIR/MANIFEST.json)
  --pilot      the 15-slot pilot config (configs/categories_pilot_v1.yaml) instead of --config
  --ft-smoke   fine-tune / inference / evaluation smoke: 4 real + 3 synthetic cases, 20 iterations, 3 test cases
  --calibrate  rebuild the TRAIN calibration JSONs from PanTS TRAIN into <work_root>/calib_rebuilt (see assets/calib/MANIFEST.json)
  --dry-run    write the job scripts, submit nothing
Re-running the same command resumes: every stage skips finished work (plan present, slots grown or rejected, cases
rendered, dataset exported, nnU-Net folders prepared / preprocessed, checkpoint_final present, predictions present).
Everything site-specific comes from the site yaml (configs/site.example.yaml)."""
import argparse, json, os, shlex, subprocess, sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

STAGE_DEFAULTS = {   # name: (cpus, mem, time, gpu) ; each overridable by site slurm.resources.<name>: {cpus, mem, time}
    'prep': (16, '64G', '06:00:00', False), 'hosts': (16, '96G', '06:00:00', False),
    'grow': (16, '96G', '12:00:00', False), 'render': (8, '64G', '12:00:00', None), 'finish': (8, '64G', '06:00:00', False),
    'ft_data': (16, '128G', '24:00:00', False), 'ft_train': (16, '128G', '72:00:00', True),
    'ft_eval': (16, '96G', '24:00:00', True), 'compare': (4, '16G', '01:00:00', False),
    'calibrate': (16, '128G', '12:00:00', False)}
SMOKE_TIME = '03:00:00'      # --ft-smoke: time limit of the fine-tune stages


def sh(x): return shlex.quote(str(x))


class Chain:
    """Collects the jobs of one launch, checks the site job budget (slurm.max_jobs), then submits them in order with
    afterok dependencies. Nothing is submitted if the budget would be exceeded."""
    def __init__(self, dry, site, run, smoke=False):
        self.dry, self.site, self.run, self.smoke, self.todo, self.jobs = dry, site, Path(run), smoke, [], []

    def res(self, stage):
        c, m, t, g = STAGE_DEFAULTS[stage]
        if self.smoke and stage.startswith('ft_'): t = SMOKE_TIME
        o = ((self.site.slurm().get('resources') or {}).get(stage) or {})
        return o.get('cpus', c), o.get('mem', m), o.get('time', t), g

    def add(self, name, stage, cmd, after=None, array=None, gpu=None):
        self.todo.append((name, stage, cmd, [x for x in (after or []) if x], array, gpu)); return name

    def n_tasks(self):
        return sum((int(a.split('-')[1]) - int(a.split('-')[0]) + 1) if a else 1 for _, _, _, _, a, _ in self.todo)

    def go(self):
        sys.path.insert(0, str(REPO / 'scripts'))
        import sbatch as SB
        mx = self.site.slurm().get('max_jobs')
        if mx and not self.dry:
            q = subprocess.run(['squeue', '-u', os.environ.get('USER', ''), '-h', '-r'], capture_output=True, text=True).stdout.splitlines()
            if len(q) + self.n_tasks() > int(mx):
                sys.exit('job budget: %d queued + %d to submit > slurm.max_jobs %s; nothing submitted' % (len(q), self.n_tasks(), mx))
        ids = {}
        for name, stage, cmd, after, array, gpu in self.todo:
            c, m, t, g = self.res(stage)
            g = g if gpu is None else gpu
            dep = ':'.join(ids[x] for x in after)
            txt = SB.render(name, cmd, bool(g), int(c), str(m), str(t), array, dep or None, logs=self.run / '_logs')
            f = self.run / '_slurm' / (name + '.sbatch'); f.parent.mkdir(parents=True, exist_ok=True); f.write_text(txt)
            jid = ('DRY%d' % len(self.jobs)) if self.dry else \
                subprocess.check_output(['sbatch', '--parsable', str(f)], text=True).strip().split(';')[0]
            ids[name] = jid; self.jobs.append((name, jid, dep))
            print('  %-22s %-10s after %s' % (name, jid, dep or '-'), flush=True)


# ---------------------------------------------------------------------------------------------- resolved manifests
def resolve(site, out_dir):
    """Case-id lists -> manifests with absolute paths on THIS cluster (written under the run, never into the repo)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tr_i, tr_l = site.inp('pants_images'), site.inp('pants_labels')
    te_i, te_l = site.inp('pants_images_test'), site.inp('pants_labels_test')
    ov = {}

    def rows(ids, im, lb):
        return [dict(case_id=c, ct=str(im / c / 'ct.nii.gz'), label=str(lb / c / 'combined_labels.nii.gz')) for c in ids]
    tc = json.loads(site.inp('train_cases').read_text())
    (out_dir / 'TRAIN_MANIFEST.json').write_text(json.dumps(dict(real_train=rows([r['case_id'] for r in tc['real_train']], tr_i, tr_l),
                                                                monitor_ids=tc.get('monitor_ids')), indent=1))
    ov['panvasc_manifest'] = str(out_dir / 'TRAIN_MANIFEST.json')
    for key in ('test_set', 'normal_set'):
        p = site.inp(key)
        if p.exists():
            d = json.loads(p.read_text())
            d['cases'] = rows([r['case_id'] for r in d['cases']], te_i, te_l)
            (out_dir / p.name).write_text(json.dumps(d, indent=1)); ov[key] = str(out_dir / p.name)
    return ov


def write_site(site, ov, path):
    import yaml
    c = json.loads(json.dumps(site.cfg()))
    c.setdefault('inputs', {}).update(ov)
    path.parent.mkdir(parents=True, exist_ok=True); path.write_text(yaml.safe_dump(c, sort_keys=False))
    return path


# --------------------------------------------------------------------------------------------------------- chains
def generation(ch, a, site, run, cfg_path):
    """Stages already finished are not submitted again (resume); each job also skips finished work itself."""
    run = Path(run); ds = run / 'dataset'
    g = site.cfg().get('generator') or {}
    prof = g.get('profile') or 'v1'
    n_grow = 4 if a.pilot else int(g.get('grow_tasks', 64))      # pilot: 15 slots -> 4 grow tasks, 1 render task
    n_rend = 1 if a.pilot else int(g.get('render_tasks', 16))
    hosts = site.work('hosts', 'HOSTS.json')
    gen = '{py} -B -u scripts/generate.py'
    if (ds / 'MANIFEST.json').exists():
        print('  generation finished (%s exists): nothing to submit' % (ds / 'MANIFEST.json')); return None, ds
    # a host list without any eligible host, or a plan without slots, is a failed earlier attempt: set it aside (renamed,
    # not deleted) so this launch rebuilds it instead of resuming from nothing
    def usable(f, ok, what):
        if not f.exists(): return None
        d = json.loads(f.read_text())
        if ok(d): return d
        print('  %s has no %s: %s' % (f, what, 'set aside (dry run: not renamed)' if a.dry else 'renamed to %s.empty.json' % f.stem))
        if not a.dry: f.rename(f.with_name(f.stem + '.empty.json'))
        return None
    hosts_ok = usable(hosts, lambda d: any(r.get('status') == 'ELIGIBLE' for r in d.get('rows', [])), 'eligible host') is not None
    plan = usable(run / 'PLAN.json', lambda d: bool(d.get('slots')), 'slot')
    j = None
    if plan is None or not hosts_ok:
        cmd = ('%s hosts %s --nproc 16 && ' % (gen, sh(hosts))) if not hosts_ok else ''
        cmd += '( [ -f %s ] || %s plan %s --out %s )' % (sh(run / 'PLAN.json'), gen, sh(cfg_path), sh(run))
        j = ch.add('fc_prep', 'hosts' if not hosts_ok else 'prep', cmd)
    done = lambda sid, f: (run / 'cases' / sid / f).exists() or (f == 'meta_v2.json' and (run / 'rejected' / (sid + '.json')).exists())
    if plan is None or not all(done('S%04d' % s['slot'], 'meta_v2.json') for s in plan['slots']):
        j = ch.add('fc_grow', 'grow', '%s grow --out %s --task $SLURM_ARRAY_TASK_ID --ntasks %d' % (gen, sh(run), n_grow), [j],
                   array='0-%d' % (n_grow - 1))
    interior = 'difftumor' if prof == 'v1' else 'field'
    grown = [d for d in (run / 'cases').glob('S*') if (d / 'meta_v2.json').exists()] if (run / 'cases').exists() else []
    if j is not None or not all((d / 'render_v2.json').exists() for d in grown):
        j = ch.add('fc_render', 'render', '%s render --out %s --interior %s --task $SLURM_ARRAY_TASK_ID --ntasks %d' % (
            gen, sh(run), interior, n_rend), [j], array='0-%d' % (n_rend - 1), gpu=(interior == 'difftumor'))
    # per-case QC -> cohort report (report-only gate in v1; exits non-zero only on a hard-rule failure) -> export
    j = ch.add('fc_finish', 'finish', '%s qc --out %s && {py} -B -u scripts/cohort_report.py %s --profile %s && %s export --out %s --dataset %s' % (
        gen, sh(run), sh(run), prof, gen, sh(run), sh(ds)), [j])
    return j, ds


def finetune(ch, a, site, after, syn_dir, ftroot):
    import yaml
    ft = yaml.safe_load((REPO / 'configs/finetune.yaml').read_text())
    smoke = a.ft_smoke
    raw, pre, res, pred = ftroot / 'nnUNet_raw', ftroot / 'nnUNet_preprocessed', ftroot / 'nnUNet_results', ftroot / 'pred'
    ftm = '{py} -B -u -m fieldca.train.ft_official'
    lim = ' --limit_real 4 --limit_syn 3 --n_monitor 1' if smoke else ' --n_monitor %d' % ft['n_monitor']
    tr_extra = ' --iters_per_epoch 20 --val_iters 2' if smoke else ''
    epochs = 1 if smoke else int(a.epochs or ft['epochs'])
    evals = {}
    for arm, did in (('FT_REAL', ft['dataset_id_real']), ('FT_SYN', ft['dataset_id_syn'])):
        if smoke: did += 10                               # separate nnU-Net dataset ids for smoke runs (ids must stay < 1000)
        name = 'Dataset%03d_PanTSFT_%s' % (did, arm)
        model = res / name / 'nnUNetTrainer_onlyMirror01_PanCrop__nnUNetResEncUNetMPlansIso1x1x1__3d_fullres'
        p = pred / arm
        if (p / 'PATIENT.json').exists():
            print('  %s evaluated (%s exists): nothing to submit' % (arm, p / 'PATIENT.json')); evals[arm] = (None, p / 'PATIENT.json'); continue
        j = after
        if not (model / 'fold_0' / 'checkpoint_final.pth').exists():
            synarg = (' --syn %s' % sh(syn_dir)) if arm == 'FT_SYN' else ''
            if not (pre / name).exists():
                j = ch.add('ft_data_' + arm, 'ft_data', '( [ -d %s ] || %s prepare --arm %s --dataset_id %d --raw %s%s%s )' % (
                    sh(raw / name), ftm, arm, did, sh(raw), synarg, lim), [j])
            j = ch.add('ft_train_' + arm, 'ft_train', '%s train --dataset_id %d --raw %s --pre %s --results %s --epochs %d --lr %g --syn_share %g --seed %d%s' % (
                ftm, did, sh(raw), sh(pre), sh(res), epochs, ft['lr'], ft['syn_share'], ft['seed'], tr_extra), [j])
        lim_t, lim_n = (' --limit 2', ' --limit 1') if smoke else ('', '')
        j = ch.add('ft_eval_' + arm, 'ft_eval', ('{py} -B -u -m fieldca.train.infer %s 0 test %s 0 1%s && {py} -B -u -m fieldca.train.infer %s 0 normal %s 0 1%s'
                                                 ' && {py} -B -u scripts/eval_patient.py %s %s 16%s') % (
            sh(model), sh(p), lim_t, sh(model), sh(p), lim_n, sh(p), sh(p / 'PATIENT.json'), ' --only-predicted' if smoke else ''), [j])
        evals[arm] = (j, p / 'PATIENT.json')
    ch.add('ft_compare', 'compare', '{py} -B -u scripts/eval_compare.py %s %s %s FT_REAL FT_SYN' % (
        sh(evals['FT_REAL'][1]), sh(evals['FT_SYN'][1]), sh(ftroot / 'COMPARE_FT_SYN_vs_FT_REAL.json')), [evals['FT_REAL'][0], evals['FT_SYN'][0]])


# site inputs read by each calibration module (besides PanTS TRAIN images / labels / metadata and the shipped calib files).
# lesion_calib (GEN_V5 per-lesion rows), prior_raw, signs_dir and cuff_train_dir are intermediate outputs of earlier
# pipelines; they are NOT shipped and lesion_calib has no generating module in this repo, so modules that need them cannot
# be rebuilt from this repo alone (README "Calibration files").
CALIB_NEEDS = {
    'attenuation': ('lesion_calib', 'prior_raw', 'signs_dir'), 'geometry_targets': ('cuff_train_dir', 'lesion_calib', 'prior_raw'),
    'lesion_targets': ('prior_raw',), 'psf_fit': ('lesion_calib',), 'interior': (), 'extent_targets': (), 'cuff_summary': ('cuff_train_dir',),
    'host_phase': ('host_manifest',), 'visqc_targets': (), 'field_cal': (), 'label_fill': (), 'support_train': (), 'roughness': (),
}


def calibrate(ch, site):
    """Rebuild the shipped TRAIN calibration JSONs whose inputs are available, into <work_root>/calib_rebuilt (compare with
    assets/calib by sha256 / content; point inputs.<key> at a rebuilt file to use it). Lists the ones it cannot rebuild."""
    out = site.work('calib_rebuilt')
    man = json.loads((REPO / 'assets/calib/MANIFEST.json').read_text())
    for name, m in man.items():
        cmd = m['regenerate']
        mod = cmd.split()[2].rsplit('.', 1)[-1] if cmd.startswith('python -m ') else None
        if mod is None or ' OUT' not in cmd or mod not in CALIB_NEEDS:
            print('  not rebuilt  %-24s (%s)' % (name, cmd)); continue
        miss = [k for k in CALIB_NEEDS[mod] if not ((site.cfg().get('inputs') or {}).get(k) and site.inp(k).exists())]
        if miss:
            print('  not rebuilt  %-24s needs inputs.%s (intermediate, not shipped)' % (name, ', inputs.'.join(miss))); continue
        ch.add('calib_' + name.split('.')[0].lower(), 'calibrate',
               cmd.replace('python', '{py} -B -u', 1).replace(' OUT', ' ' + sh(out / name)))
    print('rebuilt files go to %s' % out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--site', required=True); ap.add_argument('--config', default='configs/categories_2k.yaml')
    ap.add_argument('--out', required=True)
    ap.add_argument('--pilot', action='store_true'); ap.add_argument('--finetune', action='store_true')
    ap.add_argument('--finetune-only', dest='ft_only', action='store_true'); ap.add_argument('--synthetic')
    ap.add_argument('--ft-smoke', dest='ft_smoke', action='store_true'); ap.add_argument('--epochs', type=int)
    ap.add_argument('--calibrate', action='store_true'); ap.add_argument('--dry-run', dest='dry', action='store_true')
    a = ap.parse_args()
    os.environ['FIELDCA_SITE'] = str(Path(a.site).resolve())
    from fieldca import site
    prof = (site.cfg().get('generator') or {}).get('profile') or 'v1'
    os.environ['FIELDCA_PROFILE'] = prof
    run = Path(a.out).resolve()
    ov = resolve(site, run / '_site')
    rs = write_site(site, ov, run / '_site' / 'site.resolved.yaml')
    os.environ['FIELDCA_SITE'] = str(rs)
    import importlib; site._CFG = None; importlib.reload(site)
    ch = Chain(a.dry, site, run, smoke=a.ft_smoke)
    print('SUBMIT  run %s  (job scripts in %s, logs in %s)' % (run, run / '_slurm', run / '_logs'))
    if a.calibrate:
        calibrate(ch, site); ch.go(); return
    if a.ft_only:
        if not a.synthetic or not (Path(a.synthetic) / 'MANIFEST.json').exists():
            sys.exit('--finetune-only needs --synthetic DIR with DIR/MANIFEST.json')
        finetune(ch, a, site, None, Path(a.synthetic).resolve(), run / 'ft')
    else:
        cfg = REPO / ('configs/categories_pilot_v1.yaml' if a.pilot else a.config)
        last, ds = generation(ch, a, site, run, cfg)
        if a.finetune:
            finetune(ch, a, site, last, ds, run / 'ft')
    ch.go()
    (run / 'LAUNCH.json').write_text(json.dumps(dict(argv=sys.argv[1:], profile=prof, jobs=ch.jobs), indent=1))
    print('status: bash scripts/status.sh %s' % run)


if __name__ == '__main__':
    main()
