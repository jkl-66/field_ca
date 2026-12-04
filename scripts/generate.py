"""C7 generator CLI (geometry x attenuation). Stages, in order:
  hosts   OUT.json [--limit N]          healthy official-TRAIN hosts (fieldca.gen.hosts)        CPU
  plan    CONFIG --out RUN [--hosts H]  slot plan from configs/categories_*.yaml (fieldca.gen.plan_c7)
  grow    --out RUN                     field-CA masks + C7 corrections + cuff gate              CPU, shard with --task/--ntasks
  render  --out RUN [--device cuda] [--interior difftumor|field|field_p5|factorized [--p5-cal P5_CAL.json]] [--from RUN_A]
                                        class composition; interior 'field' (default since stage B, CPU,
                                        fieldca.gen.interior_field) or 'difftumor' (GPU). --from RUN_A: COPY RUN_A's PLAN.json and
                                        accepted masks (meta_v2, label_v2, narrowed, inpaint, absorbed) into RUN first (A/B on the
                                        same masks; RUN_A untouched)
  qc      --out RUN                     per-case QC (fieldca.gen.qc_c7) -> RUN/QC_CASES.json
  gate    --out RUN                     cohort gate vs TRAIN (cuff descriptors) -> RUN/COHORT_GATE.json
  export  --out RUN --dataset DIR [--roi]  organised tree + MANIFEST.csv/json (fieldca.gen.layout)
  weights --dataset DIR --out W.json    {case_id: sampling weight} for fieldca.train.ft_official
Default RUN is <work_root>/c7/<config stem>."""
import argparse, json, os, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fieldca import site  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['hosts', 'plan', 'grow', 'render', 'qc', 'gate', 'export', 'weights'])
    ap.add_argument('arg', nargs='?', default=None)
    ap.add_argument('--out', default=None); ap.add_argument('--hosts', default=None); ap.add_argument('--dataset', default=None)
    ap.add_argument('--limit', type=int, default=None); ap.add_argument('--device', default='cuda')
    ap.add_argument('--roi', action='store_true'); ap.add_argument('--only', default='')
    ap.add_argument('--interior', choices=['difftumor', 'field', 'field_p5', 'factorized'], default=None); ap.add_argument('--p5-cal', dest='p5_cal', default=None); ap.add_argument('--from', dest='src', default=None)
    ap.add_argument('--intrinsic-on', dest='intrinsic_on', choices=['core', 'whole_label'], default='core')
    ap.add_argument('--target', choices=['image', 'intrinsic'], default='image')
    ap.add_argument('--nproc', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', 8)))
    ap.add_argument('--task', type=int, default=int(os.environ.get('SLURM_ARRAY_TASK_ID', 0)))
    ap.add_argument('--ntasks', type=int, default=int(os.environ.get('SLURM_ARRAY_TASK_COUNT', 1)))
    a = ap.parse_args()
    if a.cmd == 'hosts':
        from fieldca.gen import hosts
        hosts.build(a.arg or site.work('hosts', 'HOSTS.json'), a.nproc, a.limit); return
    run = Path(a.out) if a.out else site.work('c7', Path(a.arg).stem if a.arg else 'run')
    if a.cmd == 'plan':
        from fieldca.gen import plan_c7
        plan_c7.make_plan(a.arg, run, a.hosts); return
    if a.cmd == 'render' and a.src:
        import shutil
        src = Path(a.src); (run / 'cases').mkdir(parents=True, exist_ok=True)
        if not (run / 'PLAN.json').exists(): shutil.copyfile(src / 'PLAN.json', run / 'PLAN.json')
        if (src / 'rejected').exists() and not (run / 'rejected').exists(): shutil.copytree(src / 'rejected', run / 'rejected')
        for d in sorted((src / 'cases').glob('S*')):
            dd = run / 'cases' / d.name
            if dd.exists() or not (d / 'meta_v2.json').exists(): continue
            dd.mkdir()
            for f in ('meta_v2.json', 'label_v2.nii.gz', 'narrowed.npz', 'inpaint.npz', 'absorbed.npz'):
                if (d / f).exists(): shutil.copyfile(d / f, dd / f)
    if a.interior is None:
        from fieldca.place import params as _P
        a.interior = _P.DEFAULT_INTERIOR
    plan = json.loads((run / 'PLAN.json').read_text()) if (run / 'PLAN.json').exists() else None
    att = json.loads(site.inp('attenuation_calib').read_text())
    if a.cmd == 'grow':
        from fieldca.gen.grow_c7 import grow_slot_c7
        done = {int(p.name[1:5]) for p in (run / 'cases').glob('S*')} if (run / 'cases').exists() else set()
        done |= {int(p.stem[1:]) for p in (run / 'rejected').glob('S*.json')} if (run / 'rejected').exists() else set()
        only = tuple(x.strip() for x in a.only.split(',') if x.strip())
        for s in plan['slots']:
            if s['slot'] % a.ntasks != a.task or s['slot'] in done: continue
            if only and ('S%04d' % s['slot']) not in only: continue
            t0 = time.time(); r = grow_slot_c7(plan, s, run)
            print(json.dumps(dict(slot=s['slot'], cat=s['cat'], cls=s['att_class'], status=r['status'], sec=round(time.time() - t0))), flush=True)
    elif a.cmd == 'render':
        from fieldca.gen.render_c7 import DiffTumorSampler, render_case
        # shard over ALL grown cases (stable across concurrently running tasks), then skip the rendered ones (resume)
        ds = sorted(p for p in (run / 'cases').glob('S*') if (p / 'meta_v2.json').exists())
        mine = [d for i, d in enumerate(ds) if i % a.ntasks == a.task and not (d / 'render_v2.json').exists()]
        if a.interior in ('field', 'field_p5', 'factorized'):
            from fieldca.gen import interior_field as IF
            it = json.loads(site.inp('interior_train').read_text())
            try:
                fc = json.loads(site.inp('field_cal').read_text()); fp = dict(fc['chosen_params'], source='FIELD_CAL.json chosen')
            except KeyError:
                fp = dict(IF.DEFAULT, source='prototype default (no inputs.field_cal)')
            print('FIELD_PARAMS', json.dumps(fp), flush=True)
            p5c = json.loads(Path(a.p5_cal).read_text()) if a.interior == 'field_p5' else None
            for d in mine:
                print(*render_case(d, None, att, interior=a.interior, field_params={k: fp[k] for k in IF.DEFAULT}, interior_train=it,
                                         intrinsic_on=a.intrinsic_on, target=a.target, p5_cal=p5c), flush=True)
        else:
            smp = DiffTumorSampler(a.device)
            for d in mine:
                print(*render_case(d, smp, att, intrinsic_on=a.intrinsic_on, target=a.target), flush=True)
    elif a.cmd == 'qc':
        from multiprocessing import Pool
        from functools import partial
        from fieldca.gen.qc_c7 import case_qc
        dj = site.inp('official_model') / 'dataset.json'
        ds = sorted(p for p in (run / 'cases').glob('S*') if (p / 'render_v2.json').exists())
        with Pool(min(a.nproc, 8)) as p:
            rows = p.map(partial(case_qc, att=att, dataset_json=dj, ext=json.loads(site.inp('extent_targets').read_text()),
                                   lt=json.loads(site.inp('lesion_targets').read_text())), ds, chunksize=1)
        (run / 'QC_CASES.json').write_text(json.dumps(rows, indent=1, default=float))
        from fieldca.gen.qc_c7 import cohort_t5
        t5 = cohort_t5(rows); (run / 'QC_COHORT_T5.json').write_text(json.dumps(t5, indent=1))
        print('COHORT_T5', json.dumps(t5))
        print(json.dumps(dict(n=len(rows), passed=sum(r['pass'] for r in rows),
                              failed={r['case']: [k for k in r.get('hard_checks', []) if r['checks'].get(k) is False] for r in rows if not r['pass']})))
    elif a.cmd == 'gate':
        from fieldca.gen.qc_c7 import cohort_gate
        geo = json.loads(site.inp('geometry_targets').read_text())
        w = {}
        for d in (run / 'cases').glob('S*'):
            if (d / 'meta_v2.json').exists():
                w[d.name] = json.loads((d / 'meta_v2.json').read_text())['slot'].get('sampling_weight', 1.0)
        res = cohort_gate(run, att, geo, w)
        print(json.dumps({k: (v.get('ci_overlap') if isinstance(v, dict) and 'ci_overlap' in v else v) for k, v in res['rows'].items()}, indent=1, default=float))
    elif a.cmd == 'export':
        from fieldca.gen.layout import export
        rows = export(run, Path(a.dataset), plan, json.loads((run / 'QC_CASES.json').read_text()), roi=a.roi)
        print('EXPORTED', len(rows))
    elif a.cmd == 'weights':
        man = json.loads((Path(a.dataset) / 'MANIFEST.json').read_text())
        w = {r['case_id']: r['sampling_weight'] for r in man['cases']}
        Path(a.out).write_text(json.dumps(w, indent=1)); print('WEIGHTS', len(w))


if __name__ == '__main__':
    main()
