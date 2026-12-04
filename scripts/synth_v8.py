"""C6 generator CLI (synth_v8 + edge model), same stages and arguments as the legacy scripts.
  plan      write PLAN.json (QUOTA_V8; --pilot for the 1-2 per category pilot)
  refill    re-plan the rejected slots of --src with new growth seeds
  grow      CPU: field-CA mask per slot (sharded by --task/--ntasks or SLURM_ARRAY_*)
  render    GPU (or --device cpu): frozen DiffTumor texture + compose_v4 -> cases/*/ct_v2.nii.gz, difftumor_candidate.npz
  edge      CPU: re-compose rendered cases with the TRAIN-calibrated edge model into a new run directory
            edge SIGMA_PAN X0_PAN SIGMA_FAT X0_FAT OUT_RUN CASE_DIR [CASE_DIR ...]   (C6: 2.1 -1.6 0.6 0.5)
  summarize collect receipts -> SUMMARY.json
The default --out is <work_root>/synth_v8 (configs/site.yaml)."""
import argparse, json, os, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # repo root (scripts are run from a checkout)
from fieldca import site  # noqa: E402

if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'edge':
        from multiprocessing import Pool
        from fieldca.render import edge as E
        a = sys.argv[2:]
        edges = dict(pan=(float(a[0]), float(a[1])), fat=(float(a[2]), float(a[3])))
        out_run = a[4]
        nproc = int(os.environ.get('FIELDCA_NPROC', '8'))
        with Pool(nproc) as p:
            for r in p.imap_unordered(E.one, [(c, out_run, edges) for c in a[5:]]):
                print(*r, flush=True)
        sys.exit(0)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['plan', 'refill', 'grow', 'render', 'summarize'])
    ap.add_argument('--src', default=None, help='refill: run whose rejected slots are retried')
    ap.add_argument('--out', default=None)
    ap.add_argument('--pilot', action='store_true')
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--only', default='', help='comma-separated slot prefixes, e.g. S099,S002')
    ap.add_argument('--task', type=int, default=int(os.environ.get('SLURM_ARRAY_TASK_ID', 0)))
    ap.add_argument('--ntasks', type=int, default=int(os.environ.get('SLURM_ARRAY_TASK_COUNT', 1)))
    a = ap.parse_args()
    out = Path(a.out) if a.out else site.work('synth_v8')
    if a.cmd == 'plan':
        from fieldca.place.plan import make_plan
        make_plan(a.pilot, out)
    elif a.cmd == 'refill':
        from fieldca.place.plan import make_refill
        make_refill(Path(a.src), out)
    elif a.cmd == 'grow':
        from fieldca.place.grow import grow_slot
        plan = json.loads((out / 'PLAN.json').read_text())
        for s in plan['slots']:
            if s['slot'] % a.ntasks != a.task: continue
            if a.only and not ('S%03d' % s['slot']).startswith(tuple(x.strip() for x in a.only.split(','))): continue
            t0 = time.time(); r = grow_slot(plan, s, out)
            print(json.dumps(dict(slot=s['slot'], status=r['status'], sec=round(time.time() - t0))), flush=True)
    elif a.cmd == 'render':
        from fieldca.render.difftumor import render_cases
        # shard over ALL grown cases, then skip finished ones inside the own shard (legacy rule)
        ds = sorted(p for p in (out / 'cases').glob('S*') if (p / 'meta_v2.json').exists())
        if a.only:
            keep = tuple(x.strip() for x in a.only.split(',') if x.strip())
            ds = [d for d in ds if d.name.startswith(keep)]
        mine = [d for i, d in enumerate(ds) if i % a.ntasks == a.task]
        if a.force:
            for p in mine:
                if (p / 'render_v2.json').exists() and not (p / 'render_v2_r1.json').exists():
                    (p / 'render_v2.json').rename(p / 'render_v2_r1.json')
        else:
            mine = [p for p in mine if not (p / 'render_v2.json').exists()]
        render_cases(mine, device=a.device)
    else:
        from fieldca.place.summary import summarize
        summarize(out)
