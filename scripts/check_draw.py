"""Plan-only checks of the attenuation draws (no rendering).
  plan   PLAN.json of a fresh plan: per class x phase, the randomized PIT of every slot's image_target against the TRAIN
         values of its own cell (plan_c7.image_cell; the q5-q95 restriction is undone by rescaling the PIT with the exact
         mass image_draw keeps, (PIT - P(v < q5)) / (P(v <= q95) - P(v < q5)); ties at q5 / q95 make that mass > 0.90, so the
         nominal (PIT - 0.05) / 0.90 is also reported but is not the draw's distribution), KS test against Uniform(0, 1). The old intrinsic draw (delta_target / core_HU_target, inverse-CDF q5-q95 of
         lesion_targets.intrinsic) is checked the same way against the TRAIN intrinsic values, to separate an indexing error
         from an operator mismatch.
  redraw SRC DST: copy the accepted cases of SRC (meta_v2, label_v2, narrowed, inpaint, absorbed) into DST with an image target
         added to each slot (plan_c7.image_draw, rng from the slot's rng_seed), so an existing run can be re-rendered
         with --target image. SRC is not modified.
usage: python scripts/check_draw.py plan PLAN.json OUT.json
       python scripts/check_draw.py redraw SRC_RUN DST_RUN"""
import json, shutil, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fieldca import site as _site                  # noqa: E402
from fieldca.gen import plan_c7 as PC              # noqa: E402


def rpit(x, ref, rng):
    ref = np.asarray(ref, float)
    lo, hi = np.mean(ref < x), np.mean(ref <= x)
    return float(lo + rng.uniform() * (hi - lo))


def ks_uniform(u):
    from scipy import stats
    r = stats.kstest(np.asarray(u, float), 'uniform')
    return dict(n=len(u), D=float(r.statistic), p=float(r.pvalue))


def plan(plan_path, out):
    P_ = json.loads(Path(plan_path).read_text()); lt = json.loads(_site.inp('lesion_targets').read_text())
    rng = np.random.default_rng(0)
    cells = {}
    for s in P_['slots']:
        cls, ph = s['att_class'], s['phase']
        key = '%s|%s' % (cls, ph)
        c = cells.setdefault(key, dict(img=[], intr=[], img_raw=[], img_nominal=[], kept=[], levels={}))
        if s.get('image_target') is not None:
            v, lev, stat = PC.image_cell(lt, cls, ph, s['target_ml'])
            u = rpit(s['image_target'], v, rng)
            lo, hi = np.percentile(v, [5, 95])
            pa, pb = float(np.mean(np.asarray(v) < lo)), float(np.mean(np.asarray(v) <= hi))   # exact mass kept by image_draw
            c['img_raw'].append(u); c['img'].append(min(max((u - pa) / (pb - pa), 0.0), 1.0))
            c['img_nominal'].append(min(max((u - 0.05) / 0.90, 0.0), 1.0)); c['kept'].append(pb - pa)
            c['levels'][lev] = c['levels'].get(lev, 0) + 1
        use = lt['intrinsic'][cls][ph]
        rows = [l for l in lt['lesions'] if l['cls'] == cls and l['phase'] == ph and l.get('m') and l['m'].get('core_HU') is not None]
        if cls == 'cyst' and s.get('core_HU_target') is not None:
            ref = [l['m']['core_HU'] for l in rows]; x = s['core_HU_target']
        elif s.get('delta_target') is not None:
            ref = [l['m']['delta_intr'] for l in rows if l['m'].get('delta_intr') is not None]; x = s['delta_target']
        else:
            continue
        if len(ref) >= 5:
            u = rpit(x, ref, rng); c['intr'].append(min(max((u - 0.05) / 0.90, 0.0), 1.0))
    res = {}
    for k, c in sorted(cells.items()):
        res[k] = dict(n_slots=len(c['img']), image_levels=c['levels'],
                      image_pit_ks=ks_uniform(c['img']) if len(c['img']) >= 5 else None,
                      image_pit_median=float(np.median(c['img'])) if c['img'] else None,
                      image_pit_nominal_rescale_ks=ks_uniform(c['img_nominal']) if len(c['img_nominal']) >= 5 else None,
                      kept_mass_min_max=[float(min(c['kept'])), float(max(c['kept']))] if c['kept'] else None,
                      image_pit_raw_min_max=[float(min(c['img_raw'])), float(max(c['img_raw']))] if c['img_raw'] else None,
                      intrinsic_pit_ks=ks_uniform(c['intr']) if len(c['intr']) >= 5 else None)
        r = res[k]
        print('%-18s n %4d image PIT KS D %s p %s median %s kept %s | old intrinsic draw PIT KS D %s p %s' % (
            k, r['n_slots'], r['image_pit_ks'] and round(r['image_pit_ks']['D'], 3), r['image_pit_ks'] and round(r['image_pit_ks']['p'], 3),
            r['image_pit_median'] and round(r['image_pit_median'], 2), r['kept_mass_min_max'], r['intrinsic_pit_ks'] and round(r['intrinsic_pit_ks']['D'], 3),
            r['intrinsic_pit_ks'] and round(r['intrinsic_pit_ks']['p'], 3)))
    Path(out).write_text(json.dumps(res, indent=1))


def redraw(src, dst):
    src, dst = Path(src), Path(dst)
    lt = json.loads(_site.inp('lesion_targets').read_text())
    (dst / 'cases').mkdir(parents=True, exist_ok=False)
    shutil.copy2(src / 'PLAN.json', dst / 'PLAN.json')
    if (src / 'rejected').exists(): shutil.copytree(src / 'rejected', dst / 'rejected')
    for d in sorted((src / 'cases').glob('S*')):
        if not (d / 'meta_v2.json').exists(): continue
        dd = dst / 'cases' / d.name; dd.mkdir()
        for f in ('label_v2.nii.gz', 'narrowed.npz', 'inpaint.npz', 'absorbed.npz'):
            if (d / f).exists(): shutil.copy2(d / f, dd / f)
        meta = json.loads((d / 'meta_v2.json').read_text()); s = meta['slot']
        rng = np.random.default_rng([int(s['rng_seed']), 20261203])
        t, srcinfo = PC.image_draw(lt, s['att_class'], s['phase'], s['target_ml'], rng)
        s['image_target'], s['image_target_source'] = t, dict(srcinfo, redrawn_from=src.name)
        (dd / 'meta_v2.json').write_text(json.dumps(meta, indent=1))
        print(d.name, s['att_class'], s['phase'], round(s['target_ml'], 2), 'image_target', t, srcinfo.get('level'), srcinfo.get('q5_q95'))


if __name__ == '__main__':
    {'plan': plan, 'redraw': redraw}[sys.argv[1]](*sys.argv[2:])
