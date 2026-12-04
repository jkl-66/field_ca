"""Stage C diagnosis: which grow step sets the boundary roughness (fieldca.calib.roughness rough_oc) of large masks.
For each named pilot slot (first valid host, the grow_c7 crop / fields / seed rule, surface tension 0, paired rng as
scripts/fit_surface_tension.py) the mask is measured after every step of grow_c7:
  ca_occupied   CA state != 0 (what grow_c7 labels as tumour; includes cells not yet at threshold T)
  ca_mature     CA state >= T (diagnostic only, not used by grow_c7)
  fill_holes    place.grow.fill_label_holes
  hard_hu       minus voxels > HARD_HU
  close_label   fov_duct.close_label (no-holes rule)
  delivered     the pilot run's label_v2 tumour (after the C7 vessel / cuff steps; same host grid, no resampling)
Notch / protrusion voxels of ca_occupied are attributed to blocked support (field exclusion bits 0x0b: vessel / duct
lumen, hard anatomy) vs free tissue.
usage: python scripts/rough_steps.py PLAN.json RUN_DIR OUT.json SLOT[,SLOT...]"""
import json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fieldca.place import params as P              # noqa: E402


def main(plan_path, run, out, slots):
    import torch, nibabel as nib
    from scipy import ndimage as ndi
    from fieldca.field import field_wrap as fw
    from fieldca.place import grow as G
    from fieldca.gen import fov_duct as FD
    from fieldca.calib import roughness as RG
    plan = json.loads(Path(plan_path).read_text()); res = []
    want = [int(s.strip()[1:]) for s in slots.split(',')]
    for s in plan['slots']:
        if s['slot'] not in want: continue
        for host in s['host_order']:
            h = plan['hosts'][host]
            limg = nib.load(h['label']); lab0 = np.asarray(limg.dataobj).astype(np.uint8)
            ct0 = np.asarray(nib.load(h['ct']).dataobj).astype(np.float32)
            if lab0.shape != ct0.shape or (lab0 == P.TUMOUR).any(): continue
            sp = tuple(float(x) for x in limg.header.get_zooms()[:3])
            if sp[2] > P.MAX_HOST_Z_MM: continue
            m = np.isin(lab0, P.PANC + tuple(P.VESSEL.values()))
            bb = np.argwhere(m); mm = np.ceil(25 / np.asarray(sp)).astype(int)
            lo = np.maximum(bb.min(0) - mm, 0); hi = np.minimum(bb.max(0) + 1 + mm, lab0.shape)
            sl = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
            lab, ct = lab0[sl].copy(), ct0[sl].copy()
            if float((ct[np.isin(lab, P.PANC)] < -20).mean()) > P.MAX_HOST_PANC_FAT: continue
            fields = G.build_fields(fw, lab, ct, sp, s['phase'] if P.SUPPORT_PHASE_RULE else None)
            cands, r_eq = G.seed_candidates(lab, ct, sp, s, fields)
            if len(cands): cands = cands[FD.seed_ok(cands + lo, lab0.shape, sp, r_eq)]
            if not len(cands): continue
            rng = np.random.default_rng([int(s['rng_seed']), 0, 20261203])
            c = tuple(int(x) for x in cands[rng.integers(len(cands))])
            seed = np.zeros(lab.shape, bool); seed[c] = True
            model = fw.FieldWrap(lab, fields, seed_mask=seed, rng_seed=int(rng.integers(1, 2 ** 31 - 1)))
            vox = float(np.prod(sp)) / 1000
            while model.state.step < 900 and (model.state.labels == P.TUMOUR).sum() * vox < s['target_ml']:
                model.step()
            cells = np.asarray(model.state.cell_state)
            T = int(model.cfg['threshold'])
            st = {}
            st['ca_occupied'] = cells != 0
            st['ca_mature'] = cells >= T
            tmp = lab.copy(); tmp[st['ca_occupied']] = P.TUMOUR
            st['fill_holes'] = G.fill_label_holes(tmp, lab)[0] == P.TUMOUR
            st['hard_hu'] = st['fill_holes'] & (ct <= P.HARD_HU)
            st['close_label'] = FD.close_label(st['hard_hu'], lab)[0]
            d = next((Path(run) / 'cases').glob('S%04d*' % s['slot']), None)
            if d is not None:
                L2 = np.asarray(nib.load(str(d / 'label_v2.nii.gz')).dataobj)
                st['delivered'] = (L2 == P.TUMOUR)[sl]
            r = dict(slot=s['slot'], cls=s['att_class'], target_ml=s['target_ml'], host=host, threshold=T, steps=int(model.state.step),
                     occupied_state_hist={int(k): int(v) for k, v in zip(*np.unique(cells[cells != 0], return_counts=True))})
            for k, M in st.items():
                q = RG.rough(M, sp); r[k] = {x: q.get(x) for x in ('rough_oc', 'rough_open', 'n_prot', 'n_notch', 'n_boundary', 'defects_cm2')}
                r[k]['ml'] = float(M.sum() * vox)
            prot, notch, B, zi = RG.parts(st['ca_occupied'])
            blocked = (fields['excluded'] & 0x0b) != 0
            r['ca_notch_on_blocked'] = float((notch & blocked).sum() / max(notch.sum(), 1))
            nb_ = max(int(notch.sum()), 1); ex = fields['excluded']
            r['ca_notch_by'] = dict(duct_0x01=float((notch & ((ex & 1) != 0)).sum() / nb_), vessel_0x02=float((notch & ((ex & 2) != 0)).sum() / nb_),
                                    hard_0x08=float((notch & ((ex & 8) != 0)).sum() / nb_),
                                    hard_label0=float((notch & ((ex & 8) != 0) & (lab == 0)).sum() / nb_),
                                    hard_label0_HU_gt0=float((notch & ((ex & 8) != 0) & (lab == 0) & (ct > 0)).sum() / nb_),
                                    hard_label0_HU_lt_m160=float((notch & ((ex & 8) != 0) & (lab == 0) & (ct < -160)).sum() / nb_),
                                    hard_other_label=float((notch & ((ex & 8) != 0) & ~np.isin(lab, (0, 17, 18, 19, 20))).sum() / nb_),
                                    hard_fluid_in_gland=float((notch & ((ex & 8) != 0) & np.isin(lab, (17, 18, 19, 20))).sum() / nb_),
                                    label0_far_gt5mm=float((notch & (lab == 0) & (ndi.distance_transform_edt(~np.isin(lab, P.PANC), sampling=sp) > 5)).sum() / nb_))
            r['ca_prot_state_lt_T'] = float((prot & (cells < T)).sum() / max(prot.sum(), 1))
            r['ca_boundary_state_lt_T'] = float((B & (cells < T) & (cells != 0)).sum() / max(B.sum(), 1))
            res.append(r); break
    Path(out).write_text(json.dumps(res, indent=1, default=float))
    for r in res:
        print('S%04d %s %.1f ml steps %d T %d | ' % (r['slot'], r['cls'], r['target_ml'], r['steps'], r['threshold']) +
              ' '.join('%s %.3f' % (k, r[k]['rough_oc']) for k in ('ca_occupied', 'ca_mature', 'fill_holes', 'hard_hu', 'close_label', 'delivered')
                       if k in r and r[k]['rough_oc'] is not None) +
              ' | notch on blocked %.2f prot state<T %.2f boundary state<T %.2f' % (r['ca_notch_on_blocked'], r['ca_prot_state_lt_T'], r['ca_boundary_state_lt_T']))
        print('   notch by', {k: round(v, 2) for k, v in r['ca_notch_by'].items()})


if __name__ == '__main__':
    main(*sys.argv[1:5])
