"""C7 slot plan: geometry x attenuation categories with TRAIN-calibrated targets.

Per slot (all draws seeded from the config seed):
  geometry       from configs/categories_*.yaml (kind none|touch, target vessel, depth abut|encase, quota n)
  size           touch: inverse-CDF draw from the TRAIN volume quantiles of the geometry cell (GEOMETRY_TARGETS size);
                 none: TRAIN 'none' quantiles restricted to the size bin; tiny bin 0.05-0.5 ml log-uniform (the one
                 deliberate extension below the TRAIN range, as GEN_V5: test tiny lesions outnumber TRAIN ones)
  region         gland part of the seed drawn from the TRAIN location shares of the largest lesion in that geometry cell
  phase          FIRST: each geometry quota is split over phases by the TRAIN tumour-lesion phase mix of that grade (not the
                 healthy-host mix); the host is then drawn from hosts of that metadata phase only (never another phase)
  attenuation    p(class | phase, grade, size) from TRAIN, pooled only within the phase; a class with < 10 TRAIN lesions in a
                 phase is not generated in that phase
  intrinsic      FORWARD MODEL: intrinsic delta (ring - core) or, for cyst, intrinsic core HU drawn (5-95 %) from the TRAIN
                 class x phase core statistics of lesions whose core is unaffected by blur (fieldca.calib.lesion_targets,
                 >= 10 such lesions; else the class is not generated in that phase); clamp range = TRAIN core HU q5-q95
  image target   (2026-12-03, replaces the intrinsic draw as the render target) the IMAGE statistic of the class operator
                 (lesion_calib / lesion_signs: delta = ring 1-5 mm pancreas - label median; cyst: label median HU_med) drawn
                 from the EMPIRICAL TRAIN values of the class x phase x size bin (size bin of the slot volume; the bin is
                 used when it has >= 10 lesions, else class x phase over all sizes), restricted to that cell's q5-q95 (the QC
                 gate range, qc_c7 image_vs_train_size); the renderer solves the lesion contrast for this target
                 (compose_c7 image_target), with the intrinsic kept inside the TRAIN core-HU q5-q95 range. The intrinsic
                 draw (above) is kept in the slot as the start value and for reference. Cause of the change: the intrinsic
                 marginal does not map to the TRAIN image distribution (TRAIN image ~ 0.30-0.85 x intrinsic per lesion,
                 the single edge model passes 0.5-1.1), so iso slots rendered outside the iso image range (docs/DESIGN.md)
  region shares  the TRAIN location shares are stored with the slot so grow can redraw among seed-feasible regions
  cuffs          allow_att_cuff / allow_det_cuff drawn with the TRAIN per-vessel rates (cuff >= 5 mm); the gate rejects
                 any cuff >= 5 mm on slots without the flag
  contact length max_contact_len_mm = TRAIN q90 of the target vessel (cuff_analysis contact_len)
  narrowing      per grade only where GEOMETRY_TARGETS narrowing.apply (TRAIN pair CI below 1 with >= 10 pairs)
  branch end     encase slots: occlude_end flag with the TRAIN branch-end-inside rate of encased pairs of that vessel
  hosts          healthy official-TRAIN hosts (fieldca.gen.hosts) of the drawn phase; first choices balanced with a cap
Writes PLAN.json (+ the categories table with TRAIN shares and compensating weights)."""
import hashlib, json, math
from pathlib import Path
import numpy as np
import yaml

from fieldca import site as _site
from fieldca.place import params as P

VES_KEY = {'CA': 'CA', 'SMA': 'SMA', 'vein': 'veins'}
CLASSES = ('hypo', 'iso', 'hyper', 'cyst')
PHASES = ('Non-contrast', 'Arterial', 'Venous')
Q = np.linspace(0, 100, 21)


def qdraw(qs, rng, lo=5.0, hi=95.0):
    return float(np.interp(rng.uniform(lo, hi), Q, qs))


def image_cell(lt, cls, ph, ml):
    """TRAIN image values of the class operator for (class, phase, size bin of ml): (values, level, stat). The rows and
    the size-bin rule are those of lesion_targets.image_by_size (QC gate)."""
    from fieldca.calib.attenuation import size_bin
    stat = 'HU_med' if cls == 'cyst' else 'delta'
    R = [l for l in lt['lesions'] if l['cls'] == cls and l['phase'] == ph and l.get(stat) is not None]
    B = [l for l in R if size_bin(l['ml']) == size_bin(ml)]
    if len(B) >= 10: return [float(l[stat]) for l in B], 'class_phase_sizebin_%s' % size_bin(ml), stat
    return [float(l[stat]) for l in R], 'class_phase_all_sizes', stat


def image_draw(lt, cls, ph, ml, rng):
    """Empirical TRAIN draw restricted to the cell's q5-q95 (np.percentile over the same values as the QC gate)."""
    v, lev, stat = image_cell(lt, cls, ph, ml)
    if len(v) < 5: return None, dict(level=lev, n=len(v), stat=stat)
    lo, hi = np.percentile(v, [5, 95])
    w = [x for x in v if lo <= x <= hi]
    return float(w[rng.integers(len(w))]), dict(level=lev, n=len(v), n_in_q5_q95=len(w), stat=stat, q5_q95=[float(lo), float(hi)])


def qdraw_range(qs, rng, a, b):
    """Inverse-CDF draw restricted to [a, b) of the quantile table qs."""
    pa = float(np.interp(a, qs, Q)) if a is not None else 0.0
    pb = float(np.interp(b, qs, Q)) if b is not None else 100.0
    if pb - pa < 1.0: return float(np.clip(qdraw(qs, rng), a or 0, b or 1e9))
    return float(np.interp(rng.uniform(pa, pb), Q, qs))


def _cnt(att, ph, cls, grade=None, sb=None):
    d = att['counts_phase'][ph][cls]
    return sum(v for b, x in d.items() if sb in (None, b) for g, v in x.items() if (grade is None and g != 'None') or g == grade)


def phase_shares(att, grade, sb):
    """TRAIN tumour-lesion phase mix of the geometry grade (and size bin for 'none'); < 10 lesions: the grade over all sizes,
    then all lesions. Lesion counts of fieldca.calib.attenuation counts_phase."""
    for lev, (g_, b_) in (('grade_size', (grade, sb)), ('grade', (grade, None)), ('all', (None, None))):
        if lev == 'grade_size' and sb is None: continue
        t = {ph: sum(_cnt(att, ph, c, g_, b_) for c in CLASSES) for ph in PHASES}
        if sum(t.values()) >= 10:
            n = sum(t.values()); return {ph: t[ph] / n for ph in PHASES}, lev, t
    raise ValueError('no TRAIN lesions')


def intrinsic_ok(lt, cls, ph):
    return bool(lt is None or ((lt['intrinsic'].get(cls) or {}).get(ph) or {}).get('usable'))


def class_shares(att, ph, grade, sb, lt=None):
    """p(class | phase, grade, size bin) from TRAIN, pooled only WITHIN the phase (grade+size -> grade -> phase); a class with
    < 10 TRAIN lesions in this phase, or without an intrinsic prior (< 10 blur-free TRAIN cores, lesion_targets), gets
    share 0 (not generated there: no cross-phase pooling)."""
    allowed = [c for c in CLASSES if (att['classes'][c]['by_phase'].get(ph) or {}).get('n', 0) >= 10 and intrinsic_ok(lt, c, ph)]
    for lev, (g_, b_) in (('grade_size', (grade, sb)), ('grade', (grade, None)), ('phase', (None, None))):
        if lev == 'grade_size' and sb is None: continue
        t = {c: (_cnt(att, ph, c, g_, b_) if c in allowed else 0) for c in CLASSES}
        if sum(t.values()) >= 10:
            n = sum(t.values()); return {c: t[c] / n for c in CLASSES}, lev, t, allowed
    return None, 'empty', {}, allowed


def allocate(n, sh, keys):
    raw = {c: n * sh[c] for c in keys}
    k = {c: int(math.floor(v)) for c, v in raw.items()}
    for c in sorted(keys, key=lambda c: -(raw[c] - k[c]))[:n - sum(k.values())]:
        k[c] += 1
    return k


def train_cell_probs(att):
    """p_TRAIN over (phase, grade, class) lesion counts, for the compensating weights."""
    tot = {}
    for ph in PHASES:
        for c in CLASSES:
            for g in ('none', 'abut', 'encase'):
                tot[(ph, g, c)] = _cnt(att, ph, c, g)
    n = sum(tot.values())
    return {k: v / n for k, v in tot.items()}


DUCT_BANDS = (('0-2', 0.0, 2.0), ('2-5', 2.0, 5.0), ('>5', 5.0, 1e9))
_SUP = {}


def duct_draw(cls, ph, rng):
    """Duct-aware placement (stage C, 2026-12-05): one TRAIN lesion of the same class x phase (SUPPORT_TRAIN2 lesions with a
    duct label, uniform draw) gives the slot's lesion-to-duct band: 'contact' (duct label in the lesion's 26-shell) or the
    edge distance band 0-2 / 2-5 / > 5 mm (the support_train bins). Only for P7 cells (>= 10 TRAIN contact lesions, not
    report-only); otherwise no band (placement unchanged)."""
    if not P.P7_CAL: return {}
    if 'c' not in _SUP:
        f = _site.inp(P.P7_CAL); _SUP['c'] = json.loads(Path(f).read_text()) if Path(f).exists() else None
    cal = _SUP['c']
    if cal is None: return {}
    cell = ((cal.get('duct') or {}).get(ph) or {}).get('classes', {}).get(cls)
    if cell is None or cell.get('report_only', True): return {}
    L = [l for l in cal['lesions'] if l.get('cls') == cls and l.get('phase') == ph and l.get('duct_dist_mm') is not None]
    if not L: return {}
    l = L[int(rng.integers(len(L)))]
    if l.get('duct_contact'): b = 'contact'
    else: b = next(k for k, a, z in DUCT_BANDS if a <= l['duct_dist_mm'] < z)
    return dict(duct_band=b, duct_band_source='SUPPORT_TRAIN2 %s|%s n=%d (donor %s)' % (cls, ph, len(L), l.get('case')))


def make_plan(cfg_path, out, hosts_path=None):
    cfg = yaml.safe_load(Path(cfg_path).read_text())
    rng = np.random.default_rng(int(cfg['seed']))
    att = json.loads(_site.inp('attenuation_calib').read_text())
    geo = json.loads(_site.inp('geometry_targets').read_text())
    lt = json.loads(_site.inp('lesion_targets').read_text())
    hosts_doc = json.loads(Path(hosts_path or _site.work('hosts', 'HOSTS.json')).read_text())
    zof = lambda h: float(h.get('z_mm') or (h.get('spacing_mm') or [0, 0, 0])[2] or 0.0)
    hosts = [h for h in hosts_doc['rows'] if h['status'] == 'ELIGIBLE' and (h.get('pancreas_fat') or 1) <= P.MAX_HOST_FAT
             and 0.0 < zof(h) <= P.MAX_HOST_Z_MM]                 # no z partial-volume model yet (params.MAX_HOST_Z_MM)
    by_phase = {ph: [h['case_id'] for h in hosts if h['phase'] == ph] for ph in PHASES}
    by_phase['Venous'] += [h['case_id'] for h in hosts if h['phase'] == 'Delay']   # Delay pooled with Venous (attenuation rule)
    host_rec = {h['case_id']: h for h in hosts}
    slots, table = [], {}
    n_total = sum(g['n'] for g in cfg['geometry'].values())
    cap = max(2, math.ceil(cfg.get('host_cap_factor', 2) * n_total / max(len(hosts), 1)))
    first_use = {}
    unfillable = []
    withheld = []
    for gname, g in cfg['geometry'].items():
        grade = 'none' if g['kind'] == 'none' else g['depth']
        sb = g.get('size_bin') if g['kind'] == 'none' else None
        force = (cfg.get('force_class') or {}).get(gname)
        psh, plev, pcnt = phase_shares(att, grade, sb)
        palloc = allocate(g['n'], psh, PHASES)
        table[gname] = dict(grade=grade, size_bin=sb, n=g['n'], phase_shares=psh, phase_share_level=plev, phase_train_counts=pcnt,
                            phase_alloc=palloc, host_phase_pool={ph: len(by_phase[ph]) for ph in PHASES}, classes={})
        cellkey = 'none' if g['kind'] == 'none' else '%s_%s' % (g['depth'], VES_KEY[g['target']])
        size_src = geo['size'].get(g.get('size_from') or cellkey)
        own = geo['size'].get(cellkey) or {}          # location from the geometry cell itself (anatomy of THIS vessel), even
        locs = own.get('loc_largest_lesion') or size_src['loc_largest_lesion']   # when sizes are borrowed (size_from)
        plan_items = []
        if force:   # smoke only: one forced class (and optionally phase) per geometry; must be a TRAIN-supported cell
            fphase = None
            if isinstance(force, dict):
                force, fphase = force['class'], force.get('phase')
            ok = lambda ph: bool(by_phase[ph]) and (att['classes'][force]['by_phase'].get(ph) or {}).get('n', 0) >= 10                 and intrinsic_ok(lt, force, ph)
            cands = [fphase] if fphase else sorted(PHASES, key=lambda ph: -(att['classes'][force]['by_phase'].get(ph) or {}).get('n', 0))
            cands = [ph for ph in cands if ok(ph)]
            ncell = _cnt(att, cands[0], force, grade) if cands else 0       # TRAIN lesions of this (phase, grade, class)
            table[gname]['classes'] = {'forced': force, 'phase': cands[0] if cands else None, 'train_cell_lesions': ncell}
            if not cands or ncell < 1:
                unfillable.append(dict(geometry=gname, phase=fphase, n=g['n'], reason='forced %s: no host phase with >= 10 TRAIN '
                                       'class lesions, or 0 TRAIN lesions of this (phase, grade, class)' % force))
            else:
                plan_items = [(cands[0], force)] * g['n']
        else:
            for ph in PHASES:
                if not palloc[ph]: continue
                sh, lev, cnt, allowed = class_shares(att, ph, grade, sb, lt)
                if sh is None or not by_phase[ph]:
                    unfillable.append(dict(geometry=gname, phase=ph, n=palloc[ph], reason='no TRAIN class cell' if sh is None else 'no hosts in this phase'))
                    continue
                ca = allocate(palloc[ph], sh, CLASSES)
                table[gname]['classes'][ph] = dict(shares=sh, level=lev, train_counts=cnt, allowed=allowed, alloc=ca)
                plan_items += [(ph, c) for c in CLASSES for _ in range(ca[c])]
        for ph, cls in plan_items:
            if g['kind'] == 'none' and sb == 'tiny':
                ml = float(np.exp(rng.uniform(np.log(g['size_ml'][0]), np.log(g['size_ml'][1]))))
            elif g['kind'] == 'none':
                ml = qdraw_range(size_src['quantiles_ml'], rng, g['size_ml'][0], g['size_ml'][1])
            else:
                ml = qdraw(size_src['quantiles_ml'], rng)
            ml = float(min(ml, 60.0))      # DiffTumor 96 mm crop / MAX_EXTENT_MM 76: TRAIN q95 lesions do not fit
            if cls == 'cyst' and ml < P.TINY_CYST_MIN_ML:
                # stage C (2026-12-04): a tiny cyst is not generated (label = image extent; DESIGN 'Tiny cysts')
                withheld.append(dict(geometry=gname, phase=ph, cls=cls, ml=ml, reason='tiny cyst withheld')); continue
            lw = np.array([locs.get(k, 0) for k in ('head', 'body', 'tail')], float)
            region = ('head', 'body', 'tail')[rng.choice(3, p=lw / lw.sum())] if lw.sum() else 'any'
            pool = by_phase[ph]
            order = [pool[i] for i in rng.permutation(len(pool))]
            order = sorted(order, key=lambda c: first_use.get(c, 0) >= cap)      # capped hosts go last (stable)
            first_use[order[0]] = first_use.get(order[0], 0) + 1
            use = lt['intrinsic'][cls][ph]                                     # blur-free TRAIN cores, n >= 10 by construction
            delta, core_hu = None, None
            if cls == 'cyst':
                core_hu = qdraw(use['core_HU']['quantiles'], rng)
            else:
                delta = qdraw(use['delta_intr']['quantiles'], rng)
            crange = [use['core_HU']['quantiles'][1], use['core_HU']['quantiles'][19]]
            img_t, img_src = image_draw(lt, cls, ph, ml, rng)
            s = dict(slot=len(slots), cat=gname, att_class=cls, kind=('touch' if g['kind'] == 'touch' else 'small'),
                     target=g.get('target', 'free'), depth=g.get('depth'), size_bin=sb, target_ml=ml, region=region, phase=ph,
                     want=({'CA': 'any', 'SMA': 'any', 'vein': 'any'} | {g['target']: 'touch'}) if g['kind'] == 'touch'
                     else {'CA': 'no_touch', 'SMA': 'no_touch', 'vein': 'no_touch'},
                     delta_target=delta, core_HU_target=core_hu, intrinsic_core_HU_range=crange,
                     image_target=img_t, image_target_source=img_src,
                     intrinsic_source='lesion_targets %s x %s (n=%d blur-free cores)' % (cls, ph, use['n_qualifying']),
                     region_shares={k: locs.get(k, 0) for k in ('head', 'body', 'tail')}, host_order=order[:P.N_HOST_ORDER],
                     rng_seed=int(rng.integers(1, 2 ** 31 - 1)))
            if g['kind'] == 'touch':
                vt = geo['vessel'][VES_KEY[g['target']]]
                s['allow_att_cuff'] = bool(rng.uniform() < (vt['cuff_att_ge5']['p'] or 0))
                s['allow_det_cuff'] = bool(rng.uniform() < (vt['cuff_det_ge5']['p'] or 0))
                s['max_contact_len_mm'] = vt['contact_len_mm']['quantiles'][18]
                s['narrow_grades'] = [k for k, v in vt['narrowing'].items() if v['apply']]
                if g['depth'] == 'encase':
                    be = vt['branch_end_inside']
                    s['occlude_end'] = bool(rng.uniform() < (be['p'] or 0))
                if g['target'] in ('CA', 'SMA'):
                    s['allow_vein_encase'] = True      # TRAIN: arterial contact often co-encases the regional vein (C6 refill rule)
            s.update(duct_draw(cls, ph, rng))
            slots.append(s)
    # compensating sampling weights: p_TRAIN(phase, grade, class) / p_SYN(phase, grade, class), tiny x tiny_weight
    pt = train_cell_probs(att)
    key = lambda s: (s['phase'], 'none' if s['kind'] == 'small' else s['depth'], s['att_class'])
    syn = {}
    for s in slots: syn[key(s)] = syn.get(key(s), 0) + 1
    for s in slots:
        w = pt.get(key(s), 0.0) / (syn[key(s)] / len(slots))
        if s.get('size_bin') == 'tiny': w *= float(cfg.get('tiny_weight', 1))
        s['sampling_weight'] = float(w)
    used = sorted({c for s in slots for c in s['host_order']})
    plan = dict(version='fieldca-c7-plan-v1', config=cfg, config_sha256=hashlib.sha256(Path(cfg_path).read_bytes()).hexdigest(),
                calibration=dict(attenuation_sha256=_sha(_site.inp('attenuation_calib')), geometry_sha256=_sha(_site.inp('geometry_targets')),
                                 hosts_sha256=_sha(Path(hosts_path or _site.work('hosts', 'HOSTS.json')))),
                host_cap=cap, n=len(slots), categories=table, unfillable=unfillable, withheld_tiny_cyst=withheld, p_train_cells={'|'.join(k): v for k, v in pt.items()},
                phase_mix=dict(train=att['phase_mix'], hosts=hosts_doc.get('eligible_phase_mix'), planned={ph: sum(1 for s in slots if s['phase'] == ph) for ph in PHASES}),
                slots=slots, hosts={c: dict(ct=host_rec[c]['ct'], label=host_rec[c]['label'], phase=host_rec[c]['phase'],
                                            z_mm=host_rec[c]['z_mm'], aorta_HU=host_rec[c]['aorta_HU']) for c in used})
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    (out / 'PLAN.json').write_text(json.dumps(plan, indent=1))
    print('PLAN', out / 'PLAN.json', len(slots), 'hosts used', len(used), 'cap', cap)
    return plan


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
