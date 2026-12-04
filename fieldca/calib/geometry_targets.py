"""TRAIN geometry targets for the C7 generator (contact prevalence, contact length, cuffs, narrowing per grade, branch ends,
size per geometry cell). Every number is read from TRAIN outputs of the descriptor code that the C7 gate re-runs on the
synthetic cases (same operators, same thresholds):
  inputs.cuff_summary    fieldca.calib.cuff_summary cohort TRAIN (fieldca.calib.cuff_analysis on 868 TRAIN tumour cases)
  inputs.cuff_train_dir  fieldca.calib.cuff_analysis train shards (per-case contact_len / beyond_* per vessel)
  inputs.prior_raw       fieldca.calib.prior_encase raw per-case output (E_max at tau 2 mm, station radius ratios, branch ends)
  inputs.lesion_calib    per-lesion TRAIN table (volume per case)
Outputs GEOMETRY_TARGETS.json:
  per vessel   contact prevalence (any contact, tau 2 mm E_max > 0), abut (0 < E_max <= 180) / encase (> 180) counts,
               contact_len quantiles, attached / detached cuff >= 5 mm rates, branch-end-inside rate of encased pairs,
               narrowing: per grade (c1_90 / c91_180 / c180) the per-PAIR median of station radius ratio with a bootstrap CI
               (narrowing is applied only where the CI lies below 1 AND >= 10 pairs: 'apply' flag), shell c / r_contact/r_far CIs (gate targets)
  r_c/r_f      per vessel x grade (abut / encase from E_max tau 2 mm): per-pair r_contact / r_far of fieldca.calib.cuff_analysis
               (equal-area radius, median over contact stations / over stations > FAR_MM from the tumour), quantiles + median CI.
               Gate descriptor for C7 (fieldca.gen.qc_c7.cohort_gate re-runs the same code on the synthetic cases). Veins also
               split by the gland part of the largest lesion (head lesions sit at the SMV-PV confluence: a ratio > 1 there is
               anatomy (calibre change along the vein), not tumour dilation) and given with the absolute radii.
  size         tumour volume (ml, sum of lesions) quantiles per geometry cell: none / abut_<v> / encase_<v>, and the
               location (head/body/tail by ring labels, lesion_calib) of the largest lesion per cell
usage: python -m fieldca.calib.geometry_targets OUT.json"""
import glob, json, sys
from pathlib import Path
import numpy as np

from fieldca import site as _site

VN = ('CA', 'SMA', 'veins')
Q21 = np.linspace(0, 100, 21)
MIN_PAIRS = 10   # a narrowing grade is applied only with >= 10 TRAIN pairs whose median-ratio CI lies below 1 (cell-size rule)


def boot_ci(x, stat=np.median, n=2000, seed=0):
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], float)
    if len(x) < 2: return dict(n=int(len(x)), est=float(x[0]) if len(x) else None, lo=None, hi=None)
    rng = np.random.default_rng(seed)
    b = [stat(x[rng.integers(0, len(x), len(x))]) for _ in range(n)]
    return dict(n=int(len(x)), est=float(stat(x)), lo=float(np.percentile(b, 2.5)), hi=float(np.percentile(b, 97.5)))


def wilson(k, n, z=1.96):
    if n == 0: return dict(k=0, n=0, p=None, lo=None, hi=None)
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return dict(k=int(k), n=int(n), p=float(p), lo=float(c - h), hi=float(c + h))


def grade(emax):
    return 'none' if not emax else ('abut' if emax <= 180 else 'encase')


def case_grades(prior_raw):
    """{case: {vessel: (grade, emax)}} from prior_encase raw output (vessels without an entry: no contact within 3 mm)."""
    out = {}
    for cid, r in prior_raw.items():
        if r.get('status') != 'OK': continue
        out[cid] = {vn: (grade(r['v'].get(vn, {}).get('emax')), r['v'].get(vn, {}).get('emax') or 0.0) for vn in VN}
    return out


def geometry_cell(g):
    """One cell per case: the deepest grade over vessels; ties broken by arterial first (CA, SMA, veins) because arterial
    involvement decides resectability (NCCN). Returns 'none', 'abut_CA', ..., 'encase_veins'."""
    best = None
    for vn in VN:
        gr = g[vn][0]
        if gr == 'none': continue
        rank = 2 if gr == 'encase' else 1
        if best is None or rank > best[0]:
            best = (rank, '%s_%s' % (gr, vn))
    return best[1] if best else 'none'


def main(out):
    raw = json.loads(_site.inp('prior_raw').read_text())
    G = case_grades(raw)
    cuff = {}
    for f in sorted(glob.glob(str(_site.inp('cuff_train_dir') / 'CUFF_TRAIN_*.json'))):
        cuff.update({k: v for k, v in json.loads(Path(f).read_text())['cases'].items() if v.get('status') == 'OK'})
    summ = json.loads(_site.inp('cuff_summary').read_text())['cohort']['TRAIN']
    cal = [r for r in json.loads(_site.inp('lesion_calib').read_text()) if r.get('split') == 'train' and r.get('ml')]
    vol = {}
    for r in cal: vol[r['case']] = vol.get(r['case'], 0.0) + r['ml']
    res = dict(source=dict(prior_raw=str(_site.inp('prior_raw').name), cuff_summary=str(_site.inp('cuff_summary').name),
                           n_cases_prior=len(G), n_cases_cuff=len(cuff)), vessel={}, size={})
    for vn in VN:
        gr = [G[c][vn][0] for c in G]
        n = len(gr); na, ne = gr.count('abut'), gr.count('encase')
        cl = [v['vessels'][vn]['contact_len'] for v in cuff.values() if v.get('vessels', {}).get(vn, {}).get('n_contact_st', 0) > 0]
        rows = [r for c in G for r in (raw[c]['v'].get(vn, {}).get('rows') or [])]
        nar = {}
        for nm, lo, hi in (('c1_90', 0, 90), ('c91_180', 90, 180), ('c180', 180, 361)):
            per_pair = []
            for c in G:
                rr = [x[1] for x in (raw[c]['v'].get(vn, {}).get('rows') or []) if lo < x[0] <= hi and np.isfinite(x[1])]
                if len(rr) >= 3: per_pair.append(float(np.median(rr)))
            ci = boot_ci(per_pair)
            st = [x[1] for x in rows if lo < x[0] <= hi and np.isfinite(x[1])]
            nar[nm] = dict(pair_median_ratio=ci, n_stations=len(st),
                           station_quantiles=[float(v) for v in np.percentile(st, Q21)] if len(st) >= 20 else None,
                           apply=bool(ci['hi'] is not None and ci['hi'] < 1.0 and ci['n'] >= MIN_PAIRS))
        enc_pairs = [c for c in G if G[c][vn][0] == 'encase']
        ends = [raw[c]['v'][vn].get('ends_in_tumour') for c in enc_pairs if raw[c]['v'][vn].get('ends_in_tumour') is not None]
        res['vessel'][vn] = dict(
            contact=wilson(na + ne, n), abut=wilson(na, n), encase=wilson(ne, n),
            contact_len_mm=dict(n=len(cl), quantiles=[float(v) for v in np.percentile(cl, Q21)] if cl else None),
            cuff_att_ge5=summ[vn]['cuff_att_ge5'], cuff_det_ge5=summ[vn]['cuff_det_ge5'], cuff_att_ge10=summ[vn]['cuff_att_ge10'],
            contact_len_median_ci=summ[vn]['contact_len'], shell_c=summ[vn]['shell_c'], shell_thin_c=summ[vn]['shell_thin_c'],
            r_contact_over_far=summ[vn]['r_contact_over_far'], cuff_st_frac=summ[vn]['cuff_st_frac'],
            branch_end_inside=wilson(sum(1 for e in ends if e and e > 0), len(ends)), narrowing=nar,
            emax_quantiles=[float(v) for v in np.percentile([G[c][vn][1] for c in G if G[c][vn][1] > 0], Q21)] if na + ne else None)
    cells, locs = {}, {}
    big = {}
    for r in cal:
        if r['case'] not in big or r['ml'] > big[r['case']]['ml']: big[r['case']] = r
    # r_contact / r_far per vessel x grade (same cuff_analysis code as the C7 cohort gate)
    for vn in VN:
        def rr(cases):
            P_ = [cuff[c]['vessels'][vn] for c in cases if c in cuff and cuff[c].get('vessels', {}).get(vn, {}).get('n_contact_st', 0) > 0]
            P_ = [r for r in P_ if r.get('r_contact') and r.get('r_far')]
            x = [r['r_contact'] / r['r_far'] for r in P_]
            return dict(n=len(x), median_ci=boot_ci(x), quantiles=[float(v) for v in np.percentile(x, Q21)] if len(x) >= 10 else None,
                        r_contact_mm=boot_ci([r['r_contact'] for r in P_]), r_far_mm=boot_ci([r['r_far'] for r in P_]))
        d = {gr: rr([c for c in G if G[c][vn][0] == gr]) for gr in ('abut', 'encase')}
        d['any_contact'] = rr(list(G))
        d['no_prior_grade'] = rr([c for c in cuff if c not in G])
        if vn == 'veins':
            d['by_location'] = {loc: rr([c for c in G if c in big and big[c].get('loc') == loc]) for loc in ('head', 'body', 'tail')}
        res['vessel'][vn]['r_contact_over_far_by_grade'] = d
    for c in G:
        if c in vol:
            cells.setdefault(geometry_cell(G[c]), []).append(vol[c])
            locs.setdefault(geometry_cell(G[c]), []).append(big[c].get('loc'))
    for k, v in sorted(cells.items()):
        res['size'][k] = dict(n=len(v), quantiles_ml=[float(x) for x in np.percentile(v, Q21)],
                              loc_largest_lesion={l: locs[k].count(l) for l in ('head', 'body', 'tail', 'other', 'outside')})
    res['any_contact'] = wilson(sum(1 for c in G if geometry_cell(G[c]) != 'none'), len(G))
    res['any_contact_cuff_shell'] = summ['any_vessel']
    Path(out).write_text(json.dumps(res, indent=1))
    L = []
    for vn in VN:
        for gr, x in res['vessel'][vn]['r_contact_over_far_by_grade'].items():
            if gr == 'by_location':
                for loc, y in x.items():
                    L.append('r_c/r_f %-5s loc %-6s n=%3d median %s [%s, %s] r_contact %s r_far %s mm' % (
                        vn, loc, y['n'], _r(y['median_ci']['est']), _r(y['median_ci']['lo']), _r(y['median_ci']['hi']), _r(y['r_contact_mm']['est']), _r(y['r_far_mm']['est'])))
                continue
            L.append('r_c/r_f %-5s %-14s n=%3d median %s [%s, %s] r_contact %s r_far %s mm' % (
                vn, gr, x['n'], _r(x['median_ci']['est']), _r(x['median_ci']['lo']), _r(x['median_ci']['hi']), _r(x['r_contact_mm']['est']), _r(x['r_far_mm']['est'])))
    RCF = L
    L = ['GEOMETRY TARGETS (TRAIN, n=%d cases with prior_encase output; cuff descriptors n=%d)' % (len(G), len(cuff)),
         'any contact (E_max tau2 > 0): %s' % res['any_contact']]
    for vn in VN:
        v = res['vessel'][vn]
        L.append('%-5s contact %s abut %s encase %s | contact_len med %s | att>=5 %.3f det>=5 %.3f | branch-end %s | shell c %s | r_c/r_f %s'
                 % (vn, v['contact']['k'], v['abut']['k'], v['encase']['k'],
                    None if not v['contact_len_mm']['quantiles'] else round(v['contact_len_mm']['quantiles'][10], 1),
                    v['cuff_att_ge5']['p'], v['cuff_det_ge5']['p'], (v['branch_end_inside']['k'], v['branch_end_inside']['n']),
                    v['shell_c']['est'], v['r_contact_over_far']['est']))
        for nm, x in v['narrowing'].items():
            L.append('      narrowing %-8s pairs %3d median %s [%s, %s] stations %d apply=%s' % (
                nm, x['pair_median_ratio']['n'], _r(x['pair_median_ratio']['est']), _r(x['pair_median_ratio']['lo']),
                _r(x['pair_median_ratio']['hi']), x['n_stations'], x['apply']))
    for k, v in res['size'].items():
        L.append('size %-14s n=%4d median %.2f ml q10 %.2f q90 %.2f' % (k, v['n'], v['quantiles_ml'][10], v['quantiles_ml'][2], v['quantiles_ml'][18]))
    L += RCF
    Path(out).with_suffix('.txt').write_text('\n'.join(L) + '\n')
    print('\n'.join(L))


def _r(x):
    return None if x is None else round(x, 3)


if __name__ == '__main__':
    main(sys.argv[1])
