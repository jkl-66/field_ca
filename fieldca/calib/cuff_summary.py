"""Summarise cuff_analysis outputs -> cuff/CUFF_SUMMARY.json + cuff/CUFF_REPORT.txt (GEN_V9_TUBE, 2026-12-02).
CIs: case bootstrap (1000, seed 0) of the mean of per-case values; prevalences: Wilson 95 %.
usage: python -m fieldca.calib.cuff_summary [CUFF_DIR]   (CUFF_DIR holds CUFF_{TEST,TRAIN_*,SYN}.json; default ./cuff)
Library use: cohort(cases, label) / test_groups(cases) have no side effects; main(cuff_dir) writes the two files."""
import json, glob, sys
from pathlib import Path
import numpy as np

rng = np.random.default_rng(0)
VN = ('CA', 'SMA', 'veins')


def load(B, pat):
    c = {}
    for f in sorted(glob.glob(str(Path(B) / pat))):
        c.update(json.load(open(f))['cases'])
    return c


def boot(x, stat=np.mean):
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], float)
    if len(x) == 0: return dict(n=0)
    bs = [stat(x[rng.integers(0, len(x), len(x))]) for _ in range(1000)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return dict(n=int(len(x)), est=round(float(stat(x)), 3), lo=round(float(lo), 3), hi=round(float(hi), 3))


def pooled_median(lists):
    """Median of the pooled values with a case-bootstrap CI."""
    lists = [np.asarray(l, float) for l in lists if l is not None and len(l)]
    if not lists: return dict(n=0)
    allv = np.concatenate(lists)
    bm, b9 = [], []
    for _ in range(1000):
        v = np.concatenate([lists[i] for i in rng.integers(0, len(lists), len(lists))])
        bm.append(np.median(v)); b9.append(np.percentile(v, 90))
    return dict(n_cases=len(lists), n=int(len(allv)), median=round(float(np.median(allv)), 2),
                median_ci=[round(float(x), 2) for x in np.percentile(bm, [2.5, 97.5])],
                q90=round(float(np.percentile(allv, 90)), 2), q90_ci=[round(float(x), 2) for x in np.percentile(b9, [2.5, 97.5])])


def wilson(k, n):
    if n == 0: return dict(k=k, n=n)
    p = k / n; zz = 1.96; d = 1 + zz * zz / n
    c = (p + zz * zz / (2 * n)) / d; h = zz * np.sqrt(p * (1 - p) / n + zz * zz / (4 * n * n)) / d
    return dict(k=k, n=n, p=round(p, 3), lo=round(c - h, 3), hi=round(c + h, 3))


def fmt(d):
    if not d or d.get('n', 0) == 0 and 'k' not in d and 'n_cases' not in d: return 'n/a'
    if 'est' in d: return '%.2f [%.2f, %.2f] (n=%d)' % (d['est'], d['lo'], d['hi'], d['n'])
    if 'k' in d: return '%d/%d = %.2f [%.2f, %.2f]' % (d['k'], d['n'], d.get('p', 0), d.get('lo', 0), d.get('hi', 0)) if d['n'] else '0/0'
    if 'median' in d: return 'med %.1f [%.1f, %.1f], q90 %.1f [%.1f, %.1f] (%d st, %d cases)' % (
        d['median'], *d['median_ci'], d['q90'], *d['q90_ci'], d['n'], d['n_cases'])
    return str(d)


def ok(cs):
    return {k: v for k, v in cs.items() if v.get('status') == 'OK'}


def cohort(cs, label):
    """Cuff descriptors on GT tumour per vessel."""
    cs = ok(cs); res = {'n_cases_tumour': len(cs)}
    anyc = [k for k, v in cs.items() if any(v.get('vessels', {}).get(vn, {}).get('n_contact_st', 0) > 0 for vn in VN)]
    att = [k for k in anyc if any(cs[k]['vessels'].get(vn, {}).get('beyond_att_max', 0) >= 5 for vn in VN)]
    anyl = [k for k in anyc if any(max(cs[k]['vessels'].get(vn, {}).get('beyond_att_max', 0), cs[k]['vessels'].get(vn, {}).get('beyond_det_max', 0)) >= 5 for vn in VN)]
    res['any_vessel'] = dict(contact_cases=len(anyc), cuff_att_ge5=wilson(len(att), len(anyc)), cuff_any_ge5=wilson(len(anyl), len(anyc)))
    for vn in VN:
        R = [(k, v['vessels'][vn]) for k, v in cs.items() if v.get('vessels', {}).get(vn, {}).get('n_contact_st', 0) > 0]
        refs = {k: cs[k]['ref'] for k, _ in R}
        def cval(k, r, key):
            hc, hf = refs[k]['core_HU'], refs[k]['fat_HU']; h = r.get(key)
            return (h - hc) / (hf - hc) if None not in (h, hc, hf) and abs(hf - hc) > 1 else None
        bl = [r['beyond_att_max'] for _, r in R if r['beyond_att_max'] >= 5]
        res[vn] = dict(
            contact_cases=len(R),
            cuff_att_ge5=wilson(sum(r['beyond_att_max'] >= 5 for _, r in R), len(R)),
            cuff_det_ge5=wilson(sum(r['beyond_det_max'] >= 5 for _, r in R), len(R)),
            cuff_att_ge10=wilson(sum(r['beyond_att_max'] >= 10 for _, r in R), len(R)),
            beyond_len_if_ge5=dict(n=len(bl), median=round(float(np.median(bl)), 1) if bl else None, q90=round(float(np.percentile(bl, 90)), 1) if bl else None),
            contact_len=boot([r['contact_len'] for _, r in R], np.median),
            thick_all_st=pooled_median([r['thick_st'] for _, r in R]),
            thick_cuff_st=pooled_median([r['thick_cuff_st'] for _, r in R]),
            cuff_st_frac=boot([r['n_cuff_st'] / max(1, r['n_contact_st']) for _, r in R]),
            shell_minus_fat_HU=boot([r['shell_HU'] - refs[k]['fat_HU'] for k, r in R if r.get('shell_HU') is not None and refs[k]['fat_HU'] is not None]),
            core_minus_fat_HU=boot([refs[k]['core_HU'] - refs[k]['fat_HU'] for k, r in R if refs[k]['core_HU'] is not None and refs[k]['fat_HU'] is not None]),
            shell_c=boot([cval(k, r, 'shell_HU') for k, r in R]),
            shell_thin_c=boot([cval(k, r, 'shell_thin_HU') for k, r in R if r.get('n_shell_thin', 0) >= 10]),
            r_contact_over_far=boot([r['r_contact'] / r['r_far'] for _, r in R if r.get('r_contact') and r.get('r_far')], np.median))
    return res


def test_groups(cs):
    cs = ok(cs); out = {}
    tot = {g: sum(v.get('groups', {}).get(g, {}).get('n', 0) for v in cs.values()) for g in ('miss', 'miss_bg', 'miss_panc', 'hit', 'predvessel', 'all')}
    tot.update({'miss|' + vn: sum(v.get('groups', {}).get('miss|' + vn, {}).get('n', 0) for v in cs.values()) for vn in VN})
    tot.update({'hit|' + vn: sum(v.get('groups', {}).get('hit|' + vn, {}).get('n', 0) for v in cs.values()) for vn in VN})
    out['voxels'] = tot
    out['cases_with_miss'] = sum(v.get('groups', {}).get('miss', {}).get('n', 0) > 0 for v in cs.values())
    out['cases_with_hit'] = sum(v.get('groups', {}).get('hit', {}).get('n', 0) > 0 for v in cs.values())
    keys = ('c', 'dHU_core', 'dHU_fat', 'dv_med', 'depth_med', 'depth_q90', 'thin_frac', 'cuffst_frac', 'beyond_med', 'beyond_ge5_frac')
    for sub in [''] + ['|' + vn for vn in VN]:
        blk = {}
        for g in ('miss', 'hit', 'miss_bg', 'miss_panc'):
            gg = [v['groups'][g + sub] for v in cs.values() if v.get('groups', {}).get(g + sub, {}).get('n', 0) >= 10]
            blk[g] = {k: boot([x.get(k) for x in gg]) for k in keys}
        pair = [(v['groups']['miss' + sub], v['groups']['hit' + sub]) for v in cs.values()
                if v.get('groups', {}).get('miss' + sub, {}).get('n', 0) >= 10 and v['groups'].get('hit' + sub, {}).get('n', 0) >= 10]
        blk['miss_minus_hit_paired'] = {k: boot([a[k] - b[k] for a, b in pair if a.get(k) is not None and b.get(k) is not None]) for k in keys}
        out['groups' + (sub or '|all')] = blk
    # over-draw
    ov = [v['ov_vein'] for v in cs.values() if v.get('ov_vein', {}).get('n', 0) >= 20 and 'd_gtvein_med' in v['ov_vein']]
    ovs = [o for o in ov if o.get('shift_near') is not None and o.get('shift_far') is not None]
    ovids = {k for k, v in cs.items() if v.get('ov_vein', {}).get('n', 0) >= 20}
    nonov = [v['vessels']['veins'] for k, v in cs.items() if k not in ovids and v.get('vessels', {}).get('veins', {}).get('r_contact') and v['vessels']['veins'].get('r_far')]
    out['overdraw'] = dict(
        cases=len(ov), voxels=sum(o['n'] for o in ov),
        d_gtvein_med=boot([o['d_gtvein_med'] for o in ov], np.median), d_gtvein_q90=boot([o['d_gtvein_q90'] for o in ov], np.median),
        frac_le2=boot([o['frac_le2'] for o in ov]), frac_le1=boot([o['frac_le1'] for o in ov]),
        shift_near=boot([o['shift_near'] for o in ovs], np.median), shift_far=boot([o['shift_far'] for o in ovs], np.median),
        shift_near_minus_far=boot([o['shift_near'] - o['shift_far'] for o in ovs], np.median),
        gt_r_near_over_far=boot([o['gt_r_near'] / o['gt_r_far'] for o in ov if o.get('gt_r_near') and o.get('gt_r_far')], np.median),
        nonov_vein_contact_r_contact_over_far=boot([r['r_contact'] / r['r_far'] for r in nonov], np.median),
        pred_r_near_over_gt_r_near=boot([o['pred_r_near'] / o['gt_r_near'] for o in ov if o.get('pred_r_near') and o.get('gt_r_near')], np.median))
    return out


def main(B):
    B = Path(B)
    T, S, TR = load(B, 'CUFF_TEST.json'), load(B, 'CUFF_SYN.json'), load(B, 'CUFF_TRAIN_*.json')
    err = {n: sum(v.get('status') == 'ERROR' for v in c.values()) for n, c in (('test', T), ('syn', S), ('train', TR))}
    summ = dict(n=dict(test=len(T), syn=len(S), train=len(TR)), errors=err,
                syn_host_tumour_cases=sum((v.get('host_tumour_vox') or 0) > 0 for v in S.values()),
                test_groups=test_groups(T), cohort=dict(TRAIN=cohort(TR, 'train'), TEST_GT=cohort(T, 'test'), SYN_C6=cohort(S, 'syn')))
    (B / 'CUFF_SUMMARY.json').write_text(json.dumps(summ, indent=1, default=float))
    L = []
    tg = summ['test_groups']
    L.append('CUFF REPORT (GEN_V9_TUBE/cuff, 2026-12-02). n: %s errors: %s; syn host-tumour cases (excluded voxels): %d' % (summ['n'], err, summ['syn_host_tumour_cases']))
    L.append('\n== 1. TEST 151: GT tumour shell (<=2 mm from CA/SMA/veins wall), by BASEA_notta label ==')
    L.append('voxels: ' + json.dumps(tg['voxels']))
    L.append('cases with miss %d, with hit %d. Per-case values (groups with >=10 vox), mean [95%% CI] (n cases):' % (tg['cases_with_miss'], tg['cases_with_hit']))
    for sub in ('|all', '|CA', '|SMA', '|veins'):
        blk = tg['groups' + sub]
        L.append('-- vessel %s' % sub[1:])
        for k in ('c', 'dHU_core', 'dHU_fat', 'dv_med', 'depth_med', 'depth_q90', 'thin_frac', 'cuffst_frac', 'beyond_med', 'beyond_ge5_frac'):
            L.append('  %-15s miss %-28s hit %-28s miss-hit(paired) %s' % (k, fmt(blk['miss'][k]), fmt(blk['hit'][k]), fmt(blk['miss_minus_hit_paired'][k])))
        if sub == '|all':
            for k in ('c', 'depth_med'):
                L.append('  %-15s miss_bg %-28s miss_panc %s' % (k, fmt(blk['miss_bg'][k]), fmt(blk['miss_panc'][k])))
    L.append('  (c = (HU - core)/(fat - core): 0 tumour-core-like, 1 fat-like; depth = radial tumour thickness at the wall point, mm;'
             ' thin_frac = share outside the 3 mm-opened main mass; cuffst_frac = share on cuff-only stations; beyond = run length beyond main mass, mm)')
    L.append('\n== 2/3. Cuff descriptors on GT tumour: TRAIN 872 vs TEST GT vs SYN C6 (88 in FTV8_ROOT_V1) ==')
    for name in ('TRAIN', 'TEST_GT', 'SYN_C6'):
        c = summ['cohort'][name]
        L.append('-- %s: tumour cases %d; any-vessel contact %d; attached cuff >=5 mm %s; any cuff >=5 mm %s' % (
            name, c['n_cases_tumour'], c['any_vessel']['contact_cases'], fmt(c['any_vessel']['cuff_att_ge5']), fmt(c['any_vessel']['cuff_any_ge5'])))
        for vn in VN:
            v = c[vn]
            L.append('   %-5s contact %3d | att cuff>=5mm %s | det>=5 %s | att>=10 %s | len if>=5 %s' % (
                vn, v['contact_cases'], fmt(v['cuff_att_ge5']), fmt(v['cuff_det_ge5']), fmt(v['cuff_att_ge10']), v['beyond_len_if_ge5']))
            L.append('         thick all-contact st: %s' % fmt(v['thick_all_st']))
            L.append('         thick cuff-only st:   %s' % fmt(v['thick_cuff_st']))
            L.append('         shell-fat HU %s | core-fat HU %s | shell c %s | thin-shell c %s | contact len (median) %s | r_contact/r_far %s' % (
                fmt(v['shell_minus_fat_HU']), fmt(v['core_minus_fat_HU']), fmt(v['shell_c']), fmt(v['shell_thin_c']), fmt(v['contact_len']), fmt(v['r_contact_over_far'])))
    o = tg['overdraw']
    L.append('\n== 4. Over-drawn vein voxels (pred vein & GT tumour, cases >=20 vox) ==')
    L.append('cases %d, voxels %d; distance to GT vein wall: per-case median %s, per-case q90 %s; frac<=1mm %s; frac<=2mm %s' % (
        o['cases'], o['voxels'], fmt(o['d_gtvein_med']), fmt(o['d_gtvein_q90']), fmt(o['frac_le1']), fmt(o['frac_le2'])))
    L.append('pred-vs-GT vein centreline offset: near over-draw %s, far (>20 mm from tumour) %s, near-far %s' % (
        fmt(o['shift_near']), fmt(o['shift_far']), fmt(o['shift_near_minus_far'])))
    L.append('GT vein radius near/far: OV cases %s vs other vein-contact cases (contact/far) %s; pred/GT radius near over-draw %s' % (
        fmt(o['gt_r_near_over_far']), fmt(o['nonov_vein_contact_r_contact_over_far']), fmt(o['pred_r_near_over_gt_r_near'])))
    (B / 'CUFF_REPORT.txt').write_text('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path('cuff'))
