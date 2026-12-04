"""Aggregate prior_encase.py -> ENCASE_PRIOR.json (sampling tables for synth_v8) + text report.
usage: prior_encase_report.py PRIOR_RAW.json ENCASE_PRIOR.json"""
import json
import sys
import numpy as np

V = ('CA', 'SMA', 'veins')
CLS = (('c1_90', 0, 90), ('c91_180', 90, 180), ('c180', 180, 361))


def main(raw_path, out_path):
    R = {k: v for k, v in json.load(open(raw_path)).items() if v.get('status') == 'OK'}
    prior = dict(source='prior_encase.py on MANIFEST real_train (872), tau 2 mm, angle_sdf iso=1', n_cases=len(R), vessel={})
    print('TRAIN cases', len(R), 'with tumour', sum(v['tumour_ml'] > 0 for v in R.values()))
    for v in V:
        pairs = [r['v'][v] for r in R.values() if v in r['v'] and 'emax' in r['v'][v] and r['v'][v]['emax'] > 0]
        rows = np.array([x for p in pairs for x in p['rows']]) if pairs else np.zeros((0, 3))
        em = np.array([p['emax'] for p in pairs])
        lc = np.array([p['long_contact_mm'] for p in pairs])
        l180 = np.array([p['long_gt180_mm'] for p in pairs if p['emax'] > 180])
        ends = [p['ends_in_tumour'] for p in pairs if p['emax'] > 180]
        cuffs = [p['cuff'] for p in pairs if p.get('cuff') and p['cuff'].get('n', 0) >= 20]
        print('\n==', v, 'contact pairs', len(pairs), ' E_max >180:', int((em > 180).sum()))
        if len(em):
            print('   E_max quantiles 10/25/50/75/90: %s' % np.round(np.percentile(em, [10, 25, 50, 75, 90])).tolist())
            print('   contact extent mm median %.1f [q25 %.1f, q75 %.1f]; >180 extent (encased pairs) median %.1f' % (
                np.median(lc), *np.percentile(lc, [25, 75]), np.median(l180) if len(l180) else float('nan')))
            print('   encased pairs with a branch ending inside the tumour: %d / %d' % (sum(e > 0 for e in ends), len(ends)))
        if cuffs:
            print('   0-3 mm cuff outside the contact wall: tumour %.2f  pancreas %.2f  other(fat/unlabelled) %.2f (median of %d pairs)' % (
                np.median([c['tumour'] for c in cuffs]), np.median([c['pancreas'] for c in cuffs]), np.median([c['other'] for c in cuffs]), len(cuffs)))
        cls = {}
        for nm, lo, hi in CLS:
            m = (rows[:, 0] > lo) & (rows[:, 0] <= hi) if len(rows) else np.zeros(0, bool)
            x = rows[m, 1] if len(rows) else np.zeros(0)
            if len(x):
                print('   narrowing %-8s stations %5d  median %.2f [q25 %.2f, q75 %.2f]  <0.8: %4.1f%%' % (
                    nm, len(x), np.median(x), *np.percentile(x, [25, 75]), 100 * (x < 0.8).mean()))
            cls[nm] = dict(n=int(len(x)), quantiles=np.percentile(x, np.arange(0, 101, 5)).round(4).tolist() if len(x) >= 20 else None)
        prior['vessel'][v] = dict(n_pairs=len(pairs), n_encased=int((em > 180).sum()),
                                  emax_quantiles=np.percentile(em, np.arange(0, 101, 5)).round(1).tolist() if len(em) else None,
                                  contact_extent_mm_quantiles=np.percentile(lc, np.arange(0, 101, 5)).round(2).tolist() if len(lc) else None,
                                  narrowing=cls, encased_with_end_in_tumour=[sum(e > 0 for e in ends), len(ends)],
                                  cuff_median=dict(tumour=float(np.median([c['tumour'] for c in cuffs])) if cuffs else None,
                                                   pancreas=float(np.median([c['pancreas'] for c in cuffs])) if cuffs else None,
                                                   other=float(np.median([c['other'] for c in cuffs])) if cuffs else None, n=len(cuffs)))
    json.dump(prior, open(sys.argv[2], 'w'), indent=1)
    print('\nwritten', sys.argv[2])


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
