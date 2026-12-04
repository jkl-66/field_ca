import json
import numpy as np

import sys


def arr(m, tum, nor):
    ts = np.array([c['models'][m]['score'] for c in tum]); tt = np.array([c['models'][m]['touch'] for c in tum])
    ns = np.array([c['models'][m]['score'] for c in nor]); tiny_i = np.array([c['total_ml'] < 0.5 for c in tum])
    return ts, tt, ns, tiny_i


def at_spec(ts, tt, ns, spec):
    thr = np.quantile(ns, spec, method='higher')
    return float(np.mean((ts > thr) & tt)), float(np.mean(ns <= thr)), float(thr)


def main(path='REFCMP_CAND.json'):
    J = json.load(open(path))['cases']   # ref_metrics.py collect output
    tum = [c for c in J if c['set'] == 'tumour']; nor = [c for c in J if c['set'] == 'normal']
    rng = np.random.default_rng(0)
    for m in ('REF', 'BASEA', 'C0', 'S7a', 'S7b', 'SOUP7'):
        ts, tt, ns, ti = arr(m, tum, nor)
        out = []
        for spec in (0.80, 0.90, 0.95):
            s, rs, thr = at_spec(ts, tt, ns, spec)
            st = at_spec(ts[ti], tt[ti], ns, spec)[0]
            b = []
            for _ in range(1000):
                i = rng.integers(0, len(ts), len(ts)); j = rng.integers(0, len(ns), len(ns))
                b.append(at_spec(ts[i], tt[i], ns[j], spec)[0])
            out.append('spec %.0f%% (actual %.3f, vol > %.3f ml): sens %.3f [%.2f, %.2f], tiny %d/19' % (spec * 100, rs, thr, s, *np.percentile(b, [2.5, 97.5]), round(st * 19)))
        print(m, '\n   ' + '\n   '.join(out))


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'REFCMP_CAND.json')
