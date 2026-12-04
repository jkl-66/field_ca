"""Paired comparison of two fine-tuned arms on the same TEST + NORMAL cases (outputs of scripts/eval_patient.py).
For every metric of eval_patient.allm (AUC, sensitivity, specificity, sens@90 / @95 % specificity overall and per size
stratum tiny / small / large): value per arm and the difference B - A with a 1000-sample PAIRED bootstrap CI (the same
resampled tumour and normal cases for both arms; thresholds re-derived per arm and replicate).
usage: eval_compare.py PATIENT_A.json PATIENT_B.json OUT.json [NAME_A NAME_B]"""
import json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_patient import allm  # noqa: E402


def main(a, b, out, na='FT_REAL', nb='FT_SYN'):
    A = {c['case_id']: c for c in json.loads(Path(a).read_text())['cases']}
    B = {c['case_id']: c for c in json.loads(Path(b).read_text())['cases']}
    ids = sorted(set(A) & set(B))
    tum = [i for i in ids if A[i]['set'] == 'tumour']; nor = [i for i in ids if A[i]['set'] == 'normal']
    pa, pb = allm([A[i] for i in ids]), allm([B[i] for i in ids])
    rng = np.random.default_rng(0); d = {k: [] for k in pa}
    for _ in range(1000):
        s = [tum[j] for j in rng.integers(0, len(tum), len(tum))] + [nor[j] for j in rng.integers(0, len(nor), len(nor))]
        ra, rb = allm([A[i] for i in s]), allm([B[i] for i in s])
        for k in pa: d[k].append(rb[k] - ra[k])
    res = dict(arms=[na, nb], n_tumour=len(tum), n_normal=len(nor), paired_cases=len(ids),
               metrics={k: {na: pa[k], nb: pb[k], 'diff': pb[k] - pa[k], 'diff_ci95': [float(x) for x in np.nanpercentile(d[k], [2.5, 97.5])]} for k in pa})
    Path(out).write_text(json.dumps(res, indent=1, default=float))
    print('%-14s %8s %8s %8s  %s' % ('metric', na, nb, 'diff', 'paired 95% CI'))
    for k, v in res['metrics'].items():
        print('%-14s %8.3f %8.3f %+8.3f  [%+.3f, %+.3f]' % (k, v[na], v[nb], v['diff'], *v['diff_ci95']))


if __name__ == '__main__':
    main(*sys.argv[1:])
