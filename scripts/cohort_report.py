"""Cohort report and gate of a generation run (scripts/launch.sh stage 'gate'). Writes RUN/COHORT_REPORT.json and prints
  1. the placement table: one row per planned slot (category, class, phase, host, volume, vessel states, grow / render / QC
     status, failed hard checks);
  2. the cohort gate vs TRAIN (fieldca.gen.qc_c7.cohort_gate -> RUN/COHORT_GATE.json).
Profile v1: the cohort gate is REPORT ONLY. The hard rules (no holes, label = image extent, image-level target, ...) are per
case in RUN/QC_CASES.json; a case failing any of them is never exported. This script exits non-zero only if a case marked
as passing has a failed hard check (inconsistent QC) or if no case passed QC (nothing to export).
Profile c: same report; the gate's CI-overlap rows are printed for review (decision by the reviewer, not automatic).
usage: cohort_report.py RUN [--profile v1|c]"""
import json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fieldca import site  # noqa: E402

HARD_KEY_RULES = ('no_holes_ok', 'extent_inside_ok', 'extent_outside_ok', 'image_target_ok')   # the hard rules named for v1


def main():
    run = Path(sys.argv[1])
    prof = sys.argv[sys.argv.index('--profile') + 1] if '--profile' in sys.argv else 'v1'
    plan = json.loads((run / 'PLAN.json').read_text())
    qc = {r['case']: r for r in json.loads((run / 'QC_CASES.json').read_text())} if (run / 'QC_CASES.json').exists() else {}
    rows = []
    for s in plan['slots']:
        sid = 'S%04d' % s['slot']; rej = run / 'rejected' / (sid + '.json')
        found = sorted((run / 'cases').glob(sid + '_*')) if (run / 'cases').exists() else []   # case dirs: S####_<host>
        d = found[0] if found else run / 'cases' / sid
        r = dict(slot=sid, cat=s['cat'], cls=s['att_class'], phase=s['phase'])
        if (d / 'meta_v2.json').exists():
            m = json.loads((d / 'meta_v2.json').read_text())
            meas = m.get('measured_final') or m.get('measured') or {}
            r.update(grow='accepted', host=m.get('host'), ml=round((m.get('shape') or {}).get('volume_ml') or 0, 2),
                     vessels={k: v.get('state') for k, v in meas.items() if isinstance(v, dict)},
                     render='done' if (d / 'render_v2.json').exists() else 'missing')
            q = qc.get(d.name)
            if q is None:
                r['qc'] = 'not run'
            else:
                r['qc'] = 'PASS' if q['pass'] else 'FAIL'
                r['failed'] = [k for k in q.get('hard_checks', []) if q['checks'].get(k) is False]
        elif rej.exists():
            r.update(grow='rejected', reason=json.loads(rej.read_text()).get('reason'))
        else:
            r.update(grow='not run')
        rows.append(r)
    print('PLACEMENT TABLE  (%s, profile %s)' % (run, prof))
    print('%-6s %-18s %-6s %-13s %-12s %7s %-6s %-5s %s' % ('slot', 'category', 'class', 'phase', 'host', 'ml', 'render', 'qc', 'vessels / failed / reason'))
    for r in rows:
        tail = (' '.join('%s:%s' % kv for kv in sorted((r.get('vessels') or {}).items()) if kv[1] not in (None, 'absent', 'far'))
                + ('  FAILED ' + ','.join(r['failed']) if r.get('failed') else '') + ('  ' + str(r['reason']) if r.get('reason') else ''))
        print('%-6s %-18s %-6s %-13s %-12s %7s %-6s %-5s %s' % (r['slot'], r['cat'], r['cls'], r['phase'], r.get('host', '-'),
              r.get('ml', '-'), r.get('render', '-'), r.get('qc', r['grow']), tail))
    n = dict(planned=len(rows), grown=sum(r['grow'] == 'accepted' for r in rows), rejected=sum(r['grow'] == 'rejected' for r in rows),
             rendered=sum(r.get('render') == 'done' for r in rows), qc_pass=sum(r.get('qc') == 'PASS' for r in rows),
             qc_fail=sum(r.get('qc') == 'FAIL' for r in rows))
    fails = {}
    for r in rows:
        for k in r.get('failed', []): fails[k] = fails.get(k, 0) + 1
    print('COUNTS', json.dumps(n), ' failed hard checks:', json.dumps(fails))
    gate, gerr = None, None
    try:
        from fieldca.gen.qc_c7 import cohort_gate
        att = json.loads(site.inp('attenuation_calib').read_text()); geo = json.loads(site.inp('geometry_targets').read_text())
        w = {d.name: json.loads((d / 'meta_v2.json').read_text())['slot'].get('sampling_weight', 1.0)
             for d in (run / 'cases').glob('S*') if (d / 'meta_v2.json').exists()}
        res = cohort_gate(run, att, geo, w)
        gate = {k: v for k, v in res['rows'].items()}
        print('COHORT GATE vs TRAIN (report only)')
        for k, v in gate.items():
            if isinstance(v, dict):
                print('  %-44s syn %-28s train %-28s ci_overlap %s' % (k, json.dumps(v.get('syn'), default=float)[:28],
                      json.dumps(v.get('train'), default=float)[:28], v.get('ci_overlap')))
    except Exception as e:      # report only: a gate that cannot be computed (e.g. too few cases) is logged, not fatal
        gerr = '%s: %s' % (type(e).__name__, e); print('COHORT GATE not computed:', gerr)
    bad = [r['slot'] for r in rows if r.get('qc') == 'PASS' and set(r.get('failed', [])) & set(HARD_KEY_RULES)]
    verdict = 'FAIL' if (bad or n['qc_pass'] == 0) else 'CONTINUE'
    why = ('inconsistent QC: %s' % bad) if bad else ('no case passed QC' if n['qc_pass'] == 0 else
           'report only; cases failing a hard rule are excluded at export')
    (run / 'COHORT_REPORT.json').write_text(json.dumps(dict(profile=prof, counts=n, failed_hard_checks=fails, placement=rows,
                                                             gate=gate, gate_error=gerr, verdict=verdict, why=why), indent=1, default=float))
    print('VERDICT', verdict, '-', why)
    sys.exit(0 if verdict == 'CONTINUE' else 1)


if __name__ == '__main__':
    main()
