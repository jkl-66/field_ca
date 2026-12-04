"""[build_v8_root_edge.py, 2026-11-29: copy of build_v8_root.py; source = the edge-model renders (synth_v8_edge.py, compose
edge_v8_real_tp_tf) in GEN_V8/fix_edge/final95; fat-in-label gate recalibrated on REAL TRAIN fat-interface lesions
(vessel_fat_ref_v8.py: q95 0.060, same operator); other gate values unchanged]
Build fine-tune root: 872 real (unchanged) + synth_v8 encasement cases. Uniform case sampling
(original PanVasc recipe, identical to the new110 / synthv2 arms). Only MANIFEST synthetic rows and the manifest hash
change. A render-QC gate drops cases whose calibration or texture statistics are off; every drop is logged."""
import hashlib, json, shutil
from collections import Counter
from pathlib import Path

import sys
from fieldca import site as _site
from fieldca.qc.render_gate import QC
SRC = _site.inp('panvasc_manifest').parent


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for blk in iter(lambda: f.read(8 << 20), b''):
            h.update(blk)
    return h.hexdigest()


def dump(o):
    return (json.dumps(o, indent=2, sort_keys=True) + chr(10)).encode()


from fieldca.qc.render_gate import qc_fail  # noqa: E402


def main(GEN, ROOT):
    """GEN: edge-rendered run (e.g. <work>/fix_edge/final95); ROOT: new fine-tune root (must not exist)."""
    GEN, ROOT = Path(GEN), Path(ROOT)
    ROOT.mkdir(exist_ok=False)
    old_bytes = (SRC / 'MANIFEST.json').read_bytes()
    old_sha = hashlib.sha256(old_bytes).hexdigest()
    man = json.loads(old_bytes)
    rows, dropped = [], {}
    for d in sorted((GEN / 'cases').glob('S*')):
        if not (d / 'render_v2.json').exists():
            dropped[d.name] = 'not rendered'; continue
        r = json.loads((d / 'render_v2.json').read_text())
        why = qc_fail(r)
        if why:
            dropped[d.name] = why; continue
        m = json.loads((d / 'meta_v2.json').read_text())
        ct, lab = d / 'ct_v2.nii.gz', d / 'label_v2.nii.gz'
        assert sha(ct) == r['ct_v2_sha256'], d.name
        rows.append(dict(case_id="V8_" + d.name, ct=str(ct), ct_sha256=r['ct_v2_sha256'], label=str(lab),
                         label_sha256=sha(lab), host_case_id=m['host'], donor_case_ids=[], kind=m['slot']['kind'],
                         target=m['slot']['target'], depth=m['slot']['depth'], category=m['slot']['cat'],
                         tumor_ml=m['shape']['volume_ml'], delta_target=r['calibration']['delta_target'],
                         region=m['slot'].get('region'), host_phase=m['slot'].get('host_phase'), core_hu_target=r.get('core_hu_target'),
                         source_generator='synth_v8.py (%s) + synth_v8_edge.py (%s)' % (m.get('version'), json.dumps(r['qc'].get('edges'))), generator_receipt=str(d / 'meta_v2.json'),
                         render_receipt=str(d / 'render_v2.json')))
    ids = [r['case_id'] for r in rows]
    real_ids = {r['case_id'] for r in man['real_train']}
    assert len(ids) == len(set(ids)) and not set(ids) & real_ids and not set(ids) & set(man['test_ids'])
    assert all(r['host_case_id'] not in man['test_ids'] for r in rows)
    assert len(rows) >= 50, 'only %d synthetic cases passed QC' % len(rows)
    man['synthetic'] = rows
    man['arm_mapping']['B'] = ('real872 plus synth_v8 (%d cases: field-grown vessel abutment/encasement with TRAIN-measured calibre narrowing, '
                               'calibrated on real train), uniform sampling; fine-tune from baseline A' % len(rows))
    man['synthetic_provenance'] = dict(generator="GEN_V8_20261128/synth_v8.py + synth_v8_edge.py", compose='edge_v8_real_tp_tf',
                                       quality_release='research-only', render_qc=QC,
                                       hosts_in_real_train=sum(r['host_case_id'] in real_ids for r in rows))
    mb = dump(man)
    (ROOT / 'MANIFEST.json').write_bytes(mb)
    new_sha = hashlib.sha256(mb).hexdigest()
    ds = (SRC / 'dataset.json').read_bytes()
    assert old_sha.encode() in ds
    (ROOT / 'dataset.json').write_bytes(ds.replace(old_sha.encode(), new_sha.encode()))
    pl = (SRC / 'plans.json').read_bytes()
    pold = json.loads(pl)['panvasc_ab']['manifest_sha256']
    pb = pl.replace(pold.encode(), new_sha.encode())
    assert pb.count(new_sha.encode()) == 1
    (ROOT / 'plans.json').write_bytes(pb)
    shutil.copyfile(SRC / 'dataset_fingerprint.json', ROOT / 'dataset_fingerprint.json')
    build = dict(root=str(ROOT), manifest_sha256=new_sha, counts=dict(real=len(man['real_train']), synthetic=len(rows)),
                 by_category=dict(Counter(r['category'] for r in rows)),
                 by_kind=dict(Counter('%s/%s/%s' % (r['kind'], r['target'], r['depth']) for r in rows)),
                 hosts_in_real_train=man['synthetic_provenance']['hosts_in_real_train'],
                 unique_hosts=len({r['host_case_id'] for r in rows}), qc=QC, dropped=dropped)
    (ROOT / 'BUILD.json').write_bytes(dump(build))
    print(json.dumps(build, indent=1))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
