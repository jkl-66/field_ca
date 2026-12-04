"""Apply the no-holes rule (USER RULE 2026-12-03, fieldca.gen.fov_duct.close_label) to masks that were grown before it, into a
NEW run directory (the source run is not modified): copies PLAN.json and rejected/, and per accepted case writes the
relabelled label_v2.nii.gz, narrowed.npz (unchanged), inpaint.npz / absorbed.npz and an updated meta_v2.json (holes record,
relabel provenance, re-measured contact states). Cases whose relabel is rejected by the rule (protected vessel fragment
enclosed in 3D, island after edit, gate fail) are written to DST/rejected/ with the reason. Render and QC are run afterwards
with scripts/generate.py on DST.
usage: python scripts/relabel_holes.py SRC_RUN DST_RUN
       python scripts/relabel_holes.py compare SRC_RUN DST_RUN   (contact before / after, same crop)"""
import json, shutil, sys
from pathlib import Path
import numpy as np
import nibabel as nib

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fieldca.gen import fov_duct as FD               # noqa: E402
from fieldca.gen import labels28 as L28              # noqa: E402
from fieldca.place import grow as G                  # noqa: E402
from fieldca.place import params as P                # noqa: E402


def crop(mask, sp, mm=12.0):
    zz = np.argwhere(mask); m = np.ceil(mm / np.asarray(sp)).astype(int)
    lo = np.maximum(zz.min(0) - m, 0); hi = np.minimum(zz.max(0) + 1 + m, mask.shape)
    return tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))


def one(src, dst):
    meta = json.loads((src / 'meta_v2.json').read_text())
    li = nib.load(str(src / 'label_v2.nii.gz')); syn = np.asarray(li.dataobj).astype(np.int16)
    lab0 = np.asarray(nib.load(meta['host_label']).dataobj).astype(np.int16)
    ct = np.asarray(nib.load(meta['host_ct']).dataobj).astype(np.float32)
    sp = tuple(float(s) for s in li.header.get_zooms()[:3])
    fnar = np.zeros(syn.shape, bool)
    if (src / 'narrowed.npz').exists(): fnar.flat[np.load(src / 'narrowed.npz')['idx']] = True
    tum = syn == P.TUMOUR
    before = FD.hole_stats(tum[crop(tum, sp)], syn[crop(tum, sp)])
    grown = tum & ~fnar
    sl = crop(tum, sp)
    m, added, info = FD.close_label(grown[sl], lab0[sl])
    rec = dict(case=src.name, before=before, close={k: v for k, v in info.items() if k != 'after'})
    if info['reject']:
        return rec, 'rejected: ' + info['reject']
    if fnar[sl].any():
        m2, add2, info2 = FD.close_label(m | fnar[sl], lab0[sl])
        if info2['reject'] or info2['islands_dropped_vox']:
            return rec, 'rejected after edit: %s' % (info2['reject'] or 'island')
        added |= add2; m = m | add2; rec['close']['after_edit_added_vox'] = info2['added_vox']
    full = np.zeros(syn.shape, bool); full[sl] = m
    lab_out = lab0.copy(); lab_out[full | fnar] = P.TUMOUR
    fadd = np.zeros(syn.shape, bool); fadd[sl] = added
    ed = L28.check_edit(lab0, lab_out, extra_ok=fadd)
    hst = FD.hole_stats((full | fnar)[sl], lab0[sl])
    fo, fov = FD.fov_ok(full | fnar, sp)
    rec.update(final=hst, label_edit=ed, fov=fov, changed_vox_vs_source=int((lab_out != syn).sum()))
    if not (ed['ok'] and FD.label_ok(hst) and fo):
        return rec, 'rejected: final gate (edit %s, holes ok %s, fov %s)' % (ed['ok'], FD.label_ok(hst), fo)
    ip = np.zeros(syn.shape, bool); ip[sl] = FD.inpaint_mask(m, added, lab0[sl], ct[sl])
    dst.mkdir(parents=True, exist_ok=False)
    img = nib.Nifti1Image(lab_out.astype(np.uint8), li.affine, li.header); img.set_data_dtype(np.uint8)
    nib.save(img, str(dst / 'label_v2.nii.gz'))
    if (src / 'narrowed.npz').exists(): shutil.copy2(src / 'narrowed.npz', dst / 'narrowed.npz')
    if ip.any(): np.savez_compressed(dst / 'inpaint.npz', idx=np.flatnonzero(ip).astype(np.int64), shape=np.array(syn.shape))
    if fadd.any(): np.savez_compressed(dst / 'absorbed.npz', idx=np.flatnonzero(fadd).astype(np.int64), shape=np.array(syn.shape))
    # contact before / after with the SAME crop (40 mm around the lesion; a tighter crop truncates the vessels and moves
    # 'far' to 'absent' and emax)
    sl2 = crop(tum, sp, 40.0)
    mb = G.measure_v8(syn[sl2] == P.TUMOUR, np.where(fnar[sl2], np.uint8(P.TUMOUR), lab0[sl2]).astype(lab0.dtype), sp)
    tumn = (full | fnar)[sl2]
    meas = G.measure_v8(tumn, np.where(fnar[sl2], np.uint8(P.TUMOUR), lab0[sl2]).astype(lab0.dtype), sp)
    rec['contact_before'] = {v: (mb[v]['state'], round(float(mb[v]['emax_tau2']), 1)) for v in mb}
    rec['contact_after'] = {v: (meas[v]['state'], round(float(meas[v]['emax_tau2']), 1)) for v in meas}
    rec['contact_changed'] = rec['contact_before'] != rec['contact_after']
    rec['inpaint_vox'] = int(ip.sum())
    meta.update(holes=dict(close=rec['close'], final=hst, inpaint_vox=int(ip.sum()), relabel=dict(source_run=src.parent.parent.name,
                before=before, changed_vox_vs_source=rec['changed_vox_vs_source'], contact_changed=rec['contact_changed'])),
                label_v2_sha256=G.sha(dst / 'label_v2.nii.gz'), measured_final=meas, label_edit=ed,
                tumour_from_labels={int(a): int(b) for a, b in zip(*np.unique(lab0[full | fnar], return_counts=True))},
                shape=G.shape_stats(full | fnar, sp) if (full | fnar).sum() >= 8 else None)
    (dst / 'meta_v2.json').write_text(json.dumps(meta, indent=1))
    return rec, 'MASK_ACCEPTED'


def compare(src, dst):
    """Contact before / after for an existing relabelled run (same 40 mm crop for both labels)."""
    src, dst = Path(src), Path(dst)
    for d in sorted((dst / 'cases').iterdir()):
        s0 = src / 'cases' / d.name
        meta = json.loads((d / 'meta_v2.json').read_text())
        lab0 = np.asarray(nib.load(meta['host_label']).dataobj).astype(np.int16)
        li = nib.load(str(s0 / 'label_v2.nii.gz')); a = np.asarray(li.dataobj) == P.TUMOUR
        b = np.asarray(nib.load(str(d / 'label_v2.nii.gz')).dataobj) == P.TUMOUR
        sp = tuple(float(x) for x in li.header.get_zooms()[:3])
        fnar = np.zeros(a.shape, bool)
        if (s0 / 'narrowed.npz').exists(): fnar.flat[np.load(s0 / 'narrowed.npz')['idx']] = True
        sl2 = crop(a | b, sp, 40.0); L = np.where(fnar[sl2], np.uint8(P.TUMOUR), lab0[sl2]).astype(lab0.dtype)
        ma, mb_ = G.measure_v8(a[sl2], L, sp), G.measure_v8(b[sl2], L, sp)
        f = lambda m: {v: (m[v]['state'], round(float(m[v]['emax_tau2']), 1)) for v in m}
        print('%-28s %-16s changed_vox %4d before %s after %s' % (d.name, meta['slot']['cat'], int((a != b).sum()), f(ma), f(mb_)), flush=True)


def main(src, dst):
    src, dst = Path(src), Path(dst)
    (dst / 'cases').mkdir(parents=True, exist_ok=False)
    shutil.copy2(src / 'PLAN.json', dst / 'PLAN.json')
    if (src / 'rejected').exists(): shutil.copytree(src / 'rejected', dst / 'rejected')
    else: (dst / 'rejected').mkdir()
    rows = []
    for d in sorted((src / 'cases').iterdir()):
        if not (d / 'meta_v2.json').exists() or not (d / 'label_v2.nii.gz').exists(): continue
        try:
            rec, status = one(d, dst / 'cases' / d.name)
        except Exception as e:
            rec, status = dict(case=d.name), 'error: %r' % (e,)
        rec['status'] = status; rows.append(rec)
        if status != 'MASK_ACCEPTED':
            (dst / 'rejected' / ('relabel_%s.json' % d.name)).write_text(json.dumps(rec, indent=1, default=float))
        b, f = rec.get('before') or {}, rec.get('final') or {}
        print('%-28s %-40s before 3D %s 2Dnp %s cc %s | added %s %s islands %s | after 3D %s 2Dnp %s cc %s | inpaint %s contact_changed %s' % (
            d.name, status[:40], b.get('holes3d_vox'), b.get('holes2d_nonprotected_vox'), b.get('n_cc26'),
            (rec.get('close') or {}).get('added_vox'), (rec.get('close') or {}).get('added_labels'),
            (rec.get('close') or {}).get('islands_dropped_vox'), f.get('holes3d_vox'), f.get('holes2d_nonprotected_vox'),
            f.get('n_cc26'), rec.get('inpaint_vox'), rec.get('contact_changed')), flush=True)
    (dst / 'RELABEL_HOLES.json').write_text(json.dumps(dict(source=src.name, rows=rows), indent=1, default=float))


if __name__ == '__main__':
    if sys.argv[1] == 'compare': compare(sys.argv[2], sys.argv[3])
    else: main(sys.argv[1], sys.argv[2])
