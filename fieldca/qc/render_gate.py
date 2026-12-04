"""Render-QC gate used when building the C6 fine-tune root (build_v8_root_edge.py: QC dict and qc_fail, verbatim)."""

QC = dict(max_delta_err_HU=6.0, grain_ratio=(0.75, 1.30), max_sd_ratio=1.30, max_fat_in_label=0.060)


def qc_fail(r):
    c, q = r.get('calibration') or {}, r.get('qc') or {}
    if r.get('status') != 'RENDERED' or r.get('compose') != 'edge_v8_real_tp_tf':
        return 'status %s/%s' % (r.get('status'), r.get('compose'))
    if c.get('delta_after') is None or abs(c['delta_after'] - c['delta_target']) > QC['max_delta_err_HU']:
        return 'delta %s vs %s' % (c.get('delta_after'), c.get('delta_target'))
    g = q.get('grain_ratio')
    if g is None or not (QC['grain_ratio'][0] <= g <= QC['grain_ratio'][1]):
        return 'grain %s' % g
    if (q.get('sd_ratio') or 0) > QC['max_sd_ratio']:
        return 'sd %s' % q.get('sd_ratio')
    if (r.get('fat_inside_tumour_label') or 0) > QC['max_fat_in_label']:
        return 'fat_in_label %s' % r.get('fat_inside_tumour_label')
    return None
