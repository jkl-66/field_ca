"""compose_c7 intrinsic_on='core': the rendered median over label voxels at depth >= D equals the drawn intrinsic value
(the TRAIN operator of fieldca.calib.lesion_targets), on a phantom with a darker gland rim so the whole-label rule misses."""
import numpy as np
from scipy import ndimage as ndi

from fieldca.gen.render_c7 import compose_c7


def _phantom():
    rng = np.random.default_rng(0)
    sh, sp = (70, 70, 36), (1.0, 1.0, 1.5)
    lab = np.zeros(sh, np.int16); lab[8:62, 8:62, 4:32] = 18                       # gland (pancreas body)
    zz, yy, xx = np.meshgrid(*[np.arange(n) * s for n, s in zip(sh, sp)], indexing='ij')
    c = np.array([35, 35, 18]) * np.array(sp)
    r = np.sqrt((zz - c[0]) ** 2 + (yy - c[1]) ** 2 + (xx - c[2]) ** 2)
    tumor = r <= 11.0
    ct = np.where(lab > 0, 100.0, -100.0) + rng.normal(0, 6, sh)
    ct[tumor & (r > 7.0)] -= 25.0                                                    # host darker around the lesion edge
    lab[tumor] = 28
    return ct.astype(np.float32), lab, tumor, sp


def _core_median(final, tumor, sp, D):
    din = ndi.distance_transform_edt(tumor, sampling=sp)
    return float(np.median(final[tumor & (din >= D)]))


def test_core_operator_hits_target():
    ct, lab, tumor, sp = _phantom()
    V = np.zeros_like(tumor); nar = np.zeros_like(tumor)
    edges = dict(pan=(1.77, -1.47), fat=(1.8, -0.4))
    D, delta = 4.0, 20.0
    kw = dict(sd_ratio_target=0.8, lams=(0.0,), core_depth_mm=D)
    f_core, cal_core, _ = compose_c7(ct, lab, tumor, V, sp, ct.astype(np.float64), delta, edges, nar, intrinsic_on='core', **kw)
    f_whole, cal_whole, _ = compose_c7(ct, lab, tumor, V, sp, ct.astype(np.float64), delta, edges, nar, intrinsic_on='whole_label', **kw)
    target = cal_core['intrinsic_target_HU']
    assert cal_core['intrinsic_on'] == 'core_depth_D' and cal_whole['intrinsic_on'] == 'whole_label'
    assert abs(_core_median(f_core, tumor, sp, D) - target) <= 1.0
    assert abs(_core_median(f_whole, tumor, sp, D) - target) > 1.0                 # the phantom separates the two rules


def test_image_target_hits_class_operator():
    ct, lab, tumor, sp = _phantom()
    V = np.zeros_like(tumor); nar = np.zeros_like(tumor)
    edges = dict(pan=(1.77, -1.47), fat=(1.8, -0.4))
    for tgt in (3.0, 12.0, -6.0):
        f, cal, _ = compose_c7(ct, lab, tumor, V, sp, ct.astype(np.float64), 20.0, edges, nar, sd_ratio_target=0.8, lams=(0.0,),
                               core_depth_mm=4.0, core_range=(-200.0, 400.0), image_target=tgt, image_stat='delta')
        dout = ndi.distance_transform_edt(~tumor, sampling=sp)
        ring = (~tumor) & (dout > 1.0) & (dout <= 5.0) & np.isin(lab, (17, 18, 19, 20))
        meas = float(np.median(f[ring])) - float(np.median(f[tumor]))           # lesion_signs delta operator
        assert cal['image']['image_target_reached'] and abs(meas - tgt) <= 1.0, (tgt, meas, cal['image'])


def test_image_draw_cell_rule():
    from fieldca.gen import plan_c7 as PC
    lt = dict(lesions=[dict(cls='iso', phase='Venous', ml=3.0, delta=float(i)) for i in range(30)] +
              [dict(cls='iso', phase='Venous', ml=0.2, delta=100.0 + i) for i in range(5)])
    v, lev, stat = PC.image_cell(lt, 'iso', 'Venous', 4.0)
    assert lev.endswith('large') and len(v) == 30 and stat == 'delta'
    v2, lev2, _ = PC.image_cell(lt, 'iso', 'Venous', 0.1)                       # tiny bin n 5 < 10 -> all sizes
    assert lev2 == 'class_phase_all_sizes' and len(v2) == 35
    rng = np.random.default_rng(0)
    d = [PC.image_draw(lt, 'iso', 'Venous', 4.0, rng)[0] for _ in range(200)]
    lo, hi = np.percentile(range(30), [5, 95])
    assert min(d) >= lo and max(d) <= hi and set(d) <= set(float(i) for i in range(30))
