"""P7 duct obstruction on a phantom gland: only upstream (tail-ward) connected duct is widened, inside the gland with a rim,
never into the lesion; no contact -> nothing; a duct gap is not bridged."""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fieldca.gen import duct_obstruct as DO   # noqa: E402


def _phantom(gap=False):
    lab = np.zeros((80, 24, 24), np.uint8)
    lab[5:75, 4:20, 4:20] = 18
    lab[5:25, 4:20, 4:20] = 19; lab[55:75, 4:20, 4:20] = 20
    lab[5:75, 12, 12] = 21
    if gap: lab[44:47, 12, 12] = 18
    mask = np.zeros(lab.shape, bool); mask[20:30, 8:17, 8:17] = True
    lab[mask] = 28
    return lab, mask


def _cal(p=1.0):
    return dict(duct={'Venous': {'classes': {'iso': dict(report_only=False, p_dil_contact=dict(value=p))}}},
                lesions=[dict(cls='iso', phase='Venous', duct_contact=True, dilated=True, seg_len_mm=30.0, duct_up_mm=5.0, lumen_HU=20.0, case='x')])


def test_obstruct():
    sp = (1.0, 1.0, 1.0)
    lab, mask = _phantom()
    lum, info = DO.obstruct(mask, lab, sp, 'iso', 'Venous', np.random.default_rng(0), _cal())
    assert info['applied'] and lum is not None
    assert not (lum & mask).any()
    assert np.argwhere(lum)[:, 0].min() >= 30                       # tail-ward of the lesion only
    assert np.argwhere(lum)[:, 0].max() <= 30 + 30                  # within the drawn length
    assert np.isin(lab[lum], (17, 18, 19, 20, 21)).all()
    assert not lum[:, 4, :].any() and not lum[:, 19, :].any()       # 1-voxel gland rim kept
    assert 3.0 <= info['calibre_achieved_mm'] <= 6.0
    lab2, mask2 = _phantom(gap=True)
    lum2, info2 = DO.obstruct(mask2, lab2, sp, 'iso', 'Venous', np.random.default_rng(0), _cal())
    assert np.argwhere(lum2)[:, 0].max() < 47 and info2['upstream_duct_not_connected_vox'] > 0   # no bridging
    lum3, info3 = DO.obstruct(mask, lab, sp, 'iso', 'Venous', np.random.default_rng(0), _cal(p=0.0))
    assert lum3 is None and not info3['applied']
    far = np.zeros(lab.shape, bool); far[60:66, 5:8, 5:8] = True
    lum4, info4 = DO.obstruct(far, lab, sp, 'iso', 'Venous', np.random.default_rng(0), _cal())
    assert lum4 is None and info4['reason'] == 'no duct contact'
