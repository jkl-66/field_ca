"""fieldca.io.grid: prediction / label onto the CT grid (rules in the module docstring)."""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def _img(a, aff):
    import nibabel as nib
    return nib.Nifti1Image(a, aff)


def test_same_grid_and_label_header():
    from fieldca.io.grid import on_ct_grid
    a = np.zeros((6, 6, 4), np.uint8); a[2:4, 2:4, 1:3] = 28
    aff = np.diag([0.8, 0.8, 2.0, 1.0])
    p, l, rec = on_ct_grid(_img(a, aff), _img(a, aff), _img(a.astype(np.int16), aff))
    assert rec == {'pred': 'pred_on_ct_grid', 'label': 'label_on_ct_grid'} and np.array_equal(p, a)
    bad = aff.copy(); bad[1, 1] = -0.8; bad[:3, 3] = 0
    p, l, rec = on_ct_grid(_img(a, aff), _img(a, bad), _img(a.astype(np.int16), aff))
    assert rec['label'] == 'label_header_differs_from_ct' and np.array_equal(l, a)


def test_resample_translation_and_refuse_flip():
    from fieldca.io.grid import on_ct_grid
    a = np.zeros((8, 8, 4), np.uint8); a[3:5, 3:5, 1:3] = 28
    ct = np.diag([1.0, 1.0, 1.0, 1.0])
    pa = ct.copy(); pa[0, 3] = 1.0                       # prediction grid shifted by one voxel
    p, _, rec = on_ct_grid(_img(a, pa), _img(a, ct), _img(a.astype(np.int16), ct))
    assert rec['pred'] == 'pred_resampled_nn' and np.array_equal(p[4:6, 3:5, 1:3], a[3:5, 3:5, 1:3])
    fl = ct.copy(); fl[0, 0] = -1.0
    try:
        on_ct_grid(_img(a, fl), _img(a, ct), _img(a.astype(np.int16), ct)); assert False
    except ValueError:
        pass
