"""Put a prediction and its reference label on the CT grid before scoring (no case dropped for a header difference that
does not move the voxels).

The CT grid is the reference: the model predicted on the CT. Rules, in order:
  prediction  same shape and affine as the CT (atol)                  -> used as is                 'pred_on_ct_grid'
              same orientation (direction cosines within rot_atol),
              different grid                                        -> nearest-neighbour resample  'pred_resampled_nn'
              orientation differs                                   -> ValueError (never resampled across a flip)
  label       same shape and affine as the CT                       -> used as is                 'label_on_ct_grid'
              same shape, different affine                          -> used as is, flagged        'label_header_differs_from_ct'
                (the label voxels were written on the CT voxel grid; only its header disagrees. PanTS official
                 eval 2026-12-02: 9 normals, label headers flipped / origin 0 vs the CT, voxelwise pancreas Dice of
                 the prediction 0.77-0.90 as written vs <= 0.37 after any flip; a world-space resample would misalign)
              different shape                                       -> ValueError
Every case returns the rule it used, so a report can list them."""
import numpy as np


def _dirs(aff):
    m = np.asarray(aff, float)[:3, :3]
    return m / np.linalg.norm(m, axis=0)


def on_ct_grid(pred_img, label_img, ct_img, atol=1e-3, rot_atol=1e-3):
    from nibabel.processing import resample_from_to
    shape, aff = tuple(ct_img.shape[:3]), ct_img.affine
    rec = {}
    if tuple(pred_img.shape[:3]) == shape and np.allclose(pred_img.affine, aff, atol=atol):
        pred = np.asarray(pred_img.dataobj); rec['pred'] = 'pred_on_ct_grid'
    elif np.allclose(_dirs(pred_img.affine), _dirs(aff), atol=rot_atol):
        pred = np.asarray(resample_from_to(pred_img, (shape, aff), order=0).dataobj); rec['pred'] = 'pred_resampled_nn'
        rec['pred_affine_maxdiff'] = float(np.abs(pred_img.affine - aff).max())
    else:
        raise ValueError('prediction orientation differs from the CT beyond %g: not resampled' % rot_atol)
    if tuple(label_img.shape[:3]) != shape:
        raise ValueError('label shape %s != CT shape %s' % (label_img.shape[:3], shape))
    lab = np.asarray(label_img.dataobj)
    if np.allclose(label_img.affine, aff, atol=atol):
        rec['label'] = 'label_on_ct_grid'
    else:
        rec['label'] = 'label_header_differs_from_ct'; rec['label_affine_maxdiff'] = float(np.abs(label_img.affine - aff).max())
    return pred, lab, rec
