# Metrics: definitions and validation

## 1. Two definitions exist in the official code

**A. The script released with the official nnU-Net model** (`third_party/nnUNet-PanTS-regions/nnunetv2/custom_code/evaluate_predictions_sens_spec.py`).
A comment in it says the Dice convention was agreed with the R-Super author. `eval/pants_eval.py` implements these
definitions and they are the primary numbers.

| Quantity | Definition in the code |
|---|---|
| GT positive | at least one reference voxel of `pancreatic_lesion` |
| Predicted positive | predicted lesion volume (voxels x voxel volume of the prediction, mm³) **>** threshold |
| Thresholds | 0 to 100 step 1; 100 to 1,000 step 10; 1,000 to 10,000 step 100; 10,000 to 99,000 step 1,000 |
| P-Sen, Spe | sensitivity and specificity at the threshold whose specificity is closest to 0.9 (`nanargmin`: first on ties) |
| AUC | trapezoid over the (specificity, sensitivity) points of the sweep, with the point (0, 1) added |
| T-Sen | share of GT-positive patients with lesion Dice of at least 0.1. It does not count individual tumours |
| DSC | mean lesion Dice over GT-positive patients (GT-negative patients are excluded, not scored 0 or 1) |

**B. The scripts in the R-Super repository** (`rsuper_train/test_with_reports.py`, `eval_AUC.py`,
`calculate_sensitivity_specificity_F1_AUC.py`, `dice_nsd.py`). They differ in several ways: predictions are resampled
to 1 mm and denoised (erosion once, dilation twice, intersected with the original); the ground truth is the lesion
count of the metadata CSV, not the mask; the operating point is the volume threshold with the best balanced accuracy
**on the evaluated set**; AUC is a ROC AUC with the maximum voxel probability (or the volume) as score; Dice may or may
not include negatives depending on a flag. There is no T-Sen summary.

Which of the two produced the published table is not documented. Evidence: the table lists specificity 90.1% and
90.0% for nnU-Net and MedFormer, which is what definition A yields by construction. R-Super's row (93.2%) does not fit
that rule.

## 2. One detail that is not uniquely defined in script A

Script A sorts the sweep points with `np.argsort(x)` (numpy's default, unstable sort). Many thresholds share the same
specificity while the sensitivity changes, and the order of such ties decides which sensitivity is joined to the next
specificity. The result therefore depends on the numpy build. `pants_eval.py` uses a stable sort, which keeps the
threshold order (the step function of the sweep), reports that as `AUC`, and reports the unstable variant as
`extra.AUC_numpy_default_argsort`. On the official nnU-Net predictions for the 901 test cases the two are 0.9111 (stable) and 0.9108 (numpy default on
that machine); in random cohorts with a handful of positives they differed by up to 0.02.

## 3. Validation against the official model

Predictions of the official checkpoint (`edomerli/nnUNet-PanTS-regions`, `checkpoint_final.pth`) for all 901 official
test cases, from an earlier inference of ours on the native grid **without** mirroring (the released default uses
mirroring on two axes), scored with `pants_eval.py`:

| | P-Sen | T-Sen | Spe | AUC | DSC |
|---|---|---|---|---|---|
| Model card (authors' inference and script) | 82.12% | 78.15% | 90.13% | 0.912 | 51.88% |
| `pants_eval.py` on our inference (no mirroring) | 82.1% (124/151) | 77.5% (117/151) | 90.0% (675/750) | 0.911 | 51.1% |
| 95% bootstrap interval | 75.4 to 88.8 | 70.9 to 83.9 | 89.6 to 90.4 | 0.879 to 0.941 | 45.9 to 56.3 |
| PanTS table | 83.4% | 76.2% | 90.1% | 0.902 | 50.9% |

Reading: P-Sen is the same count of patients; T-Sen differs by one patient, Spe by one patient, DSC by 0.8 points.
Those gaps are within what the missing test-time mirroring can cause, but this has not been checked by re-running the
inference with mirroring. The selected volume threshold was 950 mm³. Counts: 151 positive, 750 negative, no missing
prediction.

Extra numbers for the same predictions: any-voxel operating point sensitivity 90.1%, specificity 74.5%; lesion-wise
sensitivity by connected component 78.9% (127 of 161 lesions); rank AUC with volume as score 0.911.

The model card and the PanTS table disagree with each other for this model. We do not know why (section 8 of the README).

## 4. Rules for the benchmark runs

- One fixed id list per evaluation (`--ids`). A missing prediction is an error; `--allow_missing` exists for
  diagnostics and lists what was missing.
- Prediction and reference on the same grid. Nothing is resampled by the script.
- Hard label maps only. No post-processing, no organ masking, unless it is part of a model's original inference recipe,
  in which case it is stated in that model's row.
- Report the five primary numbers, their intervals, the selected volume threshold and the counts.
