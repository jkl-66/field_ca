# Data: the npz cache and how it becomes model input

## 1. Public source and official split

- Images: Hugging Face `BodyMaps/PanTSMini` (`download_PanTS_data.sh` in the PanTS repository). Labels:
  `download_PanTS_label.sh`. Cases are `PanTS_00000001` to `PanTS_00009901`.
- Official split: training `PanTS_00000001..00009000` (9,000), test `PanTS_00009001..00009901` (901). The only split
  file published is `R-Super/rsuper_train/pants_test_set.csv` (901 ids).
- Patient-level ground truth: `R-Super/rsuper_train/metadata_pants.csv`, column
  `number of pancreatic lesion instances`. Test: 151 positive, 750 negative. Training: 926 positive of 9,000.
- 28 classes; `pancreatic_lesion` has id 28 (`PanTS/data/README.md`).
- Size after resampling to 1 mm (from the shapes and spacings in `metadata_pants.csv`): mean 29.8 M voxels per training
  case (median 23.1 M), 36.1 M per test case; 366 cases have an extent below 128 mm on some axis.

## 2. What wrote the npz cache

R-Super's `rsuper_train/dataset_conversion`, pinned in `third_party/R-Super`. The PanTS commands are in
`rsuper_train/Merlin_demo.md`:

```bash
python dataset_conversion/abdomenatlas_3d.py --src_path ImageTr/ --label_path LabelTr/ --tgt_path mid/ --label_yaml <names>.yaml
python dataset_conversion/nii2npz.py --src_path mid/ --tgt_path npz/
```

`abdomenatlas_3d.py` (NIfTI to 1 mm NIfTI):

1. Read with SimpleITK; a NIfTI whose direction matrix is not orthonormal is re-written through nibabel first.
2. Reorient image and every mask to `RAI` with SimpleITK's `DICOMOrientImageFilter`. In that filter the letters name
   the direction the axes point to: x to the patient's **R**ight, y to **A**nterior, z to **I**nferior. In ITK (LPS)
   terms the direction matrix becomes diag(-1, -1, -1), and the array is flipped on every axis relative to an LPS image.
3. Resample to 1 x 1 x 1 mm in two steps: in-plane with B-spline (image) and nearest neighbour (masks); then
   through-plane with **nearest neighbour for the image as well**. Thick slices are therefore repeated, not interpolated.
4. No cropping. A missing mask file becomes an all-zero mask (a message is printed, nothing fails).
5. Writes `<ID>.nii.gz`, `<ID>/<name>.nii.gz` and `list/label_names.yaml`.

`nii2npz.py` (1 mm NIfTI to npz):

1. Image as float32; masks stacked in `sorted(label_names)` order as int8 channels (channels may overlap).
2. `np.clip(img, -991, 500)`, then z-score with the mean and standard deviation of the **whole clipped volume**.
3. Every axis shorter than 128 is zero-padded symmetrically to at least 128 (zero = the volume mean after z-scoring).
4. `np.savez_compressed(<ID>.npz, img)` and `np.savez_compressed(<ID>_gt.npz, lab)`; the array key is `arr_0`.
   Spacing, origin, direction, mean and standard deviation are not stored.

Label-name lists shipped by R-Super: 42 names (`label_names_mask_dataset.yaml`, AbdomenAtlas 3.0) and 26 names
(`label_names_mask_dataset_pancreas.yaml`, used for the released MedFormer and R-Super PanTS checkpoints). In the
42-name list, sorted, `pancreatic_lesion` is channel 33 and `pancreas` is channel 29. The 42 names contain
`celiac_trunk` but no `pancreatic_duct`; the 26 names contain neither.

## 3. Recovering HU

In a clipped volume the smallest value is exactly `(-991 - mean) / std` and the largest is exactly `(500 - mean) / std`.
So `HU = -991 + (v - v_min) * 1491 / (v_max - v_min)`, provided both bounds were hit. `data/common.py` checks this per
case by requiring at least 20 voxels exactly on each bound (a volume that was not clipped has a unique extreme value).
Cases that fail are not converted and are listed.

Padding: an axis of length 128 or 129 may carry zero slabs. `padding_slices` removes slabs that are exactly 0.0 in the
image and empty in every mask channel, symmetric on both sides.

## 3b. Orientation of the written NIfTI

The npz array is `(Z, Y, X)` with x growing to the right, y to anterior and z to inferior. `atomic_write_image` writes
it with spacing 1 mm, origin 0 and SimpleITK direction diag(-1, -1, -1) (nibabel axis codes `R, A, I`). This matters:

- the official nnU-Net `dataset.json` selects `NibabelIOWithReorient`, which reorients every image to RAS from its
  header. With a correct header our images reach the network in the same orientation as the official training data;
- R-Super's NIfTI inference reorients to `RAI` first; with the correct header that is a no-op, so the network sees
  exactly the npz array;
- the official trainer mirrors only two of the three axes, so a model trained on one orientation is not invariant to
  a left-right flip.

An identity direction (which an earlier conversion on the cluster wrote) declares the same array as left/posterior/
superior, a mirrored patient. `inspect_npz.py` checks the assumption on real anatomy: liver at higher x than the
spleen, lungs at lower z than the kidneys (gate `orientation_is_RAI`).

## 4. Verification

On a development cluster, 12 official PanTS cases (6 training, 6 test; 6 with a lesion) were taken from the public
NIfTI files, split into per-structure masks, and passed through the two R-Super scripts with the 42-name list. Then
`inspect_npz.py` and `npz_to_nifti.py` were run on the result and compared with the 1 mm intermediate NIfTI that
`nii2npz.py` had read:

| Check | Result |
|---|---|
| Restored HU against `clip(intermediate, -991, 500)` | identical in all 12 cases (maximum absolute difference 0 HU) |
| Label map against the expected official-id map | identical in all 12 cases |
| Lesion channel | index 33, agreement with the CSV 12 of 12 |
| Inspection gates | all pass (liver at higher x than the spleen in 11 of 11 cases that contain both) |

The comparison above was made on the arrays. The header orientation was fixed after that run and is covered by a
unit test, not by a second run on real cases.

Synthetic unit tests (`tests/test_data.py`) cover the NIfTI orientation, padded volumes (one and two padded axes), a volume that never reaches
a clip bound, the channel mapping for the 42-name and 26-name lists, and the command-line chain including the refusal
to convert without a passing inspection.

Not verified: the cache on the target cluster itself. That is what `inspect_npz.py` is for.

## 5. Label map

`data/labels.py` writes one uint8 map with the official ids. Channels are painted in this order, later ones winning:
all organs by id, then `pancreas` (17), `pancreas_body` (18), `pancreas_head` (19), `pancreas_tail` (20),
`pancreatic_duct` (21, when present), `pancreatic_lesion` (28). This matches the official nnU-Net `dataset.json`, where
`pancreas` is the region `[17, 18, 19, 20, 21, 28]`.

## 6. Consequences for the benchmark

- **Grid.** All models are trained and scored on the 1 mm grid of the cache. Published nnU-Net numbers are on the
  native grid.
- **Intensity.** HU outside [-991, 500] are gone. This does not touch the windows used by nnU-Net (official clip
  [-1000, 456]), SuPreM, the Universal Model or TransUNet. Models Genesis ([-1000, 1000]) sees saturated bone.
- **Through-plane resampling** is nearest neighbour for thick-slice scans.
- **Classes.** `pancreatic_duct` is absent. The lesion metrics do not depend on it.
- **Sharing between frameworks.** The z-scored npz is the native input of MedFormer and R-Super only. Every other
  framework normalises from HU with its own statistics, so they all start from the converted NIfTI.

## 7. Open points about the cache on the cluster

1. Ids are `BDMAP_########` while the public data use `PanTS_########`. The split CSVs are in `BDMAP` ids. A public
   release needs the mapping between the two.
2. An earlier conversion run found 674 ids of the CSVs without npz files (672 training, 2 test). `inspect_npz.py`
   writes the exact lists (`missing_train.txt`, `missing_test.txt`).
3. Whether `<npz_dir>/list/label_names.yaml` exists there. If not, the 42-name fallback is used and the inspection
   gates decide whether it is right.
