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
So `HU = -991 + (v - v_min) * 1491 / (v_max - v_min)`, provided both bounds were hit, which is checked per case. In 1,901
public PanTS CTs this holds for 1,900. For the remaining kind (one bound hit) the missing scale follows from the grey-value
step: the CTs are integer valued, so neighbouring values are `1 / std` apart. A volume that hits neither bound is refused.

Padding: an axis of length 128 or 129 may carry zero slabs. `padding_slices` removes slabs that are exactly 0.0 in the
image and empty in the label map, with the same width on both sides.

Mask files are read one channel at a time. A whole-body case with 42 channels would otherwise need tens of GB.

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
superior, a mirrored patient. `prepare.py` checks the assumption on real anatomy before converting: liver at higher x than the spleen, lungs at lower z
than the kidneys.

## 4. Verification

- **Origin of the cache.** The public AbdomenAtlas 3.0 image `BDMAP_00000001`, put through R-Super's two scripts, gives the value
  range -0.857369 to 2.328419, exactly the range read from the bodymaps file of the same id. (`BDMAP_00000002` differs slightly,
  -1.46 to 1.75 against -1.58 to 1.73; the public copy is probably cropped differently.)
- **Ids.** `BDMAP` ids are AbdomenAtlas ids, not PanTS numbers: `BDMAP_00000001` and `PanTS_00000001` are different patients. The split
  must therefore come from the two CSV files in `/groups/bodymaps/Data`, never from a number range.
- **Lesion channel.** In 232 public AbdomenAtlas 3.0 cases the `pancreatic_lesion` mask is non-empty exactly for the cases with a
  lesion count in the metadata (40 positive, 192 negative, no exception).
- **Conversion.** 12 PanTS cases were put through R-Super's scripts and converted back: HU and label maps are identical to the
  intermediate 1 mm images in every voxel.
- **1.5 mm cases** of SuPreM, Models Genesis and the Universal Model (`data/monai_cases.py`): equal to MONAI's `Orientationd` + `Spacingd` up to rounding to
  integer HU (at most 0.5 HU), labels identical.
- Synthetic volumes put through a copy of `nii2npz.py` covered padding, one-sided clipping, channel mapping, orientation, and that a
  wrong channel order is refused.

## 5. Label map

`data/labels.py` writes one uint8 map with the official ids. Channels are painted in this order, later ones winning:
all organs by id, then `pancreas` (17), `pancreas_body` (18), `pancreas_head` (19), `pancreas_tail` (20),
`pancreatic_duct` (21, when present), `pancreatic_lesion` (28). This matches the official nnU-Net `dataset.json`, where
`pancreas` is the region `[17, 18, 19, 20, 21, 28]`.

Every model except nnU-Net is then trained with three labels made from this map (`labels.pancreas_lesion`): ids 17 to 21 become 1 (pancreas),
id 28 becomes 2 (lesion), everything else 0.

## 6. Consequences for the benchmark

- **Grid.** All models are trained and scored on the 1 mm grid of the cache. Published nnU-Net numbers are on the
  native grid.
- **Intensity.** HU outside [-991, 500] are gone. This does not touch the windows used by nnU-Net (official clip
  [-1000, 456]), SuPreM or the Universal Model. Models Genesis ([-1000, 1000]) sees saturated bone.
- **Through-plane resampling** is nearest neighbour for thick-slice scans.
- **Classes.** `pancreatic_duct` is absent. The lesion metrics do not depend on it.
- **Sharing between frameworks.** The z-scored npz is the native input of MedFormer and R-Super only. Every other
  framework normalises from HU with its own statistics, so they all start from the converted NIfTI.

## 7. Open points

1. An earlier run on the cluster found 674 ids of the CSVs without npz files (672 training, 2 test). Missing cases are skipped and
   listed in `nifti/SUMMARY.json`. A benchmark result on 899 instead of 901 test cases has to say so.
2. The table that links `BDMAP` ids to `PanTS` ids is needed for a public release.
