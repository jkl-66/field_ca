# Data: PanTSMini and how it becomes model input

## 1. Source

| What | Where |
|---|---|
| Images | `$PB_BASE/data/PanTSMini`, i.e. `/groups/bodymaps/hjin37/data/PanTSMini` (`docs/experiment_report/CORE_DATA_README.md`), a download of Hugging Face `BodyMaps/PanTSMini`: ten `.tar.gz` files and `metadata.xlsx`. Extracted folders and unopened archives both work. |
| Labels | Not on Hugging Face. `data/get_labels.sh` uses `combined_labels.nii.gz` in the data folder, or downloads `PanTSMini_Label.tar.gz` (15.6 GB) from the address in the PanTS repository (`download_PanTS_label.sh`). |
| Classes | `combined_labels.nii.gz` holds the 28 official ids (`PanTS/data/README.md`); 28 = pancreatic lesion. |

**Split.** The official one: `PanTS_00000001..00009000` for training, `PanTS_00009001..00009901` for testing. Cases with a lesion: 926 and 151.

**The split CSVs are not used.** `/groups/bodymaps/Data/PanTS_train.csv` and `PanTS_test.csv` list `BDMAP_` ids. These are AbdomenAtlas ids, not PanTS
numbers: `BDMAP_00000001` and `PanTS_00000001` are different patients, and the first is in the test CSV while the second is a training case.
Matching them by number would mix test cases into the training set. If the CSVs are ever replaced by ones with `PanTS_` ids, `prepare.py` compares
them with the official split and stops on a contradiction.

## 2. What differs between the public files

Measured on 1,901 public cases (training cases 1 to 1000 and all 901 test cases):

| Property | Finding | Handling |
|---|---|---|
| Axis order | RAS 652, LAI 480, LAS 335, LPS 307, IPL 127 | everything is stored as RAS (axes flipped or swapped, no interpolation) |
| Image and label header | 21 cases contradict each other (mostly RAS against LPS) | the voxel arrays belong together: with equal arrays the lung label has about -800 HU and the liver label about 100 HU; with each file's own header they do not match. The image header is used for both |
| Readable with SimpleITK | 6 cases are refused (direction matrix not exactly orthonormal) | the new header has axis-parallel directions |
| Anatomy against header | liver right of the spleen in 1,746 of 1,751 cases, lungs above the kidneys in 1,785 of 1,805 | the image header is trusted |

Why this matters: the nnU-Net v1 based models read the array without looking at the orientation, and would see patients lying in different directions.
nnU-Net v2 with `NibabelIOWithReorient` (the official recipe) reorients image and label by their own headers, which mirrors the label of the
contradicting 1 %.

## 3. `data/prepare.py`

Writes `nifti/{Tr,Te}/<ID>/ct.nii.gz` (int16 HU) and `label.nii.gz` (uint8) with the original voxels and spacing. Before anything is converted, about 60
cases are checked (HU inside the lung, liver and spleen labels, position of liver, spleen, lungs and kidneys); otherwise it stops with
`CHECK FAILED`. `SUMMARY.json` lists converted, missing and failed cases and the number of lesion cases. If less than 98 % of the cases
are there, for example while the download is still running, it stops; the same script can be started again later.

## 4. Labels for training

Every model except nnU-Net is trained with three labels (`labels.pancreas_lesion`): ids 17 to 21 (pancreas, head, body, tail, duct) become 1, id 28 becomes 2,
everything else 0. nnU-Net keeps the 28 classes of the official recipe.

## 5. Preprocessing of each model

| Model | From the prepared cases |
|---|---|
| `nnunet` | official plans: 1 mm, official intensity statistics |
| `unetpp`, `uniseg`, `transunet3d`, `lhunet` | nnU-Net's own planning: the median spacing of PanTS, about 0.8 x 0.8 x 1.25 mm |
| `mednext` | the repository's 1 mm planner |
| `suprem`, `genesis`, `universal` | 1.5 mm with MONAI (`data/monai_cases.py`), in the folder layout their loaders read |

## 6. Verification

Seven synthetic cases in all five axis orders, with contradicting label headers, an oblique scan, extracted folders and archives: the prepared image and label are
identical to the truth in every voxel. Not yet run on the folder on Discovery.
