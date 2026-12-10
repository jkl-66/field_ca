# What has been run, and what has not (2026-12-10)

Everything below ran on a development cluster (Slurm) with 12 official PanTS cases (6 training, 6 test, half of them
with a lesion) that were first turned into an npz cache with R-Super's own scripts and the 42-name label list.
Stack: Python 3.10.20, torch 2.5.1 (cu118 build), numpy 1.26.4, scipy 1.15.3, scikit-image 0.25.2, SimpleITK 2.5.3,
nibabel 5.4.2, nnunetv2 2.8.1 with the official `custom_code` on `nnUNet_extTrainer`, batchgenerators 0.25.1
(nnU-Net v2, MedNeXt) and 0.21 (UNet++).

## Passed

| Stage | How it was run | Result |
|---|---|---|
| `pb.py check`, `pb.py submit` with `--after`, `--array` | login node + Slurm | job chain submitted and executed in order |
| D0 `inspect_npz.py` | `run/00_data.sh` (job) | PASS; channel names from `list/label_names.yaml`; lesion channel 33; agreement with the CSV 12/12; HU restorable 12/12 |
| D1 `npz_to_nifti.py` (array of 2) and `--summary` | `run/00_data.sh` (jobs) | 12 of 12 converted; 3 + 3 lesion cases by mask = by CSV |
| Restored HU and label maps against R-Super's intermediate NIfTI | separate check script | identical arrays in 12 of 12 cases |
| nnU-Net `raw` | `run/10_train_eval.sh nnunet` | dataset folder built (6 training, 6 test) |
| nnU-Net `preprocess` with the official plans | job | 6 cases in 17 s |
| UNet++ `raw`, `preprocess` (`nnUNet_plan_and_preprocess`) | job | passed in 66 s; plans: two stages, full-resolution patch 112 x 112 x 160, batch 2 |
| MedNeXt `raw`, `preprocess` (`mednextv1_plan_and_preprocess`, 1 mm planner) | job | passed in 38 s |
| Import of `nnUNetPlusPlusTrainerV2_DS` and `nnUNetTrainerV2_MedNeXt_L_kernel3` | in their environments | ok |
| `eval/pants_eval.py` | self-test, and the official nnU-Net predictions for 901 cases | see `METRICS.md` |
| `setup/fetch_code.sh` | workstation | all 14 repositories checked out at the pinned commits |
| `tests/test_data.py` | workstation | 5 of 5 |

## Not run

| Stage | Why | Risk |
|---|---|---|
| `train` of nnU-Net, UNet++, MedNeXt (the wrappers `train_no_val.py`, `train_nnunet_v1.py`) | no GPU became available on the development cluster (queue estimate: four days) | a script error here would show within minutes of the first job; run the 6-case smoke test first (`run/05_smoke.sh`, README section 8, step 3) |
| `predict` and `eval` stages of the three models | depend on a trained checkpoint | same |
| UNet++ loss finding (README section 7.2) | needs one training iteration and a gradient check | the finding is from reading the code |
| UNet++ and MedNeXt training on torch 2.5 | the forks were written for torch 1.x; import and preprocessing work, training is untested | if training fails for a version reason, report the traceback; do not patch third-party code silently |
| `envs/*.sh` | the development cluster uses existing virtual environments, not conda | the pinned versions are the tested ones, but the scripts themselves were never executed |
| MedNeXt `train_k5` (UpKern) | depends on a finished kernel-3 model | untested |
| Anything on the full dataset | out of scope of the smoke test | disk and time figures in the README are extrapolations from 6 cases |

Because no GPU could be reached, the three training wrappers were instead checked line by line against the pinned
source of each fork (entry-point signatures, return values, checkpoint file names, output folder layout, prediction
flags). That review found and fixed one error: the UNet++ fork's `get_default_configuration` returns seven values, not
six. A static review is not a run; `run/05_smoke.sh` on the target cluster is the real test.

Changes made after the smoke run, covered by unit tests or dry runs only: the dataset-path defaults and automatic
environment lookup in `pb.py`, the drivers `05_smoke.sh` and `20_launch_all.sh`, and: the NIfTI header orientation
(`docs/DATA.md` section 3b) and the separation of smoke-run outputs by dataset id.

Smoke-run measurements used for the estimates in the README (6 training cases, 26.3 M voxels per case on average):
NIfTI 164 MB, nnU-Net v2 preprocessed 184 MB, nnU-Net v1 cropped 202 MB, nnU-Net v1 preprocessed 154 MB (low-res
stage) + 227 MB (full-res stage).
