# PanTS benchmark reproduction

Goal: train the baseline models of the [PanTS benchmark table](https://github.com/MrGiovanni/PanTS#pants-benchmark-official-in-distribution-test-set)
on the official training set, evaluate them on the official in-distribution test set (901 cases), and release everything
needed to reproduce the numbers: preprocessing, training configuration, weights, predictions and the evaluation script.

Two deliverables are fixed:

1. **An evaluation script** that computes P-Sen, T-Sen, Spe, AUC and DSC: [`eval/pants_eval.py`](eval/pants_eval.py).
2. **Weights of the 11 models** in the table, each with the exact recipe that produced them.

This file is the runbook. It is written so that an assistant working on the cluster (GitHub Copilot or a person) can
execute it top to bottom without other context. **Read sections 1 to 4 before submitting anything.**

---

## 1. Rules

1. **Faithful first.** Every model is first trained with the hyper-parameters of its original paper or repository
   ([`docs/HYPERPARAMS.md`](docs/HYPERPARAMS.md)). No tuning, no extra tricks, no early stopping on the test set. Changes
   come later and are recorded as separate runs.
2. **The test set is only predicted and scored.** No test case in any training list, no model selection on test results.
   `data/build_nnunet_raw.py` refuses to build a dataset whose training and test ids overlap.
3. **Third-party code is not edited.** It is pinned in [`setup/repos.tsv`](setup/repos.tsv) and checked out under
   `third_party/`. Anything we add lives in this folder (`models/<name>/`) and is documented.
4. **Every stage has a gate.** A stage that fails its gate stops the chain (`afterok`). Do not work around a failed gate:
   report it (section 9).
5. **Nothing site-specific is committed**: no data, no weights, no absolute paths, no user names, no job logs with
   paths. Paths live in `configs/site.yaml` (git-ignored). Reports go to `pants_benchmark/reports/` (section 9).
6. **Report what was run and what failed.** A missing or failed case is listed, never silently dropped.

---

## 2. Status (2026-12-10)

| Part | State | Verified how |
|---|---|---|
| Evaluation script | ready | Self-test; and on the official nnU-Net checkpoint it gives 82.1 / 77.5 / 90.0 / 0.911 / 51.1 against the model card's 82.12 / 78.15 / 90.13 / 0.912 / 51.88 ([`docs/METRICS.md`](docs/METRICS.md)) |
| npz inspection, npz to NIfTI | ready | 12 real PanTS cases put through R-Super's own preprocessing: restored HU identical (max difference 0 HU), label maps identical; unit tests for padded volumes and for the NIfTI orientation |
| nnU-Net (official recipe) | scripts written, **GPU stages not run** | Smoke test on 6 cases: dataset build and preprocessing with the official plans pass. Train, predict, eval: not run yet ([`docs/SMOKE_TEST.md`](docs/SMOKE_TEST.md)) |
| UNet++ | scripts written, **GPU stages not run** | Smoke test: dataset build, planning and preprocessing pass; trainer imports. Train, predict, eval: not run yet. **Needs one decision** (section 7.2) |
| MedNeXt | scripts written, **GPU stages not run** | Smoke test: dataset build, planning and preprocessing pass; trainer imports. Train, predict, eval: not run yet |
| Environment scripts (`envs/*.sh`) | written, **not run** | The package versions in them are the ones of the smoke-test environment; the scripts themselves (conda) were not executed |
| LHU-Net, SuPreM, Models Genesis, Universal Model, UniSeg, TransUNet | plan written, not scripted | Code audit only ([`docs/REMAINING_MODELS.md`](docs/REMAINING_MODELS.md)) |
| MedFormer, R-Super | official weights exist | To be evaluated with `eval/pants_eval.py`; retraining plan in `docs/REMAINING_MODELS.md` |

"Smoke test" means a 6-case, 2-epoch run on a development cluster. It checks that the scripts run; it says nothing
about accuracy. Nothing in this folder has been run on the full dataset yet.

---

## 3. What the data is and what it costs

The cluster holds PanTS as an **npz cache** written by R-Super's preprocessing (`abdomenatlas_3d.py` + `nii2npz.py`,
the format MedFormer and R-Super train on). Per case: `<ID>.npz` (image) and `<ID>_gt.npz` (masks).
Details and evidence: [`docs/DATA.md`](docs/DATA.md). The facts that matter here:

- Image: float32 `(Z, Y, X)`, already reoriented, **resampled to 1 x 1 x 1 mm**, HU clipped to [-991, 500] and
  **z-scored per volume**. Raw HU are not stored, but they can be recovered exactly (the two clip bounds give mean and std).
- Masks: int8 `(C, Z, Y, X)`, one binary channel per structure, channels in the **alphabetical order of the label names**
  (42 names in the AbdomenAtlas 3.0 cache; `pancreatic_lesion` is channel **33**, not 37).
- No spacing, origin or direction is stored. Spacing is 1 mm by construction and the orientation is fixed by the
  preprocessing (array axes point right, anterior, inferior); the converter writes that into the NIfTI header. The
  origin is lost and not needed.
- Ids are `BDMAP_########`. The split comes from two CSV files (train and test ids).
- **Known gap:** an earlier conversion on the cluster found 674 ids of the CSVs without npz files (672 train, 2 test).
  The test set must be complete (901). Section 8 lists this as an open question; the inspection step re-counts it.

Every framework except MedFormer needs NIfTI with HU, so the first stage converts npz to NIfTI once and all models
share it.

Disk estimates for the full dataset (measured on the smoke test, scaled by voxel count; about 30 M voxels per case):

| Item | Per case | About 9,200 cases |
|---|---|---|
| NIfTI (HU int16 + label map) | 27 MB | 0.25 to 0.3 TB |
| nnU-Net v2 preprocessed (blosc2) | 31 MB | 0.3 TB |
| nnU-Net v1 cropped data (shared by UNet++ and MedNeXt) | 34 MB | 0.3 TB |
| nnU-Net v1 preprocessed, per model (low-res + full-res stage, compressed) | 64 MB | 0.55 TB each |
| nnU-Net v1 unpacked `.npy` for training, per model | 210 MB | 1.8 TB each, **avoid**: set `PB_V1_COMPRESSED=1` |

Plan for **about 2 TB** under `benchmark.work` for the three scripted models with `PB_V1_COMPRESSED=1`. Check the quota
before step D1 and report it.

---

## 4. One-time setup

All commands are run from the repository root on a login node.

```bash
git pull
bash pants_benchmark/setup/fetch_code.sh            # third-party repos at pinned commits -> pants_benchmark/third_party/
```

Add a `benchmark:` section to `configs/site.yaml` (template in `configs/site.example.yaml`). The `slurm:` section that
already exists there is reused.

```yaml
benchmark:
  npz_dir: /path/to/npz_cache                # <ID>.npz and <ID>_gt.npz
  train_csv: /path/to/PanTS_train.csv        # column "BDMAP ID"
  test_csv: /path/to/PanTS_test.csv
  work: /path/to/large_storage/pants_benchmark
  gpu_time: "48:00:00"                       # wall time of one training job; training resumes from its checkpoint
  segments: 4                                # chained training jobs submitted per model
  envs: {}                                   # filled in by the env scripts below
```

Create the environments (each script prints the line to paste under `benchmark.envs`):

```bash
bash pants_benchmark/envs/base.sh    /path/to/envs/pb_base       # data conversion + evaluation (CPU)
bash pants_benchmark/envs/nnunet.sh  /path/to/envs/pb_nnunet     # official PanTS nnU-Net fork (nnunetv2 2.8.1)
bash pants_benchmark/envs/unetpp.sh  /path/to/envs/pb_unetpp     # UNet++ (nnU-Net v1.6.4 fork, batchgenerators 0.21)
bash pants_benchmark/envs/mednext.sh /path/to/envs/pb_mednext    # MedNeXt (nnU-Net v1 fork)
```

The PyTorch build defaults to CUDA 12.1 wheels; set `PB_TORCH_INDEX` for another CUDA version. UNet++ and MedNeXt
cannot share an environment (they need different `batchgenerators` versions).

Check:

```bash
python3 pants_benchmark/pb.py check                 # paths, environments, third_party
python3 pants_benchmark/eval/pants_eval.py --selftest
python3 pants_benchmark/tests/test_data.py
```

`pb.py` needs PyYAML in the login-node Python. If `python3` there has no `yaml`, set `PB_PYTHON=/path/to/env/bin/python`
before calling the drivers in `run/`.

---

## 5. Data chain (run once)

```bash
bash pants_benchmark/run/00_data.sh 16        # inspect -> convert (16 array tasks) -> summary
```

| Step | Script | Output | Gate |
|---|---|---|---|
| D0 inspect | `data/inspect_npz.py` | `<work>/reports/NPZ_INSPECT.json`, `missing_train.txt`, `missing_test.txt` | all `gates` true (below) |
| D1 convert | `data/npz_to_nifti.py` | `<work>/nifti/{Tr,Te}/<ID>/ct.nii.gz`, `label.nii.gz`, `receipt.json` | per case: HU restorable |
| D1 summary | `data/npz_to_nifti.py --summary` | `<work>/nifti/{Tr,Te}_SUMMARY.json`, `{Tr,Te}_ids.txt` | read it (below) |

**D0 gates.** The conversion starts only if the inspection exits 0. It samples 60 cases and checks:

- `lesion_channel_matches_csv`: the channel named `pancreatic_lesion` is non-empty exactly for the cases the CSV calls
  lesion-positive (agreement of at least 0.90). This is the check that catches a wrong channel order.
- `organ_volumes_anatomical`: liver, spleen, kidneys and pancreas channels have anatomical volumes.
- `hu_restorable`: both clip bounds are hit in at least 99% of the sampled volumes.
- `orientation_is_RAI`: the arrays have the orientation R-Super writes (x grows to the patient's right, z to inferior).
  The NIfTI header written by the converter relies on it; with a wrong header the official nnU-Net reader, which
  reorients by the header, would feed mirrored anatomy to the network.
- `mask_binary`, `arrays_readable`.

If D0 fails, **stop and report `NPZ_INSPECT.json`**. The usual cause is the label-name list: the script reads
`<npz_dir>/list/label_names.yaml` when it exists and otherwise falls back to R-Super's 42-name or 26-name list.

**After D1, read the two summaries and report these numbers** (section 9):

- `n_csv`, `n_ok`, `n_failed`, `n_not_converted` for train and test. **Test must be 901 of 901.** If it is not, the
  benchmark cannot be reported as official until the missing cases are obtained (section 8, question 2).
- `n_lesion_positive_by_mask` against `n_lesion_positive_by_csv` (official test set: 151 positive, 750 negative).
- `csv_positive_but_empty_mask` and `mask_positive_but_csv_negative` (ids). The benchmark defines positives by the mask.

The label map uses the **official PanTS ids** (0 to 28, lesion = 28), so the official nnU-Net plans, trainer and
checkpoint work unchanged. `pancreatic_duct` (21) has no channel in the cache and is therefore absent;
`celiac_trunk` is written as `celiac_artery` (5). Neither affects the lesion metrics.

---

## 6. Evaluation

```bash
python pants_benchmark/eval/pants_eval.py --gt_dir GT --pred_dir PRED --ids test_ids.txt --out OUT --name "model"
```

It reads hard label maps (lesion = 28 by default), requires a prediction for every id, and writes `metrics.json`,
`per_case.csv` and `table_row.md`. Definitions (those of the script released with the official nnU-Net model; full
text and the validation in [`docs/METRICS.md`](docs/METRICS.md)):

| Metric | Definition |
|---|---|
| P-Sen, Spe | Patient is called positive when the predicted lesion volume exceeds a threshold (mm³). Reported at the threshold whose specificity is closest to 0.9 |
| AUC | Area under the sensitivity/specificity points of the volume-threshold sweep |
| T-Sen | Share of lesion-positive patients with lesion Dice of at least 0.1 |
| DSC | Mean lesion Dice over lesion-positive patients |

The script also reports a lesion-wise sensitivity by connected component, the "any voxel" operating point and bootstrap
intervals. These are extra; the table uses the five numbers above.

Evaluation happens on the 1 mm grid of the cache, because that is the only geometry the cache has (the R-Super
repository evaluates PanTS the same way). The official nnU-Net numbers were computed on the native grid. Expect small
differences for that reason alone.

---

## 7. Models

One driver runs a model end to end. Each stage is a separate job; training is a chain of jobs that resume.

```bash
bash pants_benchmark/run/10_train_eval.sh MODEL                    # raw -> preprocess -> train -> predict -> eval
bash pants_benchmark/run/10_train_eval.sh MODEL train predict eval # re-submit from a given stage (safe: finished work is skipped)
```

Results land in `<work>/results/<model>/metrics.json`. If the last training job hits the wall time, Slurm cancels
predict and eval; submit `MODEL train predict eval` again.

Two things the drivers do on purpose:

- **Training runs on all training cases (`fold all`) and skips nnU-Net's final validation pass.** With `fold all`
  nnU-Net would otherwise run inference on every training case after the last epoch (days of GPU time).
- **Set `PB_V1_COMPRESSED=1` for UNet++ and MedNeXt** unless there is room for 1.8 TB of unpacked arrays per model.
  It makes data loading slower (more CPU per batch); give the training job 16 or more CPUs.

### 7.1 nnU-Net: the official PanTS recipe

| | |
|---|---|
| Code | `third_party/nnUNet-PanTS-regions` (nnunetv2 2.8.1 fork of the PanTS submission) |
| Plans | the **official** `plans.json` and fingerprint (`assets/official_nnunet/`), not re-planned: 1 mm, patch 112 x 128 x 160, batch 2, ResEnc M |
| Trainer | `nnUNetTrainer_onlyMirror01_PanCrop`: foreground crops only on pancreas labels (17 to 21, 28); mirroring on axes 0 and 1 |
| Schedule | SGD 0.01, Nesterov 0.99, weight decay 3e-5, poly; 1000 epochs x 250 iterations; region loss (Dice + BCE) |
| Cost | Official log: about 93 s per epoch, 26 h on one A100 |

```bash
bash pants_benchmark/run/10_train_eval.sh nnunet
```

Differences from the official run, all forced by the cache: images are already at 1 mm (official: resampled from
native spacing by nnU-Net), HU below -991 are clipped (official clip: -1000), about 8,300 training cases instead of
9,000 if the gap in section 3 is confirmed, no `pancreatic_duct` label. This model is the **reference run**: if it
lands near the published 50.9% DSC, the data path is sound for every other model.

### 7.2 UNet++

| | |
|---|---|
| Code | `third_party/UNetPlusPlus/pytorch` (nnU-Net v1.6.4 fork with `Generic_UNetPlusPlus`, 3D) |
| Plans | stock `ExperimentPlanner3D_v21` (`nnUNetPlansv2.1`), `3d_fullres` |
| Trainer | `nnUNetPlusPlusTrainerV2_DS` (ours, see below); SGD 0.01, Nesterov 0.99, poly; 1000 x 250; Dice + CE |

```bash
PB_V1_COMPRESSED=1 bash pants_benchmark/run/10_train_eval.sh unetpp
```

**Decision needed before the full run.** At the pinned commit the repository's loss is computed on one output only,
and it is the shallowest head (`x[-1]` = X0_1), while inference uses the deepest head (X0_5). The loop over the other
heads is commented out. As committed, the path that produces the prediction receives no gradient.
`models/unetpp/nnUNetPlusPlusTrainerV2_DS.py` changes only the loss wrapper: it applies the loss to all heads with
equal weights, which is the authors' own commented-out code and the deep supervision described in the UNet++ paper.
This reading comes from the source only; it has not been confirmed by a gradient check. The UNet++ author is the PI: **ask which loss the benchmark entry should use** (section 8).
To run the repository's trainer unchanged instead: `PB_UNETPP_TRAINER=nnUNetPlusPlusTrainerV2`.

### 7.3 MedNeXt

| | |
|---|---|
| Code | `third_party/MedNeXt` (nnU-Net v1 fork, entry points `mednextv1_*`) |
| Plans | the paper's planner `ExperimentPlanner3D_v21_customTargetSpacing_1x1x1`: 1 mm, patch 128³, batch 2 |
| Trainer | `nnUNetTrainerV2_MedNeXt_L_kernel3`: AdamW 1e-3, poly; 1000 x 250; deep supervision; mixed precision |
| Cost | Reported elsewhere: about 68 h on one A100 40 GB for L kernel 3; kernel 5 adds about 233 h |

```bash
PB_V1_COMPRESSED=1 PB_AFTER=<unetpp preprocess job id> bash pants_benchmark/run/10_train_eval.sh mednext
```

Default is size L, kernel 3: a configuration of the paper that needs a single training. The paper's headline model is
L kernel 5 initialised from the kernel-3 model (UpKern): `... mednext train_k5` then
`PB_MEDNEXT_KERNEL=5 ... mednext predict eval`. Run it only if the GPU budget allows. Other sizes: `PB_MEDNEXT_SIZE=S|B|M`.

UNet++ and MedNeXt share the raw and cropped nnU-Net v1 folders. **Do not run their `preprocess` stages at the same
time**; chain the second after the first with `PB_AFTER`.

### 7.4 The other models

LHU-Net, SuPreM, Models Genesis, Universal Model, UniSeg and TransUNet are not scripted yet. Each needs a decision or
an adapter that should not be improvised; the plan, the original hyper-parameters and the open points per model are in
[`docs/REMAINING_MODELS.md`](docs/REMAINING_MODELS.md). Do not start them before section 8 is answered.

---

## 8. Order of work

1. Setup (section 4). Report `pb.py check`.
2. `run/00_data.sh`. Report the inspection and the two summaries. **Stop if a gate fails or the test set is incomplete.**
3. Evaluate the three official checkpoints on the converted test set (nnU-Net first; MedFormer and R-Super with the
   R-Super inference code on the npz test cases). This shows what the cache geometry does to published numbers before
   any training. For nnU-Net: `nnUNetv2_predict_from_modelfolder` with the Hugging Face model folder, then `eval/pants_eval.py`.
4. **Smoke-test each model on the cluster before the full run** (a 6-case dataset under another id, 2 short epochs,
   then prediction and evaluation; about 15 minutes of GPU time per model):
   `PB_DATASET_ID=991 PB_LIMIT=6 PB_SMOKE_EPOCHS=2 PB_SMOKE_ITERS=20 PB_PARTS=1 bash pants_benchmark/run/10_train_eval.sh MODEL`.
   The GPU stages (train, predict, eval) have not been run anywhere yet (`docs/SMOKE_TEST.md`); this is where a script
   error would show. The metrics of a smoke run are meaningless. Report the outcome, then delete `*991*` outputs.
5. Start the three trainings as soon as GPUs are free, nnU-Net first:
   `nnunet`, then `unetpp` (after the loss decision; the preprocessing can start now), then `mednext`.
6. While they train: answer the open questions below and script the remaining models in the order of
   `docs/REMAINING_MODELS.md`.

Open questions for the PI (also in `docs/REMAINING_MODELS.md`):

1. Which script and version produced the numbers in the PanTS table? The nnU-Net model card (82.1 / 78.2 / 90.1 /
   0.912 / 51.9) and the table (83.4 / 76.2 / 90.1 / 0.902 / 50.9) differ for the same model.
2. The npz cache misses 674 ids of the CSVs, two of them test cases. Where are they? And is there an official
   `BDMAP` to `PanTS` id table (needed for a public release that others can match to the public data)?
3. UNet++: which loss (section 7.2)?
4. For the empty rows, is the intended setup each original repository (what this folder does) or one shared framework?
   Which variant for MedNeXt (L kernel 3 or kernel 5), SuPreM (backbone), UniSeg (fine-tune the released multi-task
   weights or train from scratch), TransUNet (2D or 3D)?
5. Should the public release mirror the data or ship download and preprocessing scripts with checksums?

---

## 9. What to report back

Create `pants_benchmark/reports/<date>_<topic>.md` and commit it (text only). Include:

- the command that was run and the job ids;
- for data: `NPZ_INSPECT.json` gates, coverage counts, the two `*_SUMMARY.json` (copy the numbers, not the id lists),
  disk used and quota;
- for training: model, trainer and plans identifiers, epochs completed, seconds per epoch, GPU type, final training
  loss, any restart;
- for evaluation: the content of `table_row.md` and the `primary`, `extra` and `ci95` blocks of `metrics.json`,
  number of test cases scored, and the list of missing predictions (it must be empty);
- every error, with the last lines of the log (remove absolute paths and user names).

Never commit: images, masks, npz, checkpoints, id lists of the dataset, `configs/site.yaml`, raw Slurm logs.
Weights and predictions go to the release storage, not to git.

---

## 10. Layout

```
pants_benchmark/
  README.md               this runbook
  pb.py                   job helper: reads configs/site.yaml, writes and submits Slurm scripts
  run/                    drivers: 00_data.sh, 10_train_eval.sh
  data/                   inspect_npz.py, npz_to_nifti.py, build_nnunet_raw.py, labels.py, common.py
  eval/pants_eval.py      the evaluation script
  models/<name>/          stage scripts and the few files we add per model
  envs/                   one script per environment
  setup/                  repos.tsv (pinned commits), fetch_code.sh
  assets/official_nnunet/ plans.json, dataset.json, dataset_fingerprint.json of the official nnU-Net release
  third_party/            git submodules (not edited)
  docs/                   DATA, METRICS, HYPERPARAMS, REMAINING_MODELS, SMOKE_TEST, details/
  reports/                run reports written on the cluster (section 9)
  tests/                  unit tests of the data path
```

## 11. Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `benchmark.envs.<name> missing` | Run `envs/<name>.sh` and paste the printed line into `configs/site.yaml` |
| `sbatch: QOSMaxSubmitJobPerUserLimit` | The driver submits up to 5 + `segments` + prediction array jobs per model. Lower `segments`, set `PB_PARTS=1`, or submit stage by stage |
| Inspection fails on `lesion_channel_matches_csv` | Wrong channel names. Check `<npz_dir>/list/label_names.yaml`; report the per-channel volume table printed by the script |
| Many cases `HU not restorable` | The cache was not written by `nii2npz.py` (different clip or normalisation). Stop and report the value ranges |
| UNet++: `cannot import name 'MultiThreadedAugmenter'` | `batchgenerators` is not 0.21 in the `unetpp` environment |
| v1 training starts "unpacking dataset" and fills the disk | `PB_V1_COMPRESSED=1` was not set |
| Predict stage: "training not finished" | The training chain ended at the wall time. Submit `MODEL train predict eval` again |
| `nnUNetTrainer_onlyMirror01_PanCrop` not found | `third_party/nnUNet-PanTS-regions` is missing or `nnUNet_extTrainer` is unset (the stage script sets it) |
