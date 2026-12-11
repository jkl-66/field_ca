# PanTS benchmark reproduction

Goal: train the baseline models of the [PanTS benchmark table](https://github.com/MrGiovanni/PanTS#pants-benchmark-official-in-distribution-test-set)
on the official training set, evaluate them on the official in-distribution test set (901 cases), and release everything
needed to reproduce the numbers: preprocessing, training configuration, weights, predictions and the evaluation script.

Two deliverables are fixed:

1. **An evaluation script** that computes P-Sen, T-Sen, Spe, AUC and DSC: [`eval/pants_eval.py`](eval/pants_eval.py).
2. **Weights of the 11 models** in the table, each with the exact recipe that produced them.

This file is the runbook. It is written so that an assistant working on the cluster (GitHub Copilot or a person) can
execute it top to bottom without other context. **Read sections 1 to 4 before submitting anything.**

## Quick start on Discovery

The dataset paths used so far on Discovery are the defaults (`configs/discovery.yaml`), outputs go to
`<roots.work_root>/pants_benchmark` of the existing `configs/site.yaml`, and the Slurm settings of that file are reused.
Nothing has to be edited. From the repository root on a login node:

```bash
git pull
bash pants_benchmark/setup/fetch_code.sh                     # third-party code at pinned commits
for e in base nnunet unetpp mednext; do bash pants_benchmark/envs/$e.sh; done   # conda envs under <work>/envs/
python3 pants_benchmark/pb.py check                          # paths, environments, Slurm settings: everything must be ok/found
bash pants_benchmark/run/00_data.sh 16                       # inspect -> convert -> summary   (read section 5 before going on)
bash pants_benchmark/run/05_smoke.sh                         # 6-case end-to-end test of the three models (about 15 GPU-min each)
bash pants_benchmark/run/20_launch_all.sh                    # full training + test-set prediction + evaluation
```

Each command prints the job ids it submitted. Do not start a step before the previous one has passed its gate
(sections 5 and 8). `python3` on the login node needs PyYAML; otherwise `export PB_PYTHON=/path/to/python`.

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
   paths. Site settings live in `configs/site.yaml` (git-ignored); the only
   paths in this folder are the shared dataset defaults in `configs/discovery.yaml`. Reports go to `pants_benchmark/reports/` (section 9).
6. **Report what was run and what failed.** A missing or failed case is listed, never silently dropped.

---

## 2. Status (2026-12-11)

| Part | State | Verified how |
|---|---|---|
| Evaluation script | ready | Self-test; and on the official nnU-Net checkpoint it gives 82.1 / 77.5 / 90.0 / 0.911 / 51.1 against the model card's 82.12 / 78.15 / 90.13 / 0.912 / 51.88 ([`docs/METRICS.md`](docs/METRICS.md)) |
| npz inspection, npz to NIfTI | ready | 12 real PanTS cases put through R-Super's own preprocessing: restored HU identical (max difference 0 HU), label maps identical; unit tests for padded volumes and for the NIfTI orientation |
| nnU-Net (official recipe) | smoke-tested except prediction on a GPU | 6-case run: dataset build, preprocessing with the official plans, training with the official trainer (2 short epochs, checkpoint written), prediction on CPU and evaluation ([`docs/SMOKE_TEST.md`](docs/SMOKE_TEST.md)) |
| UNet++ | scripts written, **training loop not yet seen to finish** | Dataset build, planning, preprocessing pass; the training wrapper builds the trainer, loads data and starts the first forward pass. A full loop, predict and eval: not run yet. **Needs one decision** (section 7.2) |
| MedNeXt | scripts written, **training loop not yet seen to finish** | Dataset build, planning, preprocessing pass; the training wrapper builds the trainer, loads data and runs a forward pass. A full loop, predict and eval: not run yet |
| Environment scripts (`envs/*.sh`) | run on a fresh conda install | All four build and are found by `pb.py check`; about 21 GB in total |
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
| nnU-Net v1 unpacked `.npy` for training, per model | 210 MB | 1.8 TB each; **not created by default** (only with `PB_V1_UNPACK=1`) |

Plan for **about 2 TB** under `benchmark.work` for the three scripted models (compressed reading, the default). Check the quota
before step D1 and report it.

---

## 4. One-time setup

All commands are run from the repository root on a login node.

```bash
git pull
bash pants_benchmark/setup/fetch_code.sh            # third-party repos at pinned commits -> pants_benchmark/third_party/
```

**Paths.** `pb.py` resolves every setting in this order: `configs/site.yaml` section `benchmark:` (optional), then an
environment variable, then [`configs/discovery.yaml`](configs/discovery.yaml).

| Setting | Environment variable | Default |
|---|---|---|
| `npz_dir` | `PANTS_NPZ_DIR` | the npz cache used so far on Discovery (`configs/discovery.yaml`) |
| `train_csv` | `PANTS_TRAIN_CSV` | `PanTS_train.csv` next to it (`configs/discovery.yaml`) |
| `test_csv` | `PANTS_TEST_CSV` | `PanTS_test.csv` next to it (`configs/discovery.yaml`) |
| `work` | `PB_WORK_ROOT` | `<roots.work_root>/pants_benchmark` from `configs/site.yaml` |
| `gpu_time`, `segments` | | 48:00:00 and 4: one training job runs up to 48 h, four are chained per model |

Slurm account, QOS, partitions and GPU request come from the `slurm:` section of `configs/site.yaml`, as for the rest
of the repository. On another cluster, set the three paths in `benchmark:` (template in `configs/site.example.yaml`).

**Environments.** One conda environment per model, created at `<work>/envs/pb_<name>`, where `pb.py` finds it without
any configuration:

```bash
bash pants_benchmark/envs/base.sh       # data conversion + evaluation (CPU)
bash pants_benchmark/envs/nnunet.sh     # official PanTS nnU-Net fork (nnunetv2 2.8.1)
bash pants_benchmark/envs/unetpp.sh     # UNet++ (nnU-Net v1.6.4 fork, batchgenerators 0.21)
bash pants_benchmark/envs/mednext.sh    # MedNeXt (nnU-Net v1 fork)
```

PyTorch is pinned to 2.5.1 with CUDA 12.1 wheels; set `PB_TORCH_INDEX` for another CUDA build. Do not use a newer
PyTorch for UNet++ and MedNeXt: their checkpoints are loaded with `torch.load` defaults that changed in 2.6. UNet++ and
MedNeXt cannot share an environment (different `batchgenerators` versions). The four environments take about 21 GB. If a script fails, report the error and the output of `conda list` rather than
changing versions.

Check:

```bash
python3 pants_benchmark/pb.py check                 # every path "ok", every env "found", third_party listed
python3 pants_benchmark/eval/pants_eval.py --selftest
python3 pants_benchmark/tests/test_data.py
```

`pb.py` needs PyYAML in the login-node Python. If `python3` there has no `yaml`, set `PB_PYTHON=/path/to/env/bin/python`
before calling the env scripts and the drivers in `run/`.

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

Each stage is a separate job; training is a chain of jobs that resume.

```bash
bash pants_benchmark/run/05_smoke.sh [MODEL ...]                   # 6-case test of every stage (default: all three models)
bash pants_benchmark/run/20_launch_all.sh [MODEL ...]              # full run of the given models (default: nnunet unetpp mednext)
bash pants_benchmark/run/10_train_eval.sh MODEL                    # one model: raw -> preprocess -> train -> predict -> eval
bash pants_benchmark/run/10_train_eval.sh MODEL train predict eval # re-submit from a given stage (safe: finished work is skipped)
```

`20_launch_all.sh` makes the second nnU-Net v1 model wait for the first one's preprocessing. Set `PB_AFTER=<job id>` to make everything wait for another job. With the defaults one model is 2 CPU
jobs, 4 chained GPU training jobs, 4 prediction array tasks and 1 evaluation job.

Results land in `<work>/results/<model>/metrics.json`. If the last training job hits the wall time, Slurm cancels
predict and eval; submit `MODEL train predict eval` again.

Two things the drivers do on purpose:

- **Training runs on all training cases (`fold all`) and skips nnU-Net's final validation pass.** With `fold all`
  nnU-Net would otherwise run inference on every training case after the last epoch (days of GPU time).
- **UNet++ and MedNeXt read the compressed preprocessed files** instead of unpacking them to `.npy` (1.8 TB per
  model). Data loading costs more CPU per batch, so the training job asks for 16 CPUs. `PB_V1_UNPACK=1` restores
  nnU-Net v1's default if the disk allows.
- **GPU memory.** nnU-Net (ResEnc M) fits a 16 GB GPU. UNet++ and MedNeXt with 29 softmax classes need much more
  (not measured; request 40 GB or larger GPUs for them through `slurm.gpu_gres` or `extra_directives`).
- **Options are environment variables** (`PB_*`, listed at the top of `run/10_train_eval.sh`). They are written into
  each job script at submission, so a job does not depend on the shell that submitted it.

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
bash pants_benchmark/run/10_train_eval.sh unetpp
```

**Decision needed before the full run.** At the pinned commit the repository's loss is computed on one output only,
and it is the shallowest head (`x[-1]` = X0_1), while inference uses the deepest head (X0_5). The loop over the other
heads is commented out. As committed, the path that produces the prediction receives no gradient.
`models/unetpp/nnUNetPlusPlusTrainerV2_DS.py` changes only the loss wrapper: it applies the loss to all heads with
equal weights, which is the authors' own commented-out code and the deep supervision described in the UNet++ paper.
This reading comes from the source only; it has not been confirmed by a gradient check. `20_launch_all.sh` trains
UNet++ with the `_DS` trainer; leave `unetpp` out of its arguments to wait for the answer. The UNet++ author is the PI: **ask which loss the benchmark entry should use** (section 8).
To run the repository's trainer unchanged instead: `PB_UNETPP_TRAINER=nnUNetPlusPlusTrainerV2`.

### 7.3 MedNeXt

| | |
|---|---|
| Code | `third_party/MedNeXt` (nnU-Net v1 fork, entry points `mednextv1_*`) |
| Plans | the paper's planner `ExperimentPlanner3D_v21_customTargetSpacing_1x1x1`: 1 mm, patch 128³, batch 2 |
| Trainer | `nnUNetTrainerV2_MedNeXt_L_kernel3`: AdamW 1e-3, poly; 1000 x 250; deep supervision; mixed precision |
| Cost | Reported elsewhere: about 68 h on one A100 40 GB for L kernel 3; kernel 5 adds about 233 h |
| GPU memory | Reported 17 GB for L kernel 3 on datasets with few classes. With 29 output classes the loss alone holds several tensors of 2 x 29 x 128³ values, so plan for a 40 GB GPU or larger; not measured yet |

```bash
PB_AFTER=<unetpp preprocess job id> bash pants_benchmark/run/10_train_eval.sh mednext
# or simply: bash pants_benchmark/run/20_launch_all.sh unetpp mednext   (handles the ordering)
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
2. `bash pants_benchmark/run/00_data.sh 16`. Report the inspection and the two summaries.
   **Stop if a gate fails or the test set is incomplete.**
3. `bash pants_benchmark/run/05_smoke.sh`. For UNet++ and MedNeXt no complete training loop, prediction or evaluation
   has been seen to finish yet (`docs/SMOKE_TEST.md`); this is where a script error would show, within minutes. Pass: every job `COMPLETED` and
   `<work>/results/<model>_id991/metrics.json` has `"status": "OK"`. The numbers of a smoke run are meaningless.
   If a model fails, report the last 40 lines of its log and continue with the models that passed. Then delete the
   `*991*` folders under `<work>`.
4. `bash pants_benchmark/run/20_launch_all.sh` (or name the models that passed the smoke test). nnU-Net is the
   reference run: its result tells whether the data path is sound.
5. In parallel, evaluate the three official checkpoints on the converted test set (nnU-Net first; MedFormer and R-Super
   with the R-Super inference code). This shows what the cache geometry does to published numbers. For nnU-Net:
   `nnUNetv2_predict_from_modelfolder` with the Hugging Face model folder, then `eval/pants_eval.py`.
6. While the models train: get the open questions below answered and script the remaining models in the order of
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
  run/                    drivers: 00_data.sh, 05_smoke.sh, 10_train_eval.sh, 20_launch_all.sh
  configs/discovery.yaml  default dataset paths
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
| ``environment `<name>` not found`` | Run `bash pants_benchmark/envs/<name>.sh` (default place `<work>/envs/pb_<name>`), or set `benchmark.envs.<name>` in `configs/site.yaml` |
| `sbatch: QOSMaxSubmitJobPerUserLimit` | The driver submits up to 5 + `segments` + prediction array jobs per model. Lower `segments`, set `PB_PARTS=1`, or submit stage by stage |
| Inspection fails on `lesion_channel_matches_csv` | Wrong channel names. Check `<npz_dir>/list/label_names.yaml`; report the per-channel volume table printed by the script |
| Many cases `HU not restorable` | The cache was not written by `nii2npz.py` (different clip or normalisation). Stop and report the value ranges |
| UNet++: `cannot import name 'MultiThreadedAugmenter'` | `batchgenerators` is not 0.21 in the `unetpp` environment |
| v1 training starts "unpacking dataset" and fills the disk | `PB_V1_UNPACK` is set in the submitting shell; unset it and re-submit the training stage |
| Predict stage: "training not finished" | The training chain ended at the wall time. Submit `MODEL train predict eval` again |
| `nnUNetTrainer_onlyMirror01_PanCrop` not found | `third_party/nnUNet-PanTS-regions` is missing or `nnUNet_extTrainer` is unset (the stage script sets it) |
