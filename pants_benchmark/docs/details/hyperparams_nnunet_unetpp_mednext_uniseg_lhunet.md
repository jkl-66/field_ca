# Original hyper-parameters for faithful PanTS baselines: nnU-Net, UNet++, MedNeXt, UniSeg, LHU-Net

Research date: 2026-12-10. Reading only: no training, no inference, no installation, and no change to any clone.
PyTorch is not installed on the machine used for this audit, so every statement about run-time behaviour comes from reading code, not from executing it.

## 0. Sources and conventions

### 0.1 Tags

- **[paper]**: stated in the paper (arXiv id, version and section given).
- **[code]**: read in the repository at the commit listed below (`<repo>/<path>:<line>`).
- **[inferred]**: my conclusion from paper and code; not stated verbatim and not executed.
- In the hyper-parameter tables the *Paper* column is [paper] and the *Code* column is [code] unless a cell says otherwise.
- **MISMATCH** marks a disagreement between paper and code.

### 0.2 Repositories (shallow clones, read-only)

| repo | HEAD | date | note |
|---|---|---|---|
| nnUNet (MIC-DKFZ/nnUNet) | `3a1662f8` | 2026-12-07 | `pyproject.toml:3` version 2.9.0 |
| UNetPlusPlus (MrGiovanni/UNetPlusPlus) | `e9153d42` | 2026-08-25 | `pytorch/setup.py` declares nnunet 1.6.4; the GitHub commits API lists a single commit (`3a771201`, 2020-12-01) for the trainer, network and loss files |
| MedNeXt (MIC-DKFZ/MedNeXt) | `0b78ed86` | 2024-11-02 | nnU-Net v1 fork, package `nnunet_mednext` |
| UniSeg (yeerwen/UniSeg) | `e3ae40de` | 2023-11-05 | two nnU-Net v1 trees: `Upstream/nnunet`, `Downstream/nnunet` |
| LHUNet (xmindflow/LHUNet) | `63e2f45e` | 2026-01-30 | overwrites files of an nnU-Net v2 checkout |
| MIC-DKFZ/nnUNet full history | `origin/master` = `3a1662f8` | 2026-12-07 | fresh full clone, 2087 commits, used only for Section 5.5 |
| edomerli/nnUNet-PanTS-regions (GitHub, `master`) | tree `24a7ab3f` | — | `readme.md`, the iso planner and `pyproject.toml` were re-fetched for this report. The cached `hf_cards/github_edomerli/README.md` is a "404: Not Found" stub and was not used |

### 0.3 Papers

All papers were fetched successfully from `arxiv.org/html/<id>` (HTML rendering; some table layout is lost in text conversion).

| arXiv id | version read | paper |
|---|---|---|
| 1809.10486 | v1 | nnU-Net: Self-adapting Framework for U-Net-Based Medical Image Segmentation (2018) |
| 1904.08128 | v2 | Automated Design of Deep Learning Methods for Biomedical Image Segmentation: the preprint of the Nature Methods nnU-Net paper, with Methods and Supplementary. Not in the original list; added because 1809.10486 does not describe the current training scheme |
| 2404.09556 | v2 | nnU-Net Revisited |
| 1912.05074 | v2 | UNet++ (TMI) |
| 1807.10165 | v1 | UNet++ (DLMIA 2018) |
| 2303.09975 | v5 | MedNeXt |
| 2304.03493 | v1 | UniSeg |
| 2404.05102 | v3 | LHU-Net |

Nothing in this report is filled from memory.

### 0.4 What this report adds to or corrects in the earlier audit (`audit_nnunet_family.md`)

- LHU-Net's nnU-Net base version: the audit guessed "about v2.6.x". Measured here: **v2.6.2** (Section 5.5).
- UniSeg fine-tuning length: the audit says "100 epoch × 550 iter/epoch". The downstream trainer sets 250 iterations per epoch (`UniSeg/Downstream/nnunet/training/network_training/UniSeg_Trainer_DS.py:48,54`), so it is 25,000 iterations, which matches the paper (Section 4).
- MedNeXt variant: the audit says the paper does not single out a size. The paper reports all eight variants in cross-validation, and its test-set headline is MedNeXt-L with 5×5×5 kernels and UpKern (Section 3.3).
- The official PanTS training command also carries `-np ${SLURM_CPUS_PER_TASK}` (fork `readme.md:32`); otherwise the audit's commands are confirmed.
- New findings: paper/code mismatches for all five models, three blocking code issues (UNet++ loss wrapper, LHU-Net loss weights and LHU-Net inference patch-size hack), and UNet++ itself, which the audit did not cover.

### 0.5 Three things to settle before any GPU time is spent

1. **UNet++**: as committed, the loss wrapper supervises only the shallowest nested output while inference returns the deepest one (Section 2.2). This must be confirmed with a one-iteration gradient check and the intended loss must be chosen.
2. **LHU-Net**: `env_creation.sh` installs nnU-Net master, but the overwritten files are v2.6.2-based (Section 5.5). Pin nnU-Net to tag `v2.6.2`.
3. **UniSeg**: the paper's protocol for a new dataset is fine-tuning the 11-task weights, which were trained on external data including MSD Pancreas (Section 4.3). Whether that is acceptable for the benchmark is a decision for the PI.

---

## 1. nnU-Net

Two papers describe two different training schemes. The code matches the later one.

- arXiv 1809.10486v1 (the id the PanTS leaderboard cites): Adam, plateau schedule, early stopping.
- arXiv 1904.08128v2 (Nature Methods version): SGD, poly schedule, fixed 1000 epochs. nnU-Net v2 implements this one.

### 1.1 Hyper-parameter table (default `nnUNetTrainer`, `3d_fullres`)

Code = nnUNet master 2.9.0. `T` = `nnunetv2/training/nnUNetTrainer/nnUNetTrainer.py`.

| item | Paper 1809.10486v1 | Paper 1904.08128v2 | Code | agreement |
|---|---|---|---|---|
| optimiser | Adam (Sec. 2.3) | SGD with Nesterov momentum (Methods, "Training schedule") | `torch.optim.SGD(..., nesterov=True)`, `T:666-667` | **MISMATCH** with 1809.10486; matches 1904.08128 |
| initial LR | 3e-4 | 0.01 | `initial_lr = 1e-2`, `T:201` | **MISMATCH** with 1809.10486 |
| LR schedule | divide by 5 when the training-loss moving average has not improved by 5e-3 in 30 epochs; stop when validation has not improved in 60 epochs and LR < 1e-6 | poly, (1 − epoch/epoch_max)^0.9 | `PolyLRScheduler`, exponent 0.9, stepped per epoch, `nnunetv2/training/lr_scheduler/polylr.py:5,18`; `T:669` | **MISMATCH** with 1809.10486 |
| momentum | not applicable | 0.99 | 0.99, `T:667` | ok |
| weight decay | not stated | not stated | 3e-5, `T:202` | code only |
| epochs | open-ended (early stopping) | 1000 | 1000, `T:207` | **MISMATCH** with 1809.10486 |
| iterations per epoch | 250 | 250 | 250 training, 50 validation, `T:205-206` | ok |
| batch size | 2 at 128³; never below 2; capped at 5% of dataset voxels | at least 2; 5% cap | planner output: minimum 2, 5% cap (`default_experiment_planner.py:63,66,378`) | ok |
| patch size | starts at 128³, aspect ratio follows the median shape | starts at the median shape and shrinks until the GPU budget is met | planner output, `default_experiment_planner.py:300-378` | ok |
| GPU budget | "limited by GPU memory" | "configured to utilize 11GB" (Appendix G.2) | reference target 8 GB, `default_experiment_planner.py:26,57` | nominal **MISMATCH** (11 vs 8 GB) |
| target spacing | median spacing | median per axis; 10th percentile on the coarse axis when spacing and voxel anisotropy both exceed 3 | `default_experiment_planner.py:171,191`; `nnunetv2/configuration.py:7` | ok |
| resampling | image cubic spline, label nearest neighbour | image cubic; label linear on one-hot | image order 3, label order 1, `order_z` 0, `default_experiment_planner.py:124,131` | ok with 1904.08128 |
| CT normalisation | clip to [0.5, 99.5] percentiles of foreground voxels, then z-score with the foreground mean and SD of the whole dataset | same | `CTNormalization`, `nnunetv2/preprocessing/normalization/default_normalization_schemes.py:63-78` | ok |
| loss | Dice + cross-entropy | Dice + cross-entropy | `DC_and_CE_loss`, weights 1:1, `smooth=1e-5`, `do_bg=False`, `T:546-548`; `DC_and_BCE_loss` when the dataset defines regions, `T:540-542` | ok |
| deep supervision | not mentioned | yes, all but the two lowest resolutions, weights halve per level and sum to 1 | on (`T:209`); weights 1/2^i, last one 0, normalised, `T:563-577` | ok with 1904.08128 |
| architecture | plain U-Net, 30 base features, leaky ReLU 1e-2, instance norm | plain U-Net, 2 conv blocks per level, 32 base features, cap 320 (3D) and 512 (2D), strided-conv down, transposed-conv up | `PlainConvUNet`, 32 base, max 320 / 512, 2 convs per stage, `default_experiment_planner.py:50,61-65` | **MISMATCH** with 1809.10486 (30 vs 32) |
| rotation / scaling | random rotations and scaling | p = 0.2 each; angle U(−30°, 30°) per axis for isotropic 3D; scale U(0.7, 1.4) (Appendix D) | `p_rotation=0.2`, ±30°, `p_scaling=0.2`, `scaling=(0.7, 1.4)`, `T:895-899`, `T:581-603` | ok |
| elastic deformation | yes | not in the list | `p_elastic_deform=0`, `T:896` | **MISMATCH** with 1809.10486 |
| Gaussian noise | — | p = 0.15, variance U(0, 0.1) | p = 0.1, variance (0, 0.1), `T:909-913` | **MISMATCH** (0.15 vs 0.1) |
| Gaussian blur | — | p = 0.2, per channel 0.5, sigma U(0.5, 1.5) | p = 0.2, per channel 0.5, sigma (0.5, 1.0), `T:916-921` | **MISMATCH** (sigma upper bound) |
| brightness | — | p = 0.15, multiplier U(0.7, 1.3) | p = 0.15, (0.75, 1.25), `T:924-928` | **MISMATCH** |
| contrast | — | p = 0.15, factor U(0.65, 1.5) | p = 0.15, (0.75, 1.25), `T:931-936` | **MISMATCH** |
| low-resolution simulation | — | p = 0.25, per channel 0.5, downsampling factor U(1, 2) | p = 0.25, per channel 0.5, scale (0.5, 1), `T:939-946` | ok |
| gamma | yes | p = 0.15, gamma U(0.7, 1.5); inverted variant p = 0.15 | inverted p = 0.1 (`T:949-955`); non-inverted p = 0.3 (`T:958-964`); gamma (0.7, 1.5) | **MISMATCH** |
| mirroring | yes | all axes, p = 0.5 | axes (0, 1, 2) for 3D, `T:603`, `T:968` | ok |
| foreground oversampling | more than a third of the samples contain a random foreground class | 33.3% of patches forced foreground, minimum 1 | 0.33, deterministic (the last `round(bs·0.67)`-th samples onward), `T:203-204`; `nnunetv2/training/dataloading/data_loader.py:160` | ok |
| mixed precision | not mentioned | yes | `autocast` + `GradScaler` on CUDA, `T:219,1175` | ok |
| gradient clipping | not stated | not stated | norm 12, `T:1183,1188` | code only |
| sliding-window overlap | patch size / 2 | half a patch, Gaussian weighting | `tile_step_size=0.5`, `use_gaussian=True`, `nnunetv2/inference/predict_from_raw_data.py:48-49` | ok |
| TTA | mirroring along all valid axes | mirroring along all axes | on by default over the trainer's mirror axes (`predict_from_raw_data.py:50,605`); `--disable_tta` turns it off | ok |
| folds / ensembling | 5-fold CV, ensemble of 5; best of 2D / 3D / cascade or pairs | same | default `-f 0 1 2 3 4`; `all` trains on everything | ok |
| parameter count | not stated | not stated | not printed by the code | — |

[inferred] The augmentation numbers of Appendix D of 1904.08128 are identical to the v1 function `get_insaneDA_augmentation` (`UNetPlusPlus/pytorch/nnunet/training/data_augmentation/default_data_augmentation.py:499-510`). The default v1 trainer (`get_moreDA_augmentation`, same file `:348-371`) and nnU-Net v2 use the milder values in the *Code* column. Running the code as released is therefore the reproducible choice; the paper's appendix does not describe the default trainer exactly.

### 1.2 Residual-encoder presets (arXiv 2404.09556v2)

| item | Paper | Code |
|---|---|---|
| what they are | "new nnU-Net ResEnc presets, which use nnU-Net's existing automatic adaptation of batch and patch sizes to target varying VRAM budgets (M, L, XL)" (Sec. 3.1) | `nnUNetPlannerResEncM` / `L` / `XL`, `nnunetv2/experiment_planning/experiment_planners/residual_unets/residual_encoder_unet_planners.py:198,224,249` |
| VRAM targets | measured 9.10 / 22.70 / 36.60 GB (Table 1) | planner targets 8 / 24 / 40 GB (`:203,229,254`) |
| plans names | — | `nnUNetResEncUNetMPlans`, `nnUNetResEncUNetLPlans`, `nnUNetResEncUNetXLPlans` (`:204,230,255`) |
| encoder blocks per stage | not listed | (1, 3, 4, 6, 6, 6, ...), 1 conv per decoder stage (`:29-30`) |
| batch-size cap | — | 5% cap removed (`max_dataset_covered = 1`, `:221,246,271`) |
| training scheme | all methods trained from scratch with their default configuration (Sec. 3.1) | same `nnUNetTrainer` as Section 1.1 |
| recommended default | — | "We recommend nnU-Net ResEnc L as the new default" (`documentation/resenc_presets.md:55`) |

### 1.3 Documented command sequence (nnU-Net v2)

[code] From `documentation/how_to_use_nnunet.md:42,87,243` and `documentation/resenc_presets.md:59,65`. Entry points are registered in `pyproject.toml:64-71`.

```bash
export nnUNet_raw=...  nnUNet_preprocessed=...  nnUNet_results=...

# vanilla nnU-Net
nnUNetv2_plan_and_preprocess -d DATASET_ID --verify_dataset_integrity
nnUNetv2_train DATASET_ID 3d_fullres FOLD            # FOLD in 0..4, or "all"
nnUNetv2_predict -i INPUT_FOLDER -o OUTPUT_FOLDER -d DATASET_ID -c 3d_fullres

# ResEnc preset (pick M, L or XL)
nnUNetv2_plan_and_preprocess -d DATASET_ID -pl nnUNetPlannerResEncM
nnUNetv2_train DATASET_ID 3d_fullres FOLD -p nnUNetResEncUNetMPlans
nnUNetv2_predict -i INPUT_FOLDER -o OUTPUT_FOLDER -d DATASET_ID -c 3d_fullres -p nnUNetResEncUNetMPlans
```

Identifiers verified in the clone:

- default trainer `nnUNetTrainer` and default plans `nnUNetPlans` (`nnunetv2/run/run_training.py:348,350`);
- default planner `ExperimentPlanner` (`nnunetv2/experiment_planning/plan_and_preprocess_entrypoints.py:163`);
- `nnUNetTrainer_onlyMirror01` (`nnunetv2/training/nnUNetTrainer/variants/data_augmentation/nnUNetTrainerNoMirroring.py:38`).

### 1.4 Exact recipe of the official PanTS model

Sources: `hf_cards/nnUNet-PanTS-regions/{plans.json, dataset.json, fold_all/debug.json, fold_all/training_log_*.txt}`, `hf_cards/github_edomerli/{nnUNetTrainerPanCrop.py, data_loader_pancrop.py}`, and the fork's `readme.md`, `pyproject.toml` and `residual_encoder_unet_iso_planners.py`.

Commands (fork `readme.md:32-33,48-51`), PanTS as dataset id 3:

```bash
export nnUNet_extTrainer=/path_to_fork/nnunetv2/custom_code
nnUNetv2_plan_and_preprocess -d 3 -pl nnUNetPlannerResEncMIso1x1x1 -c 3d_fullres -np ${SLURM_CPUS_PER_TASK}
nnUNetv2_train 3 3d_fullres all -tr nnUNetTrainer_onlyMirror01_PanCrop -p nnUNetResEncUNetMPlansIso1x1x1 --c
nnUNetv2_predict_from_modelfolder -m MODEL_FOLDER -i IMAGES_TS -o OUT -f all -chk checkpoint_final.pth --disable_progress_bar
```

| item | value | source |
|---|---|---|
| framework | nnunetv2 2.8.1 fork (`requires-python >= 3.10`, `torch>=2.1.2,!=2.9.*`, `blosc2>=3.3.2`) | fork `pyproject.toml:3-4,33,54` |
| planner | `nnUNetPlannerResEncMIso1x1x1`: subclass of `nnUNetPlannerResEncM` (8 GB target) whose `determine_fullres_target_spacing` returns [1, 1, 1] and whose data identifier is not shared with other plans | fork `residual_encoder_unet_iso_planners.py:8-27`; `plans.json` `experiment_planner_used` |
| plans name | `nnUNetResEncUNetMPlansIso1x1x1` | `plans.json` `plans_name` |
| trainer | `nnUNetTrainer_onlyMirror01_PanCrop` | `nnUNetTrainerPanCrop.py:28` |
| configuration / fold | `3d_fullres`, fold `all` (all 9000 training cases, no validation split, no ensemble) | `debug.json`; `dataset.json` `numTraining` |
| spacing | 1.0 × 1.0 × 1.0 mm | `plans.json` |
| patch / batch | [112, 128, 160] / 2 | `plans.json` |
| network | `ResidualEncoderUNet`, 6 stages, features 32-64-128-256-320-320, 3×3×3 kernels, last stride [1, 2, 2], blocks per stage 1-3-4-6-6-6, 1 conv per decoder stage, instance norm, leaky ReLU | `plans.json` |
| normalisation | `CTNormalization`: clip to [−1000, 456], mean −260.73, SD 439.69 | `plans.json` `foreground_intensity_properties_per_channel` |
| image reader | `NibabelIOWithReorient` (RAS) | `plans.json`, `dataset.json` |
| labels | 28 region outputs; `pancreas` is the region [17, 18, 19, 20, 21, 28]; all other labels are single-label regions; `regions_class_order` = 1..28 | `dataset.json` |
| loss | `DC_and_BCE_loss` (sigmoid per region) with deep supervision, `batch_dice` true | `debug.json` `loss`; `plans.json` |
| optimiser | SGD, lr 0.01, momentum 0.99, Nesterov, weight decay 3e-5, poly schedule | `debug.json` `optimizer`, `lr_scheduler` |
| schedule | 1000 epochs × 250 iterations, 50 validation iterations | `debug.json` |
| oversampling | 0.33, non-probabilistic | `debug.json` |
| TTA axes | (0, 1) | `debug.json` `inference_allowed_mirroring_axes` |
| hardware / software | one A100-SXM-64GB, torch 2.11.0+cu126, `torch.compile` on, 16 augmentation workers | `debug.json`; training log line 6 |
| checkpoint | `checkpoint_final.pth` | fork `readme.md:51` |

What the two trainer modifications change:

- **PanCrop** [code]: only `get_dataloaders` is overridden, to use `nnUNetDataLoaderPanCrop` (`nnUNetTrainerPanCrop.py:33-101`).
  - The loader differs from the stock one in a single step. When a patch is forced to contain foreground, the candidate classes or regions are restricted to those that involve label ids **17, 18, 19, 20, 21, 28** (`data_loader_pancrop.py:25-43,84`).
  - With batch size 2 and 0.33 oversampling, one of the two patches per batch is centred on a random voxel of a pancreas-related region [inferred from `data_loader.py:160`].
  - If a case has none of these labels, the patch is cropped at random (`data_loader_pancrop.py:95-99,116-118`).
  - Optimiser, loss and augmentation are untouched.
- **onlyMirror01** [code]: mirror axes become (0, 1) instead of (0, 1, 2), for training augmentation and for test-time mirroring (`nnUNetTrainerNoMirroring.py:38-52`).
  - [inferred] Arrays are in (z, y, x) order after the nibabel reader's transpose (`nnunetv2/imageio/nibabel_reader_writer.py:78`), so the axis that is never mirrored is left-right. This is consistent with PanTS having left/right-specific labels.
  - TTA averages 4 mirror combinations instead of 8.

Compatibility and fidelity notes:

- [code] The PanCrop loader overrides `get_bbox(self, data_shape, force_fg, class_locations, ...)`. In nnUNet master 2.9.0 the signature is `get_bbox(self, identifier, data_shape, force_fg, ...)` (`nnunetv2/training/dataloading/data_loader.py:166`). The trainer is therefore not a drop-in for master; use the fork (2.8.1) for a faithful rerun.
- [code] `debug.json` records the loader as `nnunetv2.training.dataloading.data_loader_pancrop`, while the published trainer imports `nnunetv2.custom_code.data_loader_pancrop`. [inferred] The file was moved after training; the class body is what matters.
- [code] The fingerprint in `plans.json` shows an original median spacing of [1.25, 0.793, 0.793] mm and median shape [185, 360, 497]. The official model was therefore trained from native-spacing images that nnU-Net itself resampled to 1 mm (image order 3, label order 1).
- [inferred] If our copy of PanTS is already resampled to 1 mm, nnU-Net's resampling becomes a no-op. The interpolation of images and labels, and the foreground intensity statistics, can then differ slightly from the official run. For an exact rerun, start from the native-spacing release.
- [code] The fork does not ship the script that merges the per-structure PanTS masks into one label map (already noted in the earlier audit).
- [code] Reported numbers differ between the fork (`readme.md:67-73`: P-Sen 82.12, T-Sen 78.15, Spe 90.13, AUC 0.912, DSC 51.88) and the PanTS leaderboard (`PanTS/README.md:78`: 83.4, 76.2, 90.1, 0.902, 50.9). The reason is not documented.

### 1.5 Default variant for the benchmark

- **Recommended entry**: reproduce the official recipe of Section 1.4 (ResEnc M, 1 mm, PanCrop, onlyMirror01, fold `all`) with the 2.8.1 fork. It is the configuration behind the existing leaderboard row, and every deviation from stock nnU-Net is documented in code [inferred recommendation].
- **Optional control**: stock `nnUNetTrainer` + `nnUNetPlans` `3d_fullres` (the Nature Methods configuration), to show what PanCrop and the residual encoder contribute.
- The nnU-Net authors' own recommended default is ResEnc L (`documentation/resenc_presets.md:55`), which is not what the PanTS entry used.

### 1.6 Cost

| configuration | VRAM | time | source |
|---|---|---|---|
| nnU-Net (org.) | 7.70 GB | 9 h | [paper] 2404.09556 Table 1, 1000 epochs, one A100 40 GB |
| ResEnc M | 9.10 GB | 12 h | same |
| ResEnc L | 22.70 GB | 35 h | same |
| ResEnc XL | 36.60 GB | 66 h | same |
| official PanTS run (ResEnc M, 1 mm) | not logged | 92.6 s/epoch over 692 epochs, then 94.7 s/epoch over 350 epochs after a restart from the epoch-650 checkpoint; about 26 h net for 1000 epochs | [code] training logs, one A100-SXM-64GB, `torch.compile` on |

---

## 2. UNet++

The papers describe a Keras implementation. The repository's 3D PyTorch code is an nnU-Net v1.6.4 fork with different training settings, so paper and code disagree on almost every training hyper-parameter.

### 2.1 Hyper-parameter table

`P` = `UNetPlusPlus/pytorch/nnunet`. `TR` = `P/training/network_training/nnUNetPlusPlusTrainerV2.py`.

| item | Paper (1912.05074v2 TMI; 1807.10165v1 DLMIA) | Code | agreement |
|---|---|---|---|
| framework | Keras with TensorFlow backend (TMI Sec. III-B) | PyTorch, nnU-Net v1.6.4 fork (`pytorch/setup.py`) | **MISMATCH** |
| optimiser | Adam (TMI Sec. III-B; DLMIA Sec. 4) | SGD, Nesterov, `TR:167-168` | **MISMATCH** |
| initial LR | 3e-4 | 1e-2, `TR:49` | **MISMATCH** |
| LR schedule | none stated; early stopping on the validation set | poly, exponent 0.9, per epoch, `TR:387`; no early stopping | **MISMATCH** |
| momentum | not applicable | 0.99; lowered to 0.95 with re-initialisation if the validation Dice is still 0 at epoch 100, `TR:168,402` | code only |
| weight decay | not stated | 3e-5, `P/training/network_training/nnUNetTrainer.py:127` | code only |
| epochs | early stopping | 1000, `TR:48` | **MISMATCH** |
| iterations per epoch | not stated | 250 (50 validation), `P/training/network_training/network_trainer.py:98-99` | code only |
| batch / patch | 2D tasks 96×96 patches; 3D lung nodules 64×64×64 crops at 1 mm (TMI Sec. III-A) | from the nnU-Net v1 plans (`nnUNetPlansv2.1`), `P/paths.py:20` | **MISMATCH** (different tasks) |
| target spacing | 1-1-1 for the 3D lung task | median spacing, planner `ExperimentPlanner3D_v21`, `P/experiment_planning/experiment_planner_baseline_3DUNet_v21.py:51` | — |
| normalisation | not stated | nnU-Net v1 CT scheme (percentile clip, global z-score) | code only |
| loss | pixel-wise cross-entropy + soft Dice per output (TMI Sec. II-A1); binary cross-entropy + Dice (DLMIA Sec. 3.2) | `DC_and_CE_loss` (softmax), `P/training/network_training/nnUNetTrainer.py:108` | roughly ok |
| deep supervision | on X^{0,1}..X^{0,4}, equal weights (η_i ≡ 1), outputs averaged in ensemble mode (TMI Sec. II-A1, II-A2) | **loss on a single output only**: see Section 2.2 | **MISMATCH**, blocking |
| nested depth | 4 down-samplings, outputs X^{0,1}..X^{0,4} | exactly 5 poolings required (`conv_blocks_context[0..5]`), outputs X^{0,1}..X^{0,5}, `P/network_architecture/generic_UNetPlusPlus.py:397-426` | **MISMATCH** |
| channels | 32-64-128-256-512 (TMI Table II) | base 32 from the plans, doubled, capped at 320 (`experiment_planner_baseline_3DUNet_v21.py:36`; `generic_UNetPlusPlus.py:173`) | **MISMATCH** (cap) |
| normalisation layer / activation | not stated for 3D | instance norm, leaky ReLU 1e-2, `TR:143-152` | code only |
| parameter count | UNet++ 9.0 M (2D), VNet++ 26.2 M (3D) (TMI Table II) | not stated | — |
| augmentation | not described | nnU-Net v1 `get_moreDA_augmentation`: rotation ±30°, scale (0.7, 1.4), no elastic, noise p 0.1, blur p 0.2, brightness p 0.15, contrast p 0.15, low-res p 0.25, gamma p 0.3 (inverted 0.1), mirroring all axes; `TR:333-335,366-367`; `P/training/data_augmentation/default_data_augmentation.py:348-374` | code only |
| oversampling | not stated | 0.33, `P/training/network_training/nnUNetTrainer.py:129` | code only |
| mixed precision | not stated | on by default (`--fp32` disables), `P/run/run_training.py:61,90-91,134` | code only |
| gradient clipping | not stated | norm 12, `TR:247,257` | code only |
| inference | 2D: half-patch overlap with voting (TMI Sec. III-A) | sliding window step 0.5, Gaussian weighting, mirroring TTA on; `TR:183-203`; `P/inference/predict_simple.py:98,108` | — |

### 2.2 Blocking issue: the committed loss supervises one output head only

Static reading, **not executed**.

- [code] `P/training/loss_functions/deep_supervision.py:39-42`:
  ```python
  l = weights[0] * self.loss(x[-1], y[0])
  #for i in range(1, len(x)):
  #    if weights[i] != 0:
  #        l += weights[i] * self.loss(x[i], y[0])
  return l
  ```
  The loop over the other outputs is commented out, and the single remaining term uses `x[-1]`.
- [code] `TR:88` sets `self.ds_loss_weights = None`, so the wrapper uses weight 1.
- [code] In training mode the network returns `(X^{0,5}, X^{0,4}, X^{0,3}, X^{0,2}, X^{0,1})` (`generic_UNetPlusPlus.py:428-430`). `x[-1]` is therefore the head on **X^{0,1}**, the shallowest nested output.
- [code] In inference and validation `do_ds` is forced to `False` (`TR:190-191,207-208`) and the network returns `seg_outputs[-1]`, the head on **X^{0,5}** (`generic_UNetPlusPlus.py:432`).
- [inferred] As committed, the head and decoder nodes used at inference receive no gradient. X^{0,1} depends only on the first two encoder stages and one decoder block.
- [inferred] The README reports per-branch results ("UNet++ (1st branch)" to "(5th branch)", `pytorch/README.md:56-61`), so the committed file looks like the state left by a single-branch experiment.
- [code] Only one public commit touches these files, so no other official version exists to compare with.

Required before training:

1. Confirm with a one-iteration check: after one backward pass, list the parameters whose gradient is `None`.
2. Choose the loss:
   - (a) deep supervision on all nested outputs with equal weights, as in the TMI paper (Sec. II-A1);
   - (b) the final output only (`x[0]`), which corresponds to the README's "5th branch", the only variant with reported test results (`pytorch/README.md:60`).
3. Ask the UNet++ authors which setting produced the released Task003_Liver models. The README gives a download link for them (`pytorch/README.md:50`).

Whichever is chosen is a change to the released code and must be recorded as a deviation.

### 2.3 Documented commands

[code] The README documents installation and training only (`pytorch/README.md:41-44,63-70`):

```bash
git clone https://github.com/MrGiovanni/UNetPlusPlus.git
cd UNetPlusPlus/pytorch
pip install git+https://github.com/MIC-DKFZ/batchgenerators.git
pip install -e .
for FOLD in 0 1 2 3 4; do nnUNet_train 3d_fullres nnUNetPlusPlusTrainerV2 Task003_Liver $FOLD; done
```

[inferred] For a new dataset the remaining steps are the stock nnU-Net v1 ones, using the entry points registered in `pytorch/setup.py`:

```bash
export nnUNet_raw_data_base=... nnUNet_preprocessed=... RESULTS_FOLDER=...      # P/paths.py:28-30
nnUNet_plan_and_preprocess -t TASK_ID --verify_dataset_integrity               # defaults: ExperimentPlanner3D_v21 / ExperimentPlanner2D_v21
nnUNet_train 3d_fullres nnUNetPlusPlusTrainerV2 TASK_ID FOLD                   # plans default: nnUNetPlansv2.1
nnUNet_predict -i IN -o OUT -t TASK_ID -m 3d_fullres -tr nnUNetPlusPlusTrainerV2 -f FOLD
```

Identifiers verified:

- `nnUNetPlusPlusTrainerV2` (`TR:39`), which is also the fork's default trainer (`P/paths.py:22`);
- `ExperimentPlanner3D_v21` (`P/experiment_planning/nnUNet_plan_and_preprocess.py:35`);
- `nnUNetPlansv2.1` (`P/paths.py:20`).

Do not pass `-w`: it loads pre-trained Models Genesis encoder weights (`P/run/run_training.py:35,139`).

### 2.4 Default variant and risks

- The paper's main configuration is UNet++ with deep supervision on a U-Net backbone (2D) and VNet++ for 3D, trained with Adam 3e-4 and early stopping [paper]. No official 3D code reproduces those settings.
- **Recommended entry** [inferred]: `nnUNetPlusPlusTrainerV2`, `3d_fullres`, `nnUNetPlansv2.1`, i.e. the repository's hyper-parameters (SGD 0.01, poly, 1000 × 250), after Section 2.2 is resolved. Report explicitly that the optimiser and schedule follow the official PyTorch repository, not the paper.
- [inferred] The planner sizes patch and batch with the VRAM model of the plain `Generic_UNet` (`experiment_planner_baseline_3DUNet_v21.py:120-124`). UNet++ keeps additional full-resolution decoder nodes, so actual VRAM will be higher than planned. Not measured.
- [inferred] The network hard-codes five pooling stages. A plan with a different number of poolings fails in `forward`.
- [code] Requirements stated by the repository: Linux, Python 3.7+, PyTorch 1.6+ (`pytorch/README.md:33`). No cost figures are given in the papers for 3D, other than three Titan X (Pascal) 12 GB GPUs for the Keras experiments (TMI Sec. III-B).

---

## 3. MedNeXt

Paper and code agree well; the open points are the choice of variant and a few values the paper does not state.

### 3.1 Hyper-parameter table

`M` = `MedNeXt/nnunet_mednext`. `MT` = `M/training/network_training/MedNeXt/nnUNetTrainerV2_MedNeXt.py`. `V2` = `M/training/network_training/nnUNetTrainerV2.py`.

| item | Paper (2303.09975v5) | Code | agreement |
|---|---|---|---|
| framework | "uses the nnUNet as a backbone" (Sec. 3.1) | nnU-Net v1 fork, entry points `mednextv1_*` (`MedNeXt/setup.py:30-48`) | ok |
| optimiser | AdamW (Sec. 3.1) | `torch.optim.AdamW(..., eps=1e-4)`, default betas, `MT:36-40` | ok; eps is code only |
| initial LR | 0.001 for all MedNeXt models, "except kernel:5 in KiTS19, which uses 0.0001 for stability" | 1e-3 (`MT:26`); separate classes `*_kernel5_lr_1e_4`, `*_lr_25e_5`, `*_lr_5e_4` (`MT:144-278`) | ok |
| LR schedule | not stated; "training schedule ... remain unchanged" from nnU-Net | poly, exponent 0.9 (`lr_scheduler = None`, `MT:41`; `V2:405`) | ok [inferred] |
| weight decay | not stated | 3e-5, passed to AdamW (`M/training/network_training/nnUNetTrainer.py:128`; `MT:38`) | code only |
| epochs / iterations | 1000 epochs, 250 batches per epoch | 1000 (`V2:48`), 250 (`M/training/network_training/network_trainer.py:98`) | ok |
| batch size | 2 (3D) | taken from the plans; not forced by planner or trainer | ok [inferred] |
| patch size | 128×128×128 | forced by the planner, `M/experiment_planning/alternative_experiment_planning/target_spacing/experiment_planner_v21_isotropic1mm.py:64` | ok |
| target spacing | 1.0 mm isotropic | [1, 1, 1], same file `:46-48` | ok |
| normalisation | not stated | nnU-Net v1 CT scheme (percentile clip, global z-score) | code only |
| loss | not stated beyond nnU-Net default | `DC_and_CE_loss`, `M/training/network_training/nnUNetTrainer.py:109` | ok [inferred] |
| deep supervision | "at each decoder layer, with lower loss weights at lower resolutions" (Fig. 1) | `deep_supervision=True` in every trainer; 5 outputs (`MT:31-32`); weights 1/2^i with the lowest masked, `V2:87-89` | ok |
| residual blocks | residual MedNeXt blocks and residual up/down blocks (Sec. 2.1, 2.2) | `do_res=True`, `do_res_up_down=True` | ok |
| normalisation layer / activation | GroupNorm, GELU (Sec. 2.1) | `norm_type='group'` default (`MedNeXt/README.md:86`) | ok |
| augmentation | unchanged from nnU-Net | inherited `nnUNetTrainerV2` pipeline: rotation ±30°, scale (0.7, 1.4), no elastic, `V2:353,384-385` | ok |
| oversampling | not stated | 0.33, `M/training/network_training/nnUNetTrainer.py:130` | code only |
| mixed precision | PyTorch AMP (Sec. 3.1) | on by default (`--fp32` disables), `M/run/run_training.py:63,113-114` | ok |
| gradient checkpointing | used to limit memory (Sec. 3.1) | `checkpoint_style='outside_block'` for M and L only (`MT:95,117,211,253`) | ok |
| gradient clipping | not stated | norm 12, `V2:254,264` | code only |
| inference | 50% patch overlap | step 0.5, mirroring TTA on by default, `M/inference/predict_simple.py:98,108` | ok |
| evaluation | 5-fold CV; test-set entries are 5-fold ensembles of MedNeXt-L k5, no post-processing (Sec. 3.1) | folds 0-4 or `all` | ok |

Model variants ([paper] Table 1 and Appendix Table 3; [code] `MT:44-257`, `MedNeXt/README.md:97-106`). All use 32 base channels.

| variant | blocks per level B | expansion ratio R | parameters k3 / k5 | GFLOPs k3 / k5 (128³) | seconds per epoch k3 / k5 |
|---|---|---|---|---|---|
| S | all 2 | all 2 | 5.6 M / 5.9 M | 130 / 169 | 117 / 364 |
| B | all 2 | 2-3-4-4-4-4-4-3-2 | 10.5 M / 11.0 M | 170 / 208 | 120 / 381 |
| M | 3-4-4-4-4-4-4-4-3 | as B | 17.6 M / 18.3 M | 248 / 308 | 213 / 668 |
| L | 3-4-8-8-8-8-8-4-3 | 3-4-8-8-8-8-8-4-3 | 61.8 M / 63.0 M | 500 / 564 | 267 / 735 |

Paper and code agree on B and R for all four sizes. The GPU used for the seconds-per-epoch column is not named in the paper.

### 3.2 Documented commands

[code] `MedNeXt/README.md:49-53,186,200,208,219,225`:

```bash
git clone https://github.com/MIC-DKFZ/MedNeXt.git mednext && cd mednext && pip install -e .

mednextv1_plan_and_preprocess -t YOUR_TASK \
    -pl3d ExperimentPlanner3D_v21_customTargetSpacing_1x1x1 \
    -pl2d ExperimentPlanner2D_v21_customTargetSpacing_1x1x1          # or -pl2d None

mednextv1_train 3d_fullres nnUNetTrainerV2_MedNeXt_L_kernel3 TASK FOLD -p nnUNetPlansv2.1_trgSp_1x1x1

# kernel 5 with UpKern, initialised from the kernel-3 model of the same task and fold
mednextv1_train 3d_fullres nnUNetTrainerV2_MedNeXt_L_kernel5 TASK FOLD -p nnUNetPlansv2.1_trgSp_1x1x1 \
    -pretrained_weights .../nnUNetTrainerV2_MedNeXt_L_kernel3__nnUNetPlansv2.1_trgSp_1x1x1/fold_FOLD/model_final_checkpoint.model \
    -resample_weights
```

[inferred] The README does not document prediction. From the entry point and its arguments (`MedNeXt/setup.py:35`; `M/inference/predict_simple.py`):

```bash
mednextv1_predict -i IN -o OUT -t TASK -m 3d_fullres -tr nnUNetTrainerV2_MedNeXt_L_kernel3 -p nnUNetPlansv2.1_trgSp_1x1x1 -f FOLD
```

Identifiers verified:

- planner classes `ExperimentPlanner3D_v21_customTargetSpacing_1x1x1` and `ExperimentPlanner2D_v21_customTargetSpacing_1x1x1` (`experiment_planner_v21_isotropic1mm.py:36,68`);
- plans file `nnUNetPlansv2.1_trgSp_1x1x1_plans_3D.pkl` and data identifier `nnUNetData_plans_v2.1_trgSp_1x1x1` (same file `:42-44`);
- trainer classes `nnUNetTrainerV2_MedNeXt_{S,B,M,L}_kernel{3,5}` (`MT:44,63,82,102,125,158,198,239`);
- flags `-pretrained_weights` and `-resample_weights` (`M/run/run_training.py:91,95,177-183`).

The task must be in nnU-Net v1 format (`MedNeXt/README.md:190-191`).

### 3.3 Default variant

- [paper] Cross-validation results are reported for all eight variants (Table 2). The ablations use MedNeXt-B (Table 1). The test-set and leaderboard results use a 5-fold ensemble of **MedNeXt-L, kernel 5×5×5, UpKern** (Sec. 3.1, Fig. 1c, Table 4).
- [paper] Kernel-5 models trained from scratch "fail to perform"; UpKern from a trained kernel-3 model is the intended route (Sec. 4.1).
- [paper] The independent nnU-Net Revisited benchmark tests "size L with kernel sizes k3 and upkernel k5" (2404.09556 Sec. 3.1).
- **Recommended entry** [inferred]: `nnUNetTrainerV2_MedNeXt_L_kernel3`, lr 1e-3, 1 mm, 128³, batch 2, 1000 epochs. It is a paper configuration, it needs one training stage, and it is the prerequisite of the headline model.
- **Paper-headline upgrade**, if the budget allows: `nnUNetTrainerV2_MedNeXt_L_kernel5` initialised with UpKern from the entry above. Use lr 1e-3 first; the paper lowered it to 1e-4 only where kernel 5 was unstable.

### 3.4 Cost

| configuration | VRAM | time | source |
|---|---|---|---|
| MedNeXt L k3 | 17.30 GB | 68 h | [paper] 2404.09556 Table 1, 1000 epochs, one A100 40 GB |
| MedNeXt L k5 | 18.00 GB | 233 h, on top of the k3 run | same |
| L k3 / L k5 | not stated | 267 s and 735 s per epoch, i.e. about 74 h and 204 h per 1000 epochs [inferred arithmetic] | [paper] 2303.09975 Table 3 |
| S k3 / B k3 / M k3 | not stated | 117 / 120 / 213 s per epoch, i.e. about 33 / 33 / 59 h | same |

---

## 4. UniSeg

UniSeg is a multi-task model. The paper's main configuration is one network trained jointly on 11 datasets; a new dataset is handled by fine-tuning those weights.

### 4.1 Hyper-parameter table

`U` = `UniSeg/Upstream/nnunet`. `D` = `UniSeg/Downstream/nnunet`. `UT` = `U/training/network_training/UniSeg_Trainer.py`. `DT` = `D/training/network_training/UniSeg_Trainer_DS.py`.

| item | Paper (2304.03493v1) | Code, upstream pre-training | Code, downstream fine-tuning | agreement |
|---|---|---|---|---|
| framework | nnUNet framework (Sec. 3.2) | nnU-Net v1 tree copied over a `pip install nnunet` (`UniSeg/README.md:39,56`) | same, separate tree (`UniSeg/README.md:83`) | ok |
| optimiser | SGD | SGD, Nesterov, momentum 0.99, `U/training/network_training/nnUNetTrainerV2.py:172-173` | inherited | ok |
| initial LR | 0.01 (both stages) | 1e-2, `U/.../nnUNetTrainerV2.py:49` | 1e-2, `DT:49` | ok |
| LR schedule | not stated | poly 0.9, `U/.../nnUNetTrainerV2.py:413` | inherited | code only |
| weight decay | not stated | 3e-5, `U/training/network_training/nnUNetTrainer.py:128` | same | code only |
| epochs × iterations | pre-training 1000 epochs, 550,000 iterations; fine-tuning 25,000 iterations | 1000 × (50 × 11 tasks) = 550,000, `UT:34,39-40` | 100 × 250 = 25,000, `DT:48,54` | ok |
| batch size | 2 | 2, hard-coded in the plan, `U/experiment_planning/UniSeg_Planner3D.py:145` | from the stock plan | ok |
| patch size | pre-training 64×192×192; fine-tuning 48×192×192 | [64, 192, 192] hard-coded, `UniSeg_Planner3D.py:147` | not forced; whatever the stock v2.1 planner produces | ok [inferred: 48×192×192 is the plan for BTCV] |
| target spacing | **not stated** | [3, 1.5, 1.5] mm for the CT tasks (`MOTSPlanner3D`, `UniSeg_Planner3D.py:14-16`); VerSe uses [4, 2, 2] (`:164-166`) | stock v2.1 planner (median spacing) | paper silent |
| CT normalisation | **not stated** | fixed window: clip to [−325, 325], scale to [0, 1], `U/preprocessing/DoDNetPreprocessor.py:66-69` | stock v1 scheme (percentile clip, global z-score) | paper silent; upstream and downstream differ in code |
| loss | Dice + cross-entropy with deep supervision (Sec. 2.2, 2.5) | `DC_and_CE_loss`; deep-supervision weights 1/2^i with the lowest masked, `UT:114-122`; outputs cut to the task's class count, `UT:202` | `DC_and_CE_loss` | ok |
| architecture | nnU-Net encoder-decoder, six encoder stages, instance norm, leaky ReLU; three input stems for 1, 2 or 4 channels (Sec. 2.2) | `UniSeg_model`, pooling [[1,2,2],[2,2,2]×4], conv kernels [[1,3,3],[3,3,3]×5] (`UniSeg_Planner3D.py:152-153`); learnable prompt sized `patch/16 × patch/32 × patch/32`, `U/network_architecture/Prompt_generic_UNet.py:228` | `UniSeg_Backbone`, base 32 features, the same pooling and kernels hard-coded, `DT:84-88` | ok |
| augmentation | not stated | nnU-Net v1 `moreDA` variant (`get_moreDA_augmentation_uniseg`, `UT:138`); rotation ±30°, scale (0.7, 1.4), no elastic | nnU-Net v1 `moreDA` | code only |
| oversampling | not stated | 0.33 | 0.33 | code only |
| mixed precision | not stated | required: the fp32 branch of `run_iteration` is `pass`, `UT:197-214` | on by default | code only |
| inference | sliding window with the training patch size (Sec. 3.2) | step 0.5, TTA on by default; extra required arguments `-task_id -exp_name -num_image -modality -spacing`, `U/inference/predict_simple.py:99,109,126-132` | stock v1 | ok |
| parameter count | not stated | not stated | not stated | — |
| single-task baselines | 50,000 iterations, patch 64×192×192 (Sec. 3.3) | `UniSeg_Trainer` with one task gives 50 × 1000 = 50,000 [inferred from `UT:40`] | — | ok |

### 4.2 Documented commands

[code] Upstream pre-training (`UniSeg/README.md:39-70`; `UniSeg/Upstream/run_ssl.sh:9`):

```bash
pip install nnunet
# copy Upstream/nnunet over the installed nnunet package
nnUNet_plan_and_preprocess -t 91 --verify_dataset_integrity --planner3d MOTSPlanner3D
# ... the same for tasks 37 (VerSe20Planner3D), 20 (ProstatePlanner3D), 21 (BraTS21Planner3D), 11 (AutoPETPlanner3D)
python merge_each_sub_dataet.py
CUDA_VISIBLE_DEVICES=0 nnUNet_n_proc_DA=32 nnUNet_train 3d_fullres UniSeg_Trainer 97 0 -exp_name UniSeg_Trainer
```

[code] Downstream fine-tuning on a new dataset (`UniSeg/README.md:77-90`):

```bash
# copy Downstream/nnunet over the installed nnunet package
# set the pre-trained model path in UniSeg_Trainer_DS.py line 97
nnUNet_plan_and_preprocess -t 60 --verify_dataset_integrity
CUDA_VISIBLE_DEVICES=0 nnUNet_n_proc_DA=32 nnUNet_train 3d_fullres UniSeg_Trainer_DS 60 0
```

[code] Prediction with the upstream model (`UniSeg/README.md:97`):

```bash
nnUNet_predict -i IN -o OUT -t 97 -m 3d_fullres -tr UniSeg_Trainer -f 0 -task_id 7 -exp_name UniSeg_Trainer -num_image 1 -modality CT -spacing 3.0,1.5,1.5
```

Identifiers verified:

- trainers `UniSeg_Trainer` (`UT:29`) and `UniSeg_Trainer_DS` (`DT:39`);
- planner `MOTSPlanner3D` (`UniSeg_Planner3D.py:6`);
- plans identifier `DoDNetPlans` (`U/paths.py`, `default_plans_identifier`);
- preprocessor `DoDNetPreprocessor`.

Things that must be edited for a new dataset [code]:

- the hard-coded pre-trained weight path (`DT:97`);
- for the upstream route, the task dictionaries `self.task`, `self.task_class` and `self.total_task_num` (`UT:35-39`; `UniSeg/README.md:10`). The task is recognised from the first four characters of each case name (`UT:179`).

### 4.3 Default variant: a decision for the PI

| option | what it is | faithful to | cost and caveats |
|---|---|---|---|
| A. Fine-tune the released 11-task weights | `UniSeg_Trainer_DS`, lr 0.01, 25,000 iterations, stock plan | the paper's protocol for new datasets (Sec. 2.5, 3.2) and the README's downstream section | uses external pre-training data, including MSD Pancreas (task 3, "pancreas and pancreas tumor", `UniSeg/README.md:105`), LiTS, KiTS and other MSD sets |
| B. Train from scratch on PanTS as a single task | `UniSeg_Trainer` with one task, 50,000 iterations at [3, 1.5, 1.5] mm with the [−325, 325] window | the paper's single-task baseline setting (Sec. 3.3) | with one task the prompt carries no information; it is not the method the paper proposes |
| C. Add PanTS as a 12th task and co-train | upstream trainer with an extended task list | the paper's main contribution | needs all 11 upstream datasets; 600,000 iterations at 50 per task and epoch [inferred] |

- [inferred] Option A is the reading most faithful to the paper and repository. It is not comparable to from-scratch baselines.
- [inferred] Option A carries a leakage risk if any PanTS test scan comes from the public datasets used for pre-training. Whether PanTS contains such scans was not checked.
- Suggested default: A as the benchmark entry, labelled "pre-trained on 11 external datasets", with B as a from-scratch control.

Further caveats for option A:

- [code] `UniSeg_Trainer_DS` hard-codes anisotropic first pooling [1, 2, 2] regardless of the plan (`DT:85-86`). [inferred] On 1 mm isotropic PanTS the stock planner will propose an isotropic topology, which the trainer ignores. The patch must be divisible by 16, 32, 32.
- [code] Downstream preprocessing uses z-score CT normalisation, while the pre-trained weights saw inputs scaled to [0, 1]. This mismatch is in the official code, so keeping it is the faithful choice.
- [code] Stated environment: CUDA 11.5, Python 3.8, PyTorch 1.11.0 (`UniSeg/README.md:16-19`).
- The Google Drive links to the weights were not tested.

### 4.4 Cost

- [code] Upstream training: about 10 GB of GPU memory and about 210 s per epoch of 550 iterations (`UniSeg/README.md:70`); about 58 h for 1000 epochs [inferred arithmetic].
- [paper] "requiring only one GPU of 11GB memory" (Sec. 3.3).
- [inferred] Fine-tuning for 25,000 iterations is about 2.7 h at the upstream per-iteration rate; the real figure depends on the planned patch size.

---

## 5. LHU-Net

### 5.1 Hyper-parameter table (Synapse configuration)

`L` = `LHUNet/src`. `LT` = `L/nnUNetTrainer.py` (LHU-Net's modified copy of the nnU-Net trainer). `ST` = `L/lhunetSynapseTrainer.py`.

| item | Paper (2404.05102v3) | Code | agreement |
|---|---|---|---|
| framework | PyTorch 2.1.0, "integrated into the nnUNet framework" (Sec. 3.1) | nnU-Net v2 with overwritten files; PyTorch 2.5.0 (`LHUNet/env_creation.sh:11`) | **MISMATCH** (PyTorch version) |
| optimiser | SGD, Nesterov momentum 0.99 | `LT:568-569` | ok |
| initial LR | 0.01 for isometric patches, 0.003 otherwise; Synapse 0.003 (Sec. 3.1, Table 1) | 0.003, `ST:22` (trainer default 1e-2, `LT:157`) | ok |
| LR schedule | polynomial decay, power 0.9 | `PolyLRScheduler`, `LT:570` | ok |
| weight decay | 3e-5 | `LT:158` | ok |
| epochs × iterations | 1000 × 250 = 250,000 | `LT:161,163` | ok |
| batch size | 2 for all datasets | forced to 2, `ST:25-26` | ok |
| patch size | Synapse 128×128×64 (Table 1, x-y-z order) | [64, 128, 128] forced over the plans (z-y-x), `ST:24`; `spatial_shapes=[64,128,128]`, `ST:40` | ok |
| downsampling | Synapse "[2, 2, 1], 2, 2, 2, 2" (Table 1) | `cnn_strides=[[1,2,2], 2]`, `hyb_strides=[2,2,2]`, `ST:47,53` | ok |
| target spacing / normalisation | not stated beyond the framework; Left Atrial uses z-score | whatever the nnU-Net plans say | [inferred] the stock `nnUNetPlans` were used: the predictor recognises the Synapse plan by its stock patch size [96, 160, 160] (`L/predict_from_raw_data.py:126`) |
| loss | Dice + cross-entropy, "weighted 1:1" (Sec. 3.1) | cross-entropy **0.35** / Dice **0.65** when `dataset_name_or_id == "700"` (Synapse); 1:1 otherwise, `LT:453-460` | **MISMATCH** for Synapse |
| deep supervision | not mentioned | off: `enable_deep_supervision = False`, `ST:21`; `set_deep_supervision_enabled` is a no-op, `ST:97-102` | code only |
| mixed precision | not mentioned | training: **off** unless `--amp` (`L/run_training.py:254-263`; `LT:176-181,1048`); prediction CLI: `--amp` has `default=True`, so always on (`L/predict_from_raw_data.py:843-845`) | code only |
| augmentation | "followed" nnFormer, UNETR++ and nnU-Net | unmodified nnU-Net v2.6.2 pipeline | ok [inferred] |
| oversampling | not stated | 0.33, `LT:159` | code only |
| gradient clipping | not stated | norm 12, `LT:1056,1061` | code only |
| checkpoint interval | not stated | `save_every = 20` (nnU-Net default is 50), `LT:206` | code only |
| inference | "0.5 patch overlaps" | `tile_step_size=0.5`, Gaussian weighting, mirroring on, `LT:1286` | ok |
| model selection | not stated | the inference script validates with `--val --val_best`, i.e. the best-EMA checkpoint, `LHUNet/scripts/inference.sh:32` | code only; see Section 5.4 |
| split | Synapse 18 training / 12 testing | `splits_final.json` shipped with the preprocessed data (`LHUNet/README.md:83`) | ok |
| model | spatial attention in early hybrid layers, channel attention in deep ones; LKA with deformable convolution (Sec. 2) | CNN features [12, 16], hybrid features [32, 64, 128], heads [8, 8, 16], `hyb_att_cnn_blocks="ddd"`, `hyb_att_vit_blocks="ssc"`, `ST:45-58,89-90` | ok |
| parameters / FLOPs | Synapse 10.47 M, 37.49 G (Table 1) | computed and logged at start-up with `fvcore`, `LT:241-264` | — |
| hardware | two NVIDIA A100 80 GB (Sec. 3.1) | "single GPU (A100-80G)"; 8 GB or more recommended (`LHUNet/README.md:111-112`) | **MISMATCH** (minor) |
| `torch.compile` | not stated | must be disabled: `nnUNet_compile=False`, `LHUNet/scripts/train.sh:9` | code only |

### 5.2 Documented commands

[code] `LHUNet/README.md:116-130`, `LHUNet/scripts/train.sh`, `LHUNet/scripts/inference.sh`:

```bash
./env_creation.sh

export nnUNet_raw=... nnUNet_preprocessed=... nnUNet_results=... nnUNet_compile=False
nnUNetv2_train 700 3d_fullres 0 -tr lhunetSynapseTrainer          # add --amp for mixed precision

nnUNetv2_train 709 3d_fullres 0 -tr lhunetLungTrainer --val --val_best
nnUNetv2_find_best_configuration 709 -c 3d_fullres -f 0 --disable_ensembling -tr lhunetLungTrainer
```

- [code] The repository documents neither plan/preprocess nor `nnUNetv2_predict`; it distributes preprocessed datasets instead (`LHUNet/README.md:73-80`).
- [inferred] For a new dataset the stock `nnUNetv2_plan_and_preprocess -d ID --verify_dataset_integrity` is the matching step (see the spacing row of Section 5.1).
- Trainer classes verified: `lhunetSynapseTrainer`, `lhunetBratsTrainer`, `lhunetLATrainer`, `lhunetLungTrainer` (one file each in `LHUNet/src`).

### 5.3 (d) Configuration used in the paper for Synapse (abdominal CT)

[paper] Table 1 and Sec. 3.1:

- patch 128×128×64, batch 2, base LR 0.003;
- 1000 epochs × 250 iterations;
- SGD with Nesterov momentum 0.99, weight decay 3e-5, poly 0.9;
- Dice + cross-entropy "weighted 1:1";
- 0.5 overlap at inference;
- 18 training and 12 test scans, 8 organs;
- 10.47 M parameters, 37.49 G FLOPs;
- no pre-training, no extra data, no ensembling (abstract).

[code] The released Synapse trainer matches, except for the loss weights (0.35 / 0.65), deep supervision off and mixed precision off by default.

The per-dataset trainers are:

| trainer | patch (z, y, x) | LR | first strides | heads |
|---|---|---|---|---|
| `lhunetSynapseTrainer` | [64, 128, 128] | 0.003 | [[1,2,2], 2] | [8, 8, 16] |
| `lhunetLungTrainer` | [32, 192, 192] | 0.003 | [[1,2,2], [1,2,2]] | [4, 4, 8] |
| `lhunetBratsTrainer` | [128, 128, 128] | 0.01 | [2, 2] | [4, 4, 8] |
| `lhunetLATrainer` | [96, 96, 96] | 0.01 | [2, 2] | [4, 4, 8] |

### 5.4 (c) What a new abdominal CT dataset needs

[code] There is no generic trainer. `lhunetSynapseTrainer` is the closest template (abdominal CT, multi-organ). A new subclass has to be written, for example `lhunetPanTSTrainer`, copied from it. Three places are dataset-specific:

1. **Trainer** (`ST:21-26,40`): patch size, batch size, LR, deep-supervision flag and `spatial_shapes` are hard-coded. The transformer blocks are sized from `spatial_shapes` (`L/lhunet/models/lhunet.py:154-180`), so the patch cannot change without changing `spatial_shapes` consistently.
2. **Loss weights** (`LT:453-456`): the 0.35 / 0.65 weighting applies only when the dataset id string is exactly `"700"`. Any other id gets 1:1, which is what the paper states. This branch is only reached for non-region datasets; with nnU-Net regions the loss is `DC_and_BCE_loss`.
3. **Predictor** (`L/predict_from_raw_data.py:115-128`): at inference the patch size is replaced only when the plans' patch size equals one of four hard-coded values ([96,128,192], [80,192,160], [128,128,128], [96,160,160]).
   - [inferred] For a new dataset no branch matches. `nnUNetv2_predict` then tiles with the plans' patch size, while the network is built for [64, 128, 128].
   - Either set `patch_size` to [64, 128, 128] in the plans file used for LHU-Net, or add a branch.
   - The trainer's own `--val` path is not affected, because the trainer has already overwritten the patch size in memory.

Other points:

- [code] `hyb_att_cnn_blocks="ddd"` uses the deformable-convolution extension (`L/lhunet/modules/deform_conv.py:16` imports `D3D`), so the CUDA build of Section 5.6 is mandatory.
- [inferred] On Synapse, fold 0's validation cases are the 12 test scans, so `--val_best` selects the checkpoint on the test split. For PanTS, select on a held-out part of the training set or use the final checkpoint, and state which.
- [code] `LHUNet/AbdomenAtlas1.0` contains a separate MONAI pipeline (1.5 mm, 96³, lr 0.01, 1000 epochs, `AbdomenAtlas1.0/train/train.sh`). Its README calls it a "weaker variant" that is "implemented with MONAI, not nnUNetv2". It is not the paper's configuration.

**Recommended entry** [inferred]: a copy of `lhunetSynapseTrainer` (patch [64, 128, 128], batch 2, lr 0.003, 1000 × 250, deep supervision off, mixed precision off as in `train.sh`), loss 1:1 as stated in the paper and as the code does for any id other than 700, on nnU-Net v2.6.2.

### 5.5 (a) Which nnU-Net version the overwritten files are based on

[code] `LHUNet/src/move_files.py` copies into the nnU-Net checkout:

- every `src/*Trainer.py` to `nnunetv2/training/nnUNetTrainer/` (`:13-15`). The glob also matches `src/nnUNetTrainer.py`, which **overwrites the core trainer**;
- `src/lhunet/` to `nnunetv2/model_sharing/lhunet` (`:18-23`);
- `src/run_training.py` over `nnunetv2/run/run_training.py` (`:27-28`);
- `src/predict_from_raw_data.py` over `nnunetv2/inference/predict_from_raw_data.py` (`:30-31`).

Method: full clone of MIC-DKFZ/nnUNet; for every tag from v2.4 to v2.8.1 and for `origin/master`, the upstream blob of each of the three overwritten files was compared with LHU-Net's copy. Line endings and trailing whitespace were normalised; the diff is a unified diff with zero context; the figure is added + removed lines. The same was then done for all 628 commits reachable from `origin/master` since shortly before v2.4.

| tag | commit | date | `nnUNetTrainer.py` | `run_training.py` | `predict_from_raw_data.py` | total |
|---|---|---|---|---|---|---|
| v2.4 | `821ded98` | 2024-04-18 | 600 | 49 | 328 | 977 |
| v2.4.1 | `99453338` | 2024-04-18 | 596 | 49 | 328 | 973 |
| v2.4.2 | `65bad9df` | 2024-04-25 | 596 | 49 | 328 | 973 |
| v2.5.1 | `834b80ff` | 2024-07-29 | 231 | 44 | 408 | 683 |
| v2.5.2 | `9e1daf7a` | 2025-02-04 | 231 | 44 | 268 | 543 |
| v2.6.0 | `f8f5b494` | 2025-02-25 | 82 | 30 | 132 | 244 |
| **v2.6.2** | **`74ceb680`** | **2025-06-02** | **82** | **29** | **77** | **188** |
| v2.6.3 | `737d6f0d` | 2026-01-27 | 82 | 31 | 77 | 190 |
| v2.6.4 | `273d6147` | 2026-02-04 | 92 | 31 | 77 | 200 |
| v2.7.0 | `566198c4` | 2026-04-09 | 216 | 33 | 120 | 369 |
| v2.8.0 | `c65537be` | 2026-06-05 | 229 | 56 | 193 | 478 |
| v2.8.1 | `468cf803` | 2026-07-01 | 229 | 56 | 195 | 480 |
| master (2.9.0) | `3a1662f8` | 2026-12-07 | 993 | 368 | 288 | 1649 |

Result:

- **v2.6.2** (`74ceb6803d10dcee29b2cc481678d3a3d069f281`) is the closest tag, with 188 changed lines in total.
- No commit is closer. The minimum over all 628 commits is also 188, reached by v2.6.2 and by the commits that follow it without touching the three files.
- v2.6.2 was the newest tag when the LHU-Net rewrite was published (2025-07-29, `LHUNet/README.md:40`); v2.6.3 is dated 2026-01-27.
- The 188 residual lines are all deliberate LHU-Net edits, marked with author comments in the files:
  - the `--amp` flag and passing the CLI arguments into the trainer;
  - parameter and FLOP counting with `fvcore`;
  - `save_every = 20`;
  - the Synapse loss weights;
  - the predictor patch-size hack and its `amp` argument;
  - an extended citation banner.
- No residual hunk looks like upstream drift.

[inferred] Installing with `env_creation.sh` today puts these v2.6.2-era files into nnU-Net 2.9.0, 1649 changed lines away. Master has since changed the data-loader interface, the checkpoint format and the logger, so a mixed installation is unlikely to run.

[inferred] Fix: check out `v2.6.2` in the cloned nnU-Net before `pip install -e .`. At v2.6.2, `pyproject.toml` requires:

- Python ≥ 3.10;
- `torch>=2.1.2`;
- `acvl-utils>=0.2.3,<0.3`;
- `dynamic-network-architectures>=0.4.1,<0.5`;
- `batchgenerators>=0.25.1`;
- `batchgeneratorsv2>=0.3.0`;
- `blosc2>=3.0.0b1`.

These lower bounds will resolve to today's newest releases, so record the resolved versions (`pip freeze`) for reproducibility.

### 5.6 (b) `env_creation.sh`, step by step

[code] `LHUNet/env_creation.sh`:

| line | step | pinned? |
|---|---|---|
| 4 | `set -e` | — |
| 7-8 | `conda create -n lhunet python==3.12`; `source activate lhunet` | Python 3.12 pinned |
| 11 | `conda install pytorch==2.5.0 torchvision==0.20.0 torchaudio==2.5.0 pytorch-cuda=12.4 -c pytorch -c nvidia` | all pinned |
| 12 | `conda install nvidia/label/cuda-12.4.1::cuda-toolkit` | pinned by label (12.4.1) |
| 13 | `conda install conda-forge::cudnn` | **unpinned** |
| 16 | `pip install monai==1.4 fvcore medpy` | monai pinned; **fvcore and medpy unpinned** |
| 19-21 | `git clone https://github.com/MIC-DKFZ/nnUNet.git`; `cd nnUNet`; `pip install -e .` | **nnU-Net unpinned (master HEAD)**; all of its dependencies resolve to current releases |
| 24-25 | `cd ../dcn`; `pip install .` | builds the `D3D` extension; no compiler or version pin |
| 28-31 | `cd ..`; `python src/move_files.py` | overwrites the three nnU-Net files (Section 5.5) |

Deformable-convolution extension (`LHUNet/dcn/setup.py`):

- [code] It builds a C++/CUDA extension named `D3D` from `dcn/src/*.cpp`, `dcn/src/cpu/*.cpp` and `dcn/src/cuda/*.cu`, with `nvcc` flags `-DCUDA_HAS_FP16=1` and three `__CUDA_NO_HALF*` defines (`:22-39`).
- [code] If `torch.cuda.is_available()` is false or `CUDA_HOME` is unset, it raises `NotImplementedError` (`:31,42`). There is no CPU-only build.
- [inferred] The build must therefore run on a GPU node with the CUDA toolkit and a C++ compiler visible, and must be repeated whenever the PyTorch or CUDA version changes.
- [code] The CUDA sources use `AT_ASSERTM` and `.type().is_cuda()` (`dcn/src/cuda/deform_conv_cuda.cu:41-44`).
- [inferred] These are legacy PyTorch C++ APIs. The combination PyTorch 2.5.0 + CUDA 12.4 is the one the authors pinned; compatibility with newer PyTorch was not tested here.

Other environment notes [code]:

- `move_files.py` resolves paths from the current working directory (`:7-9`), so it must be run from the repository root.
- The editable install (`pip install -e .`) is what makes the overwritten files take effect.
- Stated requirements: Ubuntu 22.04 or higher, CUDA 12.x, Conda (`LHUNet/README.md:107-109`).

### 5.7 Cost

- [code] GPU with 8 GB or more recommended; the authors used a single A100-80G (`LHUNet/README.md:111-112`).
- [paper] Trained on two A100 80 GB GPUs; 10.47 M parameters and 37.49 G FLOPs on Synapse; about 11 M parameters on average (abstract, Table 1). Training time is not stated.
- [inferred] Mixed precision is off by default, so memory use and speed will be worse than an AMP-based nnU-Net run with the same patch size.

---

## 6. Summary of paper-vs-code disagreements

| model | disagreement | which side the released code follows |
|---|---|---|
| nnU-Net | arXiv 1809.10486 describes Adam 3e-4, a plateau schedule, early stopping, elastic deformation and 30 base features | none of these; the code follows 1904.08128 (SGD 0.01, poly, 1000 × 250) |
| nnU-Net | 1904.08128 Appendix D augmentation magnitudes (noise p, blur sigma, brightness, contrast, gamma p) | the code uses milder values (Section 1.1) |
| nnU-Net | 11 GB GPU budget in the paper | 8 GB reference target in code |
| UNet++ | Keras, Adam 3e-4, early stopping, 4 nested levels, equal-weight deep supervision | nnU-Net v1 settings, 5 nested levels, **loss on one output only** (Section 2.2) |
| MedNeXt | weight decay, LR schedule and AdamW eps are not in the paper | 3e-5, poly 0.9, eps 1e-4 |
| MedNeXt | kernel-5 LR 1e-4 on KiTS19 only | default 1e-3; separate `_lr_1e_4` trainer classes exist |
| UniSeg | spacing and CT normalisation are not in the paper | [3, 1.5, 1.5] mm and a [−325, 325] window upstream; stock nnU-Net preprocessing downstream |
| LHU-Net | loss "weighted 1:1" | 0.35 / 0.65 for dataset id 700 (Synapse) only |
| LHU-Net | PyTorch 2.1.0, two A100 | PyTorch 2.5.0, single A100 |
| LHU-Net | deep supervision and mixed precision not mentioned | both off by default in training |

## 7. Recommended benchmark entries

| model | entry | identifiers | spacing / patch / batch | schedule |
|---|---|---|---|---|
| nnU-Net | official PanTS recipe, 2.8.1 fork | `nnUNetPlannerResEncMIso1x1x1`, `nnUNetResEncUNetMPlansIso1x1x1`, `nnUNetTrainer_onlyMirror01_PanCrop`, fold `all` | 1 mm / [112, 128, 160] / 2 | SGD 0.01, poly, 1000 × 250 |
| UNet++ | repository settings, after Section 2.2 is resolved | `ExperimentPlanner3D_v21`, `nnUNetPlansv2.1`, `nnUNetPlusPlusTrainerV2` | planner output | SGD 0.01, poly, 1000 × 250 |
| MedNeXt | L, kernel 3 (then L, kernel 5 with UpKern if affordable) | `ExperimentPlanner3D_v21_customTargetSpacing_1x1x1`, `nnUNetPlansv2.1_trgSp_1x1x1`, `nnUNetTrainerV2_MedNeXt_L_kernel3` | 1 mm / 128³ / 2 | AdamW 1e-3, poly, 1000 × 250 |
| UniSeg | PI decision; suggested: fine-tune the 11-task weights | stock v2.1 planner, `UniSeg_Trainer_DS` | planner output (first pooling fixed to [1, 2, 2]) | SGD 0.01, poly, 100 × 250 |
| LHU-Net | Synapse configuration on nnU-Net v2.6.2 | stock `nnUNetPlans` with `patch_size` set to [64, 128, 128], new `lhunetPanTSTrainer` copied from `lhunetSynapseTrainer` | plans spacing / [64, 128, 128] / 2 | SGD 0.003, poly, 1000 × 250, no deep supervision, no AMP |

All entries marked as recommendations are [inferred].

## 8. Limits of this audit

- Nothing was installed or executed. The UNet++ loss finding (Section 2.2), the LHU-Net inference patch-size issue (Section 5.4) and the statement that LHU-Net's files do not run on nnU-Net master (Section 5.5) are conclusions from reading code and need a smoke test.
- Papers were read from the arXiv HTML renderings. Numbers taken from tables were cross-checked against the surrounding text where possible; figures were not read.
- The MedNeXt seconds-per-epoch figures come from the paper without a named GPU. The hours derived from them are arithmetic, not measurements.
- Download links for pre-trained weights (UniSeg on Google Drive, UNet++ on SharePoint, LHU-Net on a university file server) were not tested.
- Whether PanTS contains scans from the public datasets used to pre-train UniSeg was not checked.
