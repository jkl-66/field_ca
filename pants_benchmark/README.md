# PanTS benchmark: training

One script per model. Run it on a Discovery login node, nothing has to be edited:

```bash
git pull
bash pants_benchmark/train/nnunet.sh        # nnU-Net
bash pants_benchmark/train/unetpp.sh        # UNet++
bash pants_benchmark/train/mednext.sh       # MedNeXt
bash pants_benchmark/train/lhunet.sh        # LHU-Net
bash pants_benchmark/train/uniseg.sh        # UniSeg
bash pants_benchmark/train/suprem.sh        # SuPreM
bash pants_benchmark/train/genesis.sh       # Models Genesis
bash pants_benchmark/train/universal.sh     # CLIP-Driven Universal Model
bash pants_benchmark/train/transunet3d.sh   # 3D TransUNet
```

Each script is the complete training of that model: it fetches the original code at a pinned commit, builds the model's
environment, downloads its pre-trained weights, and submits the data preparation, the preprocessing and the training. The
scripts are independent and can be started in any order or all at once (one after the other in the same shell). What is
shared, the data preparation, is done once by whichever script comes first; the others wait for it.

- **Paths**: one absolute path in [`config.sh`](config.sh), `PB_BASE=/groups/bodymaps/hjin37`; the others are relative to it.
- **Data**: `$PB_BASE/data/PanTSMini`, extracted or still as `.tar.gz`. It contains images only; the labels are downloaded from the
  PanTS authors' page when they are not there (15.6 GB). Training uses the official training cases 1 to 9000, testing 9001 to 9901. All paths are in
  [`config.sh`](config.sh).
- **Output**: `$PB_BASE/repro_fieldca/pants_benchmark` (directory convention of `docs/experiment_report/README.md`).
- **Slurm**: partition, GPU type, account, QOS and time limit are found automatically (`configs/site.yaml` is used when it
  exists). Nothing runs on the login node except downloads and installation (10 to 20 minutes for the first model).
- **Running a script again is safe.** Finished steps are skipped and training continues from its last checkpoint.
- **Jobs per model**: one preprocessing job, then one training job. A training job queues one successor when it starts. The successor
  continues the training only if the job reaches the cluster's time limit; it is cancelled when the training finishes or fails. So the
  queue shows at most two training jobs per model (`squeue` reason `Dependency` for the waiting one). To stop a training: `scancel -n pants_<model>_train`.
- If the cluster limits the number of submitted jobs, the script waits and prints a message; leave it running (`tmux`).

```bash
squeue -u $USER                                                              # jobs: pants_data, pants_<model>_pre, pants_<model>_train
tail -f /groups/bodymaps/hjin37/repro_fieldca/pants_benchmark/logs/pants_nnunet_train_*.out
```

If a job fails, send the last 40 lines of its log; after a fix, run the same script again.

## Models

Training always runs the **original repository's own command**. `third_party/` holds the repositories at a pinned commit; no file in them
is changed. `models/<model>/train.sh` contains the command, `models/<model>/preprocess.sh` the preprocessing. One GPU per model.

| Script | Original training command | Start | Optimiser | Length | Trained model (below the output folder) |
|---|---|---|---|---|---|
| `nnunet` | `nnUNetv2_train`, official PanTS trainer and plans | scratch | SGD 0.01 | 1000 x 250 | `nnunet/results/.../checkpoint_final.pth` |
| `unetpp` | `nnUNet_train`, `nnUNetPlusPlusTrainerV2` (one A800) | scratch | SGD 0.01 | 1000 x 250 | `3labels/unetpp/results/.../model_final_checkpoint.model` |
| `mednext` | `mednextv1_train`, MedNeXt-L kernel 3 | scratch | AdamW 1e-3 | 1000 x 250 | `3labels/mednext/results/.../model_final_checkpoint.model` |
| `lhunet` | `nnUNetv2_train`, `lhunetSynapseTrainer` | scratch | SGD 0.003 | 1000 x 250 | `3labels/lhunet/results/.../checkpoint_final.pth` |
| `uniseg` | `nnUNet_train`, `UniSeg_Trainer_DS` | released 11-task model | SGD 0.01 | 100 x 250 | `3labels/uniseg/results/.../model_final_checkpoint.model` |
| `suprem` | `pancreas_tumor_detection/train.py`, Swin UNETR | released SuPreM weights | AdamW 5e-4 | 200 epochs | `3labels/suprem/results/PanTS/checkpoint_epoch_200.pth` |
| `genesis` ([steps](models/genesis/README.md)) | the same `train.py`, U-Net | released Genesis weights | AdamW 1e-3 | 200 epochs | `3labels/genesis/results/PanTS/checkpoint_epoch_200.pth` |
| `universal` | `train.py`, Swin UNETR | self-supervised Swin UNETR | AdamW 1e-4 | 524,000 iterations | `3labels/universal/out/PanTS/epoch_62.pth` |
| `transunet3d` | 3D-TransUNet `train.py`, decoder-only | scratch | AdamW 3e-4 | 1000 x 250 | `3labels/transunet3d/results/.../model_final_checkpoint.model` |

MedFormer and R-Super already have official PanTS weights (Hugging Face `AbdomenAtlas/MedFormerPanTS`, `AbdomenAtlas/R-SuperPanTSMerlin`).

**Labels.** The benchmark numbers use the lesion only. All models are trained with background, pancreas (1) and pancreatic lesion (2).
Exception: `nnunet` is the official PanTS recipe and keeps its 28 classes (lesion = 28).

What differs from the original repositories:

1. **UNet++ loss.** Training uses the repository's trainer unchanged. Note: it applies the loss to the shallowest of its five outputs only,
   while prediction uses the deepest one, which then receives a gradient of exactly zero (checked). The added file
   `models/unetpp/nnUNetPlusPlusTrainerV2_DS.py` is the same trainer with the loss on all outputs, the deep supervision of the paper;
   set `TRAINER` in `models/unetpp/train.sh` to it to use it.
2. **Universal Model.** Pinned to commit `0e91a57`. The next code change (`937725b`) broke the Dice loss, so that `train.py` stops with an error.
3. **UniSeg.** The path of the pre-trained model is entered in the installed copy of the trainer, as its README asks.
4. **TransUNet** is the 3D version (arXiv 2310.07781) with the paper's setting for pancreatic tumours (decoder-only, AdamW 3e-4, batch 2).
   The PanTS table cites the 2D paper, so the row should be called "3D TransUNet". The repository has no config for pancreas;
   `models/transunet3d/decoder_only.yaml` is its tumour config with the changes listed in the file.
5. **Training length on one GPU.** `transunet3d`: 125 epochs on 8 GPUs became 1000 on one. `universal`: the same number of optimiser steps as
   the original. `suprem`: 200 epochs instead of 800, because one epoch of PanTS has 2.6 times as many cases.
6. **Models Genesis** has no PyTorch training code for segmentation, so it uses the training code the same group published with SuPreM.
7. The nnU-Net commands would finally predict all training cases. They are stopped when the final weights are written (`lib/until_final.sh`).

Time for the full training, estimated from the first epochs of runs on one A800 (with 28 labels): `uniseg` 9 h, `lhunet` 14 h, `nnunet` 42 h, `mednext` 68 h, `unetpp` 86 h,
`universal` 100 to 170 h. Not measured: `suprem` and `genesis` (about a week expected), `transunet3d`. GPU memory requested: 16 GB for `nnunet`
and `lhunet`, 40 GB for `suprem`, `genesis`, `universal` and `transunet3d`, 24 GB for the others.

## Preprocessing

1. `data/prepare.py` (once, shared): one clean copy of PanTSMini ([`docs/DATA.md`](docs/DATA.md)). Voxels and spacing are kept; all cases get the same
   orientation (the public files have five), and image and label the same header (they contradict each other in about 1 % of the cases). A
   sample is checked first; the log says `CHECK PASSED` or `CHECK FAILED`. `nifti/SUMMARY.json` lists converted and missing cases.
2. `models/<model>/preprocess.sh`: the three labels, then the model's own preprocessing. nnU-Net based models use nnU-Net's planning and
   preprocessing (`data/build_nnunet_raw.py`, `data/nnunet_v1_preprocess.py`); `suprem`, `genesis` and `universal` get 1.5 mm cases in
   exactly the folder layout their loaders read (`data/monai_cases.py`).

Disk space, roughly: prepared cases 0.35 TB (shared), the same again if the archives have to be unpacked; `nnunet`, `mednext`, `lhunet`, `unetpp`,
`uniseg`, `transunet3d` 0.4 to 0.6 TB each, more while preprocessing; `suprem` with `genesis`, and `universal`, 0.1 to 0.2 TB each.

## Evaluation

`eval/pants_eval.py` computes P-Sen, T-Sen, Spe, AUC and DSC from predicted label maps ([`docs/METRICS.md`](docs/METRICS.md)).
It reproduces the published numbers of the official nnU-Net model (82.1 / 77.5 / 90.0 / 0.911 / 51.1 against 82.1 / 78.2 /
90.1 / 0.912 / 51.9 on its model card).
Predictions of the three-label models have the lesion as label 2: `--pred_label 2`, with `--gt_label 28` for the label maps in `nifti/Te`.

## Folder

```
config.sh       the bodymaps paths              data/          PanTSMini -> clean copy, dataset folders of the models
train/          one script per model            models/<m>/    preprocess.sh, train.sh, env.sh, weights.sh, job.conf
lib/            launcher, Slurm, environments   third_party/   original repositories (git submodules, not edited)
eval/           evaluation script               docs/          data format, hyper-parameters, metric definitions
```
