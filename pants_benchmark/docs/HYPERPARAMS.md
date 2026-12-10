# Original hyper-parameters

Rule for the first run of every model: **use the released code at the pinned commit with its default settings, and
where the paper states a different value, record both.** Paper and code disagree somewhere for almost every model, so
"the original setting" has to be one or the other; the code is what produced the released results and what others can
re-run. Every row below is sourced line by line in the two detailed reports:

- [`details/hyperparams_nnunet_unetpp_mednext_uniseg_lhunet.md`](details/hyperparams_nnunet_unetpp_mednext_uniseg_lhunet.md)
- [`details/hyperparams_suprem_genesis_universal_transunet.md`](details/hyperparams_suprem_genesis_universal_transunet.md)

Those reports come from reading the papers (arXiv versions) and the code. Nothing in them was executed.

## 1. Scripted models

| | nnU-Net (official PanTS recipe) | UNet++ | MedNeXt |
|---|---|---|---|
| Paper | arXiv 1809.10486 / 1904.08128; ResEnc presets 2404.09556 | arXiv 1912.05074, 1807.10165 | arXiv 2303.09975 |
| Code | `nnUNet-PanTS-regions` (nnunetv2 2.8.1 fork) | `UNetPlusPlus/pytorch` (nnU-Net v1.6.4 fork) | `MedNeXt` (nnU-Net v1 fork) |
| Planner / plans | `nnUNetPlannerResEncMIso1x1x1` / `nnUNetResEncUNetMPlansIso1x1x1` (official plans file reused) | `ExperimentPlanner3D_v21` / `nnUNetPlansv2.1` | `ExperimentPlanner3D_v21_customTargetSpacing_1x1x1` / `nnUNetPlansv2.1_trgSp_1x1x1` |
| Trainer | `nnUNetTrainer_onlyMirror01_PanCrop` | `nnUNetPlusPlusTrainerV2` (`_DS` variant, see below) | `nnUNetTrainerV2_MedNeXt_L_kernel3` |
| Spacing / patch / batch | 1 mm / 112 x 128 x 160 / 2 | 1 mm (median) / from the planner (112 x 112 x 160 on the smoke set) / 2 | 1 mm / 128³ / 2 |
| Optimiser | SGD, lr 0.01, Nesterov 0.99, weight decay 3e-5 | SGD, lr 0.01, Nesterov 0.99, weight decay 3e-5 | AdamW, lr 1e-3, weight decay 3e-5, eps 1e-4 |
| Schedule | poly 0.9; 1000 epochs x 250 iterations | poly 0.9; 1000 x 250 | poly 0.9; 1000 x 250 |
| Loss | Dice + BCE over 28 regions, deep supervision | Dice + CE (softmax, 29 classes) | Dice + CE, deep supervision |
| CT normalisation | clip [-1000, 456], mean -260.73, std 439.69 (official fingerprint) | nnU-Net v1: clip to the 0.5 / 99.5 percentiles of foreground, global z-score | same as UNet++ |
| Augmentation | nnU-Net v2 default; mirroring on axes 0 and 1 only | nnU-Net v1 `moreDA` | nnU-Net v1 `moreDA` |
| Foreground sampling | 33% of patches, restricted to pancreas labels 17 to 21 and 28 | 33% of patches, any class | 33% of patches, any class |
| Mixed precision | yes | yes | yes |
| Inference | sliding window, overlap 0.5, mirroring on axes 0 and 1 | sliding window step 0.5, mirroring | sliding window step 0.5, mirroring |
| Reported cost | 93 s per epoch, about 26 h, one A100 (official log) | not stated | L kernel 3: 17 GB, about 68 h on one A100 40 GB (2404.09556 Table 1) |

Paper against code, where they differ:

- **nnU-Net.** The 2018 preprint describes Adam 3e-4 with a plateau schedule; the released code follows the later
  paper (SGD 0.01, poly, 1000 x 250). The official PanTS model used the released code.
- **UNet++.** The papers describe a Keras implementation: Adam 3e-4, early stopping, four nested levels, equal-weight
  deep supervision. The repository's 3D code is an nnU-Net v1 fork with nnU-Net's settings and five levels. Its loss at
  the pinned commit is applied to the shallowest head only (README section 7.2). The `_DS` trainer restores deep
  supervision over all heads with equal weights and changes nothing else.
- **MedNeXt.** Paper and code agree. Weight decay, the poly schedule and the AdamW eps are in the code only. The paper
  lowered the kernel-5 learning rate to 1e-4 on one dataset only; the default stays 1e-3.

## 2. Models not scripted yet

| Model | Original setting to reproduce (default entry) | Main disagreement or missing piece |
|---|---|---|
| LHU-Net | Synapse configuration on nnU-Net **v2.6.2**: patch 64 x 128 x 128, batch 2, SGD lr 0.003, 1000 x 250, no deep supervision, no mixed precision | Paper says loss weights 1:1; code uses 0.35 / 0.65 only for dataset id 700. No generic trainer: a PanTS trainer has to be copied from the Synapse one |
| UniSeg | Fine-tuning of the released 11-task weights: `UniSeg_Trainer_DS`, SGD lr 0.01, 100 x 250 iterations | The paper gives no spacing or CT normalisation. The pre-training data include MSD Pancreas |
| SuPreM | Swin UNETR with `supervised_suprem_swinunetr_2100.pth`; AdamW lr 1e-4, weight decay 1e-5, warm-up 20, 200 epochs, batch 2, 96³ at 1.5 mm | Paper implies BCE + Dice, code uses softmax Dice + CE. The pancreas recipe in the repository (lr 5e-4, 800 to 1000 epochs, HU [-100, 200]) is not in the paper |
| Models Genesis | `Genesis_Chest_CT.pt` in the 3D U-Net, all layers fine-tuned; paper: Adam 1e-3, early stopping, HU [-1000, 1000] scaled to [0, 1], Dice loss | No PyTorch segmentation pipeline in the repository |
| Universal Model | Swin UNETR + CLIP ViT-B/32 text embedding; code: AdamW lr 1e-4, warm-up 100, 2000 epochs, 96³ at 1.5 mm, HU [-175, 250], sigmoid Dice + BCE | Paper says lr 4e-4, warm-up 50, batch 6 per GPU; the code default backbone is U-Net |
| TransUNet | 2D: R50-ViT-B_16, 224², SGD lr 0.01, momentum 0.9, weight decay 1e-4, batch 24, 14k iterations | Paper and code agree. No preprocessing script in the repository |

Two points apply to all of them and need one rule for the whole benchmark:

1. **Schedules do not transfer by themselves.** The original epoch counts refer to datasets 3 to 8 times smaller than
   PanTS (and TransUNet counts 14k iterations over 2,211 slices). Keeping the epoch count multiplies the compute;
   keeping the number of optimiser steps shows each case less often. The nnU-Net family is not affected (fixed 250
   iterations per epoch).
2. **Spacing.** SuPreM (paper recipe) and the Universal Model resample to 1.5 mm and crop 96³. Feeding the 1 mm cache
   without that resampling changes the field of view of a patch from 144 mm to 96 mm. Keep their resampling.
