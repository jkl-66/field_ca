# Original hyper-parameters

Rule for the first run of every model: **use the released code at the pinned commit with its default settings, and
where the paper states a different value, record both.** Paper and code disagree somewhere for almost every model, so
"the original setting" has to be one or the other; the code is what produced the released results and what others can
re-run. Every row below is sourced line by line in the two detailed reports:

- [`details/hyperparams_nnunet_unetpp_mednext_uniseg_lhunet.md`](details/hyperparams_nnunet_unetpp_mednext_uniseg_lhunet.md)
- [`details/hyperparams_suprem_genesis_universal_transunet.md`](details/hyperparams_suprem_genesis_universal_transunet.md)

Those reports come from reading the papers (arXiv versions) and the code. Nothing in them was executed.

## 1. nnU-Net, UNet++, MedNeXt

| | nnU-Net (official PanTS recipe) | UNet++ | MedNeXt |
|---|---|---|---|
| Paper | arXiv 1809.10486 / 1904.08128; ResEnc presets 2404.09556 | arXiv 1912.05074, 1807.10165 | arXiv 2303.09975 |
| Code | `nnUNet-PanTS-regions` (nnunetv2 2.8.1 fork) | `UNetPlusPlus/pytorch` (nnU-Net v1.6.4 fork) | `MedNeXt` (nnU-Net v1 fork) |
| Planner / plans | `nnUNetPlannerResEncMIso1x1x1` / `nnUNetResEncUNetMPlansIso1x1x1` (official plans file reused) | `ExperimentPlanner3D_v21` / `nnUNetPlansv2.1` | `ExperimentPlanner3D_v21_customTargetSpacing_1x1x1` / `nnUNetPlansv2.1_trgSp_1x1x1` |
| Trainer | `nnUNetTrainer_onlyMirror01_PanCrop` | `nnUNetPlusPlusTrainerV2` (`_DS` variant, see below) | `nnUNetTrainerV2_MedNeXt_L_kernel3` |
| Spacing / patch / batch | 1 mm / 112 x 128 x 160 / 2 | 1 mm (median) / from the planner (112 x 112 x 160 on a 6-case test set) / 2 | 1 mm / 128³ / 2 |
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
  the pinned commit is applied to the shallowest head only (README, "Models", and the trainer file). The `_DS` trainer restores deep
  supervision over all heads with equal weights and changes nothing else.
- **MedNeXt.** Paper and code agree. Weight decay, the poly schedule and the AdamW eps are in the code only. The paper
  lowered the kernel-5 learning rate to 1e-4 on one dataset only; the default stays 1e-3.

## 2. LHU-Net, UniSeg, SuPreM, Models Genesis, Universal Model, TransUNet

| Model | Settings used | Source and deviations |
|---|---|---|
| LHU-Net | nnU-Net v2.6.2 with the authors' files; stock planner (1 mm); patch 64 x 128 x 128, batch 2; SGD 0.003, Nesterov 0.99, wd 3e-5, poly 0.9; 1000 x 250; Dice + CE 1:1; no deep supervision, no mixed precision | `lhunetSynapseTrainer` unchanged (paper Table 1, Sec. 3.1). The code's 0.35 / 0.65 loss weights apply to dataset id 700 only; the paper states 1:1 |
| UniSeg | Fine-tuning of the released 11-task weights; stock v2.1 planner (1 mm, CT normalisation of nnU-Net v1); SGD 0.01, poly 0.9; 100 x 250; batch 2 | `UniSeg_Trainer_DS`. Patch 64 x 192 x 192 = the pre-training patch: the trainer fixes the pooling, and the planner's patch for 1 mm data is not divisible by it |
| SuPreM | Swin UNETR, `supervised_suprem_swinunetr_2100.pth`; 1.5 mm, 96³, batch 2, 1 crop; HU [-250, 250]; AdamW 1e-4, wd 1e-5; warm-up 20, cosine, 200 epochs over all training cases; softmax Dice + CE; crops 2:1 around foreground; rot90 p 0.1, intensity shift 0.1 p 0.2 | `target_applications/totalsegmentator` = paper App. B.1.3. Best model by Dice on 40 held-out training cases every 10 epochs, as in the repository |
| Models Genesis | 3D U-Net, `Genesis_Chest_CT.pt`, all layers fine-tuned; HU [-1000, 1000] to [0, 1]; Adam 1e-3; soft Dice loss; learning rate halved after 6 epochs without improvement; early stopping after 20 | Paper Sec. 3.2, 3.3 and `keras/downstream_tasks`. The paper's loss is binary; here it is averaged over the 28 classes. Patch 128 x 128 x 64 from `pytorch/README.md`, batch 4, 1.5 mm, at most 200 epochs are our choices: the repository has no segmentation training code |
| Universal Model | Swin UNETR with the self-supervised MONAI weights; CLIP ViT-B/32 text encoding with the authors' prompt; 1.5 mm, 96³, 4 crops of one volume; HU [-175, 250]; AdamW 1e-4, wd 1e-5; warm-up 100, cosine, 2000 epochs; sigmoid Dice + BCE | `train.py` defaults and the README command. An epoch is 262 iterations, the length of the original epoch (about 2,100 volumes on 8 GPUs); one GPU is used. The 32 text classes are replaced by the 28 PanTS classes. The Dice loss at the pinned commit cannot run (it sums a flat vector over `dim=1`); the same loss with the missing dimension is used |
| TransUNet | R50-ViT-B_16, ImageNet-21k weights; axial slices, HU [-125, 275] to [0, 1], 224²; batch 24; SGD 0.01, momentum 0.9, wd 1e-4, poly 0.9; 0.5 CE + 0.5 Dice; 14,000 iterations | Paper Sec. 4.2 and `trainer.py`; paper and code agree. Slices are drawn uniformly from a random sample of 400,000 slices |

## 3. What is the same for all models

- Training cases: every converted case of `PanTS_train.csv`. SuPreM, Models Genesis and the Universal Model keep 40 of them
  for model selection, because their original training does so. Test cases are never read during training.
- 29 output channels (background and the 28 official classes), or the official regions for nnU-Net, or 28 sigmoid
  channels for the Universal Model. `pancreatic_duct` (21) has no mask in the bodymaps cache and stays empty.
- nnU-Net based trainings use all training cases (`fold all`); the final prediction of the training set, which the stock
  commands add, is skipped. Checkpoints are written every 10 epochs instead of 50, because jobs can be interrupted.
