# The models that are not scripted yet

Order: by how much has to be written and decided, least first. For each model: what the original repository offers,
what has to be added for PanTS, and what has to be decided before GPU time is spent. Sources with file and line
references are in `details/`. Everything here is from reading code and papers; none of it has been run.

All of them start from the converted NIfTI tree (`<work>/nifti`, HU, 1 mm, official label ids) and end with a hard
label map per test case scored by `eval/pants_eval.py`.

| # | Model | Work to script | Decision needed first |
|---|---|---|---|
| 1 | LHU-Net | medium | none (loss weights: follow the paper, 1:1) |
| 2 | SuPreM | medium | backbone; schedule rule |
| 3 | Models Genesis | small once SuPreM runs | protocol (paper or SuPreM settings) |
| 4 | UniSeg | medium | fine-tune external weights or train from scratch |
| 5 | Universal Model | large | class table; schedule rule |
| 6 | TransUNet | medium | 2D or 3D; schedule rule |
| - | MedFormer, R-Super | official weights exist | whether to retrain |

## 1. LHU-Net

- Code: `third_party/LHUNet`, built on nnU-Net v2. Its `src/move_files.py` overwrites three core nnU-Net files with
  copies made from **nnU-Net v2.6.2** (compared against every release tag: 188 changed lines against v2.6.2, 1,649
  against current master). `env_creation.sh` clones unpinned master, which will not work. Use `third_party/nnUNet_v2.6.2`.
- Environment pins in `env_creation.sh`: Python 3.12, torch 2.5.0, CUDA 12.4, monai 1.4. The deformable-convolution
  extension (`D3D`) has no CPU build and must be compiled on a GPU node.
- There is no generic trainer. Copy `lhunetSynapseTrainer` to a PanTS trainer: patch 64 x 128 x 128, batch 2,
  lr 0.003, 1000 x 250, no deep supervision.
- The plans file used for LHU-Net must carry `patch_size` [64, 128, 128]. Otherwise `nnUNetv2_predict` tiles with the
  plans' patch size while the network is built for 64 x 128 x 128 (the predictor only recognises four hard-coded sizes).
- Data: the v2 dataset folder already built for nnU-Net can be reused, but preprocessing must be redone under
  nnU-Net v2.6.2 in its own `nnUNet_preprocessed` (file formats changed between 2.6 and 2.8).
- Labels: plain labels (softmax, 29 classes) or the official regions. With regions the loss becomes Dice + BCE. The
  paper used plain labels; use plain labels.
- Do not select the checkpoint on the test set (the Synapse recipe's validation fold is its test set).

## 2. SuPreM

- Code: `third_party/SuPreM`, MONAI. Two recipes:
  `target_applications/totalsegmentator` (matches the paper: AdamW 1e-4, 200 epochs, 96³ at 1.5 mm, HU [-250, 250]) and
  `target_applications/pancreas_tumor_detection` (private data, 4 classes, no resampling, HU [-100, 200]; not in the paper).
  Base the PanTS run on the first.
- To add: a 29-class map; plain loading of the single-label map; list files with a validation subset **held out of
  the training ids** (the recipe selects the best checkpoint on it); a prediction export (the recipe's `test.py` only
  computes Dice) using the inverse transform and the source affine.
- Keep `Spacingd(1.5 mm)`.
- Pre-trained weights: `supervised_suprem_{swinunetr,unet,segresnet}_2100.pth` (Hugging Face `MrGiovanni/SuPreM`).
  They were trained on AbdomenAtlas. **Whether PanTS test scans are part of that pre-training data has not been
  checked and matters for a fair benchmark.**
- Environment: torch 1.11 and MONAI 0.9 in the repository. On a current stack: `AddChanneld` is gone, and the launcher
  passes `--local-rank` while the code reads `--local_rank`. Unverified.
- Licence: CC BY-NC-ND. Ship our changes as patch files, not as a modified copy.
- Decide: backbone (the paper's main one is Swin UNETR; the table does not say), and the schedule rule (below).

## 3. Models Genesis

- The repository is a pre-training method. Its PyTorch part has no segmentation fine-tuning pipeline, and its 3D U-Net
  ends in a sigmoid.
- Route: SuPreM's fine-tuning code with `--model_backbone unet`. It contains the same U-Net without the sigmoid and a
  loader for the Genesis weights (`target_applications/imagecas/train.py`). The output layer for 29 classes is new.
- Input scale: (HU + 1000) / 2000 to match pre-training. The cache is clipped at 500 HU, so the upper range is saturated.
- Decide: the Models Genesis paper protocol (Adam 1e-3, early stopping, Dice loss) or the SuPreM benchmark protocol
  (which has complete public code). They cannot both be followed. Early stopping needs a validation subset of the
  training ids.

## 4. UniSeg

- Code: `third_party/UniSeg`, nnU-Net v1, installed by copying its `nnunet` folder over a pip-installed `nnunet`
  (repository states Python 3.8, torch 1.11).
- Three ways to make a PanTS entry:
  - **A. Fine-tune the released 11-task weights** (`UniSeg_Trainer_DS`, 25,000 iterations, stock v1 planner). This is
    the paper's protocol for a new dataset. The weights were trained on external data including MSD Pancreas.
  - B. Train a single-task model from scratch (the paper's single-task baseline; the prompt then carries no information).
  - C. Add PanTS as a 12th task and co-train (needs all 11 upstream datasets).
- For A: the trainer hard-codes an anisotropic first pooling [1, 2, 2]; the patch must be divisible by (16, 32, 32).
  Fine-tuning uses z-score CT normalisation while pre-training used a fixed window; this mismatch is in the official code.
- The weights are on Google Drive; the links were not tested.
- Decide: A, B or C, and whether external pre-training is acceptable for the table (label it if so).

## 5. Universal Model

- Code: `third_party/CLIP-Driven-Universal-Model`, MONAI. Complete chain: `label_transfer.py` (multi-channel h5 labels),
  `train.py`, `test.py`.
- Classes are tied to a 32-entry CLIP text embedding. PanTS has classes that are not in it (common bile duct, pancreas
  head, body and tail, pancreatic duct, superior mesenteric artery, veins). The documented route: add the dataset as
  folder `16_PanTS`, extend the class tables in `utils/utils.py` and `label_transfer.py`, and regenerate
  `txt_encoding.pth` with `pretrained_weights/clip_embedding.py` (needs the OpenAI `clip` package).
- Spacing must stay 1.5 mm (`label_transfer.py` hard-codes it).
- The Dice loss at the pinned commit flattens the prediction to one dimension and then sums over `dim=1`; SuPreM's copy
  of the same file has the working form. Verify with one batch before training.
- Output: sigmoid channels. A hard label map needs a merge rule (lesion painted last); that rule is ours.
- Disk: about 9,000 h5 files with 28 or more channels.
- Licence: CC BY-NC-ND. Patch files only.
- Decide: append the PanTS classes to the 32 or replace the table by the 28 PanTS classes; backbone (paper: Swin UNETR;
  code default: U-Net); learning rate (paper 4e-4, code 1e-4); schedule rule.

## 6. TransUNet

- The table cites the 2D paper and repository (`third_party/TransUNet`): R50-ViT-B_16 on 224 x 224 axial slices,
  volumes predicted slice by slice. `third_party/3D-TransUNet` is a different model on nnU-Net v1.
- 2D route, to add: a `PanTS` entry in `dataset_config` of `train.py` and `test.py` (29 classes); the preprocessing the
  repository describes but does not ship (clip [-125, 275], scale each volume to [0, 1]); a dataset class that reads
  slices from the volumes instead of millions of slice files; an export that copies the CT geometry and writes uint8.
- Pre-trained weights: ImageNet-21k `R50+ViT-B_16.npz` (the original Google links expired; the README gives a mirror).
- Schedule: 14k iterations at batch 24 is the original budget. 150 epochs over all PanTS slices is not feasible.
- 3D route: decoder variants need `num_queries` of at least 29; behaviour switches on substrings of task names
  (`001`, `005`, `500`); two-stage plans are assumed; no pancreas configuration exists.
- Decide: 2D (what the citation defines) or 3D (a separately named row).

## 7. MedFormer and R-Super

- Released checkpoints: `AbdomenAtlas/MedFormerPanTS` and `AbdomenAtlas/R-SuperPanTSMerlin` (26 output classes).
  Inference: `rsuper_train/predict_abdomenatlas.py`; the MedFormer card adds `--organ_mask_on_lesion`, the R-Super card
  does not. Evaluate both on the npz test cases and score with `eval/pants_eval.py`.
- Retraining MedFormer needs no conversion (the npz cache is its native input), but:
  - the released model was trained on a 26-channel cache; the cache here has 42 channels. Training on it as is gives a
    42-class model. Either select the 26 channels in the loader or state the difference;
  - the cache directory holds training and test cases together. The loader must be given the training ids only;
  - the released run held out min(200, N/10) training cases for validation (`all_train` false);
  - training needs the continuously running CPU augmentation process (`AugmentEternal.py`) and more than 30 GB of GPU
    memory at 128³ (2 GPUs, about 33 h, from the released log).
- Retraining R-Super additionally needs the Merlin CT scans and reports (access request at Stanford AIMI, about 3 TB).

## Decisions that apply to several models

1. **Schedule rule** for the MONAI models and TransUNet: same epoch count as the original (compute grows with the
   dataset) or same number of optimiser steps. One rule for all, stated in the release.
2. **Validation subset.** SuPreM, Models Genesis (early stopping) and the Universal Model select checkpoints on a
   validation list. Use one fixed, documented subset of the training ids for all of them.
3. **External pre-training** (SuPreM, UniSeg, Models Genesis, Universal Model, TransUNet): mark it in the table, and
   check overlap between the pre-training data and the PanTS test set where the data are abdominal CT.
4. **Original repositories or one shared framework.** This folder uses each original repository. If one shared
   framework is preferred, the plan changes for every model.
