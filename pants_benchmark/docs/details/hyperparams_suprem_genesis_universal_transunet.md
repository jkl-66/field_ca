# Original hyper-parameters and PanTS adaptation plan: SuPreM, Models Genesis, Universal Model, TransUNet (+ 3D TransUNet audit)

Research-only audit (papers + code). Nothing was trained and no existing clone was modified.

## 0. Scope, sources, conventions

**Target data (as given):** PanTS, about 9,000 training CTs, already resampled to 1x1x1 mm, HU restored and clipped to [-991, 500]; single-label map with ids 0..28 (`pancreatic_lesion` = 28). Evaluation is on class 28 (patient-level sensitivity/specificity/AUC by predicted-lesion-volume threshold, and Dice).

**Statement tags**

| Tag | Meaning |
|---|---|
| [paper] | Read in the paper text fetched for this audit (arXiv id + section given) |
| [code] | Read in the repository at the commit below (`<repo>/<path>:<line>`) |
| [inferred] | My conclusion from the two above; not stated by the authors |
| [memory, unverified] | From general knowledge, not checked in this audit |

**Repositories and commits**

| Repo | HEAD commit | Licence [code] |
|---|---|---|
| MrGiovanni/SuPreM | `3e729951c61f729cd2fa6ceefa8e021bcfcd4985` | CC BY-NC-ND 4.0 (`SuPreM/LICENSE`) |
| MrGiovanni/ModelsGenesis | `4c6c3bdee39e27c20622f1e9a2a8186833e97ceb` | ASU non-commercial research licence, patent pending (`ModelsGenesis/LICENSE`) |
| ljwztc/CLIP-Driven-Universal-Model | `43c12399cc98a40f447342a8dc2cecae5edae84c` | CC BY-NC-ND 4.0 (`CLIP-Driven-Universal-Model/LICENSE`) |
| Beckschen/TransUNet | `02ef0010b36eb8328b5e689eadaf613602edf9b8` | Apache-2.0 |
| Beckschen/3D-TransUNet | `9f18182f5f7b26fc81e2f2d70fb5c40ee8a58908` (2024-07-26, "Update README.md") | Apache-2.0 |

**Papers fetched**

| arXiv id | Title | Fetch status |
|---|---|---|
| 2501.11253 | How Well Do Supervised 3D Models Transfer to Medical Imaging Tasks? (SuPreM) | Full HTML fetched |
| 2310.16754 | CAD -- Contextual Multi-modal Alignment for Dynamic AVQA | Fetched; **not a SuPreM paper** (see 0.1) |
| 2004.07882 | Models Genesis (Medical Image Analysis version) | arxiv.org/html is partial; full text read from ar5iv and the PDF |
| 1908.06912 | Models Genesis: Generic Autodidactic Models for 3D Medical Image Analysis (MICCAI 2019) | arxiv.org/html returns 404; PDF and ar5iv fetched |
| 2301.00785 | CLIP-Driven Universal Model for Organ Segmentation and Tumor Detection | Full HTML fetched |
| 2102.04306 | TransUNet: Transformers Make Strong Encoders for Medical Image Segmentation | Full HTML fetched |
| 2310.07781 | 3D TransUNet: Advancing Medical Image Segmentation through Vision Transformers | Full HTML fetched |

### 0.1 Findings that change the plan

1. **arXiv 2310.16754 is not SuPreM.** That id is an unrelated audio-visual question-answering paper. arXiv 2501.11253 (the id cited in the PanTS benchmark table, `PanTS/README.md:80`) *is* the ICLR 2024 SuPreM paper: it was submitted to arXiv on 20 Jan 2025 with the comment "Accepted to ICLR-2024" [paper, abs page]. There is one SuPreM paper, not two.
2. **"Spacingd is not needed because the data are already 1 mm" is not faithful for two of the four models.** SuPreM's paper recipe (TotalSegmentator code path) and the Universal Model both resample to 1.5 mm isotropic and crop 96^3 voxels (144 mm field of view). Feeding 1 mm data without `Spacingd` shrinks the field of view to 96 mm. Keep `Spacingd(1.5)` on top of the 1 mm data, or record the removal as a deviation. Only SuPreM's `pancreas_tumor_detection` recipe has no resampling, and it was written for 0.5 mm pre-cropped pancreas ROIs.
3. **The Universal Model's released Dice loss looks broken at HEAD.** `CLIP-Driven-Universal-Model/utils/loss.py:20-24` flattens to 1-D and then sums over `dim=1`, which should raise an index error [code; not executed, PyTorch was not available in the audit environment]. SuPreM's copy of the same loss uses `view(predict.shape[0], -1)` (`SuPreM/supervised_pretraining/utils/loss.py:36-37`). A one-line fix is required before any training.
4. **Epoch-based schedules do not transfer to 9,000 volumes without a rule.** Every recipe below counts epochs over a dataset 4 to 8 times smaller than PanTS (and TransUNet counts 2D slices). See section 5.1; this needs an explicit decision.
5. **The TransUNet benchmark row cites the 2D paper and the 2D repo** (`PanTS/README.md:84`). 3D TransUNet is a different architecture and paper.
6. **Licences.** SuPreM and the Universal Model are CC BY-NC-ND: publishing modified copies of their code in a public repository may not be permitted. Ship the adaptation as separate files or patches against the pinned commit and ask the authors for permission [inferred; not legal advice].
7. **Every repo-level default differs somewhere from its paper** (learning rate, warm-up, batch size, epochs). The tables flag each case. "Original hyper-parameters" therefore needs a rule: paper value, or code default at the pinned commit.

---

## 1. SuPreM

### 1.1 What exists

- Pre-training code (`supervised_pretraining/`), three fine-tuning recipes under `target_applications/` (`totalsegmentator`, `imagecas`, `pancreas_tumor_detection` plus a 5-fold copy) [code].
- The paper's fine-tuning experiments are TotalSegmentator and a proprietary (JHH) dataset [paper 2501.11253 App. B.1.3]. The `totalsegmentator` recipe matches the paper's numbers; the `pancreas_tumor_detection` recipe uses different values that do not appear in the paper [inferred].

### 1.2 Hyper-parameters

**(a) Fine-tuning**

| Item | Paper (2501.11253) | Code: `totalsegmentator` (paper-matching) | Code: `pancreas_tumor_detection` | Disagreement |
|---|---|---|---|---|
| Backbones | U-Net, SegResNet, Swin UNETR (Sec. 1, Table 2); efficiency study uses Swin UNETR (Fig. 2 caption) | `swinunetr`, `unet`, `segresnet` (`train.py:199,225,244`) | same three for training (`train.py:136,161,179`); **inference has no `unet` branch** (`inference.py:148,181`) | - |
| Weights | "available at Hugging Face" (App. Table 6) | `supervised_suprem_{swinunetr,segresnet,unet}_2100.pth` from `https://huggingface.co/MrGiovanni/SuPreM/resolve/main/<file>` (`README.md:49-51`) | same (`README.md:53-55`) | - |
| Optimiser | AdamW, beta 0.9/0.999 (B.1.2, "configurations from pre-training persist", B.1.3) | `AdamW` (`train.py:273`) | `AdamW` (`train.py:208`) | - |
| LR | 1e-4 (B.1.2) | 1e-4 (`train.py:364`) | argparse 1e-4 (`train.py:294`), **shell passes 5e-4** (`shell_scripts/step1.train.*.sh:15`) | pancreas recipe differs from paper |
| Weight decay | 1e-5 (B.1.2) | 1e-5 (`train.py:365`) | 1e-5 (`train.py:295`) | - |
| Schedule | cosine, warm-up 20 epochs (B.1.3) | `LinearWarmupCosineAnnealingLR`, warm-up 20 (`train.py:275,363`) | same (`train.py:210,293`) | - |
| Epochs | max 200, single GPU (B.1.3) | 201 (`train.py:361`) | argparse 200 (`train.py:291`); shell 800 single-GPU / 1000 on 8 GPUs; loop is `<=` so one extra epoch (`train.py:241`) | pancreas recipe differs |
| Batch size | 2 per GPU (B.1.2) | argparse 1 (`train.py:372`); README passes 2 (`README.md:73`); `hg.sh:46` passes 8 | `run.sh:4`: batch 8 x 4 crops (SegResNet), 2 x 2 (Swin UNETR) | code has three different values |
| Crops per volume | not stated | `num_samples` 1 (`train.py:384`) | 4 or 2 (`run.sh:4-5`) | - |
| Patch | 96x96x96 (B.1.2) | 96^3 (`train.py:381-383`) | 96^3 (`train.py:307-309`) | - |
| Spacing | not stated | 1.5 mm isotropic (`train.py:378-380`, `dataset/dataloader.py:257-261`) | **no resampling** (`dataset/dataloader.py:112-166`) | - |
| HU window | not stated | [-250, 250] -> [0, 1], clip (`train.py:374-377`) | [-100, 200] -> [0, 1] (`train.py:303-306`, shell) | differs from pre-training window [-175, 250] |
| Loss | BCE + Dice for pre-training; "configurations persist" (B.1.2-3) | `DiceCELoss(to_onehot_y=True, softmax=True)` (`train.py:36`) | same (`train.py:41`) | **paper implies sigmoid BCE+Dice, code uses softmax CE+Dice** |
| Augmentation | not stated | Orientation RAS, foreground crop, RandRotate90 p=0.10, RandShiftIntensity 0.10 p=0.20 (`dataloader.py:256-292`) | RandRotate90 p=0.8, RandFlip p=0.4, RandShiftIntensity p=0.5, Gaussian smooth p=0.2, Gaussian noise p=0.2 (`dataloader.py:116-164`) | - |
| Pos:neg sampling | not stated | `RandCropByPosNegLabeld` pos 2 : neg 1 (`dataloader.py:272-281`) | pos 3 : neg 1 (`dataloader.py:136-145`) | - |
| Model selection | best average DSC on validation (Sec. 3.2) | best validation Dice every 10 epochs -> `best_model.pth` (`train.py:313-326`) | none; `checkpoint_epoch_N.pth` every 50 epochs + `model.pth` (`train.py:252-270`) | - |
| Inference | not stated | sliding window 96^3, overlap 0.5, Gaussian (`test.py:69,304`) | overlap 0.75, Gaussian, softmax, argmax (`inference.py:43-45,129`) | - |
| Post-processing | not stated | none in `test.py` | in `eval.py` only: largest pancreas component, lesion size limits, lesion must touch dilated pancreas (`shell_scripts/step3.eval.sh:7`) | - |

**(b) Pre-training (context only)**

| Item | Paper (App. B.1.2) | Code | Disagreement |
|---|---|---|---|
| Data | 2,100 CT volumes, 25 structures + 7 pseudo tumour classes | AbdomenAtlas 1.1 lists | - |
| Optimiser / LR / WD | AdamW, 1e-4, 1e-5 | argparse 1e-4 (`supervised_pretraining/train.py:228`); **README command passes 1e-3** (`supervised_pretraining/README.md:63`) | LR |
| Warm-up / epochs | 100 epochs warm-up, max 800 | warm-up 20 (`train.py:227`, README), 800 (`train.py:226`) | warm-up |
| Batch / GPUs | 2 per GPU, 4 A100, DDP | README: batch 8 (U-Net) or 16 (SegResNet), 8 GPUs | batch, GPUs |
| Patch / spacing / HU | 96^3; spacing and HU not stated | 96^3, 1.5 mm, [-175, 250] (`train.py:238-247`) | - |
| Loss | BCE + Dice | `DiceLoss` + `Multi_BCELoss` (`train.py:117-118`) | - |
| Framework | MONAI 0.9.0 | `monai==0.9.0` (`requirements.txt`) | - |

### 1.3 Documented commands and data layout

TotalSegmentator recipe [code, `target_applications/totalsegmentator/README.md:30-89`]:

```bash
conda create -n suprem python=3.8 -y
pip install torch==1.11.0+cu113 torchvision==0.12.0+cu113 torchaudio==0.11.0 --extra-index-url https://download.pytorch.org/whl/cu113
pip install monai[all]==0.9.0
pip install -r requirements.txt
cd target_applications/totalsegmentator/pretrained_weights/
wget https://huggingface.co/MrGiovanni/SuPreM/resolve/main/supervised_suprem_swinunetr_2100.pth
cd ..
python -W ignore -m torch.distributed.launch --nproc_per_node=1 --master_port=$RANDOM_PORT train.py --dist \
  --model_backbone swinunetr --log_name <name> --map_type <task> --num_class <K> \
  --dataset_path <data-root> --num_workers 8 --batch_size 2 \
  --pretrain pretrained_weights/supervised_suprem_swinunetr_2100.pth --percent <N>
python -W ignore -m torch.distributed.launch --nproc_per_node=1 --master_port=$RANDOM_PORT test.py --dist \
  --model_backbone swinunetr --log_name <name> --map_type <task> --num_class <K> \
  --dataset_path <data-root> --pretrain out/<name>/best_model.pth --train_type efficiency
```

Pancreas recipe [code, `target_applications/pancreas_tumor_detection/README.md:63-98`]:

```bash
bash shell_scripts/step1.train.singlegpu.sh segresnet pretrained_weights/supervised_suprem_segresnet_2100.pth 8 4
bash shell_scripts/step2.inference.singlegpu.sh segresnet out/segresnet.jhh/model.pth segresnet.jhh
bash shell_scripts/step3.eval.sh inference/segresnet.jhh <data-root> segresnet.jhh
```

Data layout (both recipes) [code, `dataset/dataloader.py:188-195` (pancreas), `:349-352` (TotalSegmentator)]:

- `<data-root>/<case>/ct.nii.gz` and `<data-root>/<case>/segmentations/<structure>.nii.gz` (one binary mask per structure).
- List files in `dataset/dataset_list/`: one case id per line (first tab-separated field). TotalSegmentator uses `train_<percent>.txt`, `val.txt`, `test.txt`; the pancreas recipe uses `<dataset_list>.txt`.
- Label encoding: a class map `{index: structure_name}` is turned into one integer label map at load time; later indices overwrite earlier ones (`dataloader.py:102-109`).

### 1.4 Adaptation plan for PanTS

Recommended base: the `totalsegmentator` recipe (matches the paper). Changes:

1. **Class map.** Add `class_map_pants = {1: 'adrenal_gland_left', ..., 28: 'pancreatic_lesion'}` next to the existing maps and register it in `totalseg_taskmap_set` (`totalsegmentator/dataset/dataloader.py:58-183`); run with `--map_type pants --num_class 29`.
2. **Label loading.** PanTS already has a single-label map, so replace the per-structure merge (`dataloader.py:238,242-249`) with a plain `LoadImaged(keys=["image","label"])`. If per-structure masks are used instead, keep the merge: index order 17 -> 18..21 -> 28 reproduces "lesion overrides pancreas" [inferred].
3. **List files.** Write `dataset/dataset_list/train_9000.txt` (or the chosen training subset), `val.txt`, `test.txt` and pass `--percent 9000` (`dataloader.py:348,364,381`). The recipe selects the best checkpoint on `val.txt`, so a validation subset must be held out of the 9,000 training cases, never taken from the test ids.
4. **Spacing.** Keep `Spacingd(1.5)` to stay with the paper recipe (`dataloader.py:257-261`); the 1 mm input is simply resampled on the fly. Dropping it is a recorded deviation (0.1 item 2).
5. **HU window.** The code default is [-250, 250]; the pre-training window is [-175, 250]. Both lie inside [-991, 500], so the PanTS clip loses nothing [inferred]. Use the code default of the recipe and record it.
6. **Prediction export.** `test.py` only computes Dice. Add an export step modelled on the pancreas recipe: `invert_transform` (`pancreas_tumor_detection/utils/utils_test.py:726-737`, `Invertd` with nearest interpolation) followed by `nib.save` with the source affine (`pancreas_tumor_detection/inference.py:48-54`).
7. **U-Net backbone.** If U-Net is used with the pancreas recipe, add a `unet` branch to `inference.py:148-202`. Whether the released U-Net checkpoint contains an output head of a different shape was not checked (weights were not downloaded).
8. **Things to switch off for 9,000 cases (pancreas recipe only).** `train.py:100-113` writes every first-epoch crop to `visual/` as NIfTI; `train.py:274` calls `dist.destroy_process_group()` even without `--dist`. The test transform has no `Orientationd` while training uses RAS (`dataloader.py:116` vs `:168-182`), so train and test orientations differ unless the data are already RAS.

### 1.5 What inference saves

- Pancreas recipe: hard argmax map `combined_labels.nii.gz` (uint8, source affine) plus one binary mask per class under `segmentations/`; with `--saveprobabilities`, per-class softmax x 255 as uint8 NIfTI (`inference.py:44-68`). The remapping `1,2,3,4 -> 1,3,4,5` at `inference.py:51` and the pancreas merge at `:74-79` are specific to the 5-class JHH map and must be removed for 29 classes.
- TotalSegmentator recipe: nothing is written by `test.py` [code].
- Hard 29-class map in input geometry: softmax -> argmax -> `Invertd` (nearest) -> save as uint8 with the input affine. The argmax index is already the PanTS id.

### 1.6 Default benchmark entry

**Decision (2026-12-11): the pancreas recipe is used** (`pancreas_tumor_detection/train.py`, Swin UNETR), because it is the authors' own code for this task. The text below was written before.

Swin UNETR fine-tuned with the TotalSegmentator recipe [inferred]. Reasons: the paper's stated fine-tuning settings match this code path; the repo's fine-tuning README and scripts default to `arch=swinunetr` (`totalsegmentator/README.md:59,67`, `hg.sh:35`); the paper's efficiency analysis uses Swin UNETR (Fig. 2 caption) and its tumour-classification comparison is against a Swin UNETR baseline (Fig. 3). The pancreas recipe's own default is SegResNet (`pancreas_tumor_detection/run.sh:4`); it is a reasonable second entry but its settings are not in the paper. The PanTS table does not say which backbone its SuPreM row used.

### 1.7 Environment

- Pins [code]: Python 3.8, `torch==1.11.0+cu113`, `monai[all]==0.9.0`, `pytorch-lightning==1.6.4`, `h5py==3.6.0`.
- `AddChanneld` is imported and used (`totalsegmentator/dataset/dataloader.py:3,255`; `pancreas_tumor_detection/dataset/dataloader.py:115,171`). It is removed in recent MONAI (1.3+) [memory, unverified]; replace with `EnsureChannelFirstd` or pin MONAI.
- `LoadImage` is constructed with positional arguments (`dataloader.py:204`; pancreas `:64`); the signature changed across MONAI releases [memory, unverified].
- Launcher: `python -m torch.distributed.launch` with `--local_rank` (`train.py:347`; pancreas `:280`). The PyTorch 2.x launcher passes `--local-rank` [memory, unverified], which this argparse rejects.
- `torch.load` is called without `weights_only`; recent PyTorch defaults to `weights_only=True`, which may reject these checkpoints [memory, unverified].
- The U-Net's `ContBatchNorm3d` always normalises with batch statistics, also at inference (`model/unet3d.py:13-17`), so predictions depend on the sliding-window batch composition [code].

---

## 2. Models Genesis

### 2.1 What exists

- Self-supervised pre-training code and the `UNet3D` backbone (`pytorch/`), a Keras target-task example (`keras/downstream_tasks/`), and an nnU-Net v1 variant (`competition/`) [code].
- **No PyTorch segmentation fine-tuning pipeline.** `pytorch/README.md:113-163` is a snippet with `DataLoader(Your Dataset, ...)`; it has no data loading, sliding-window inference or evaluation.
- The nnU-Net weights only fit tasks with the identical architecture (Task003_Liver, Task006_Lung) (`competition/README.md:50`).

### 2.2 Hyper-parameters

**(a) Fine-tuning on target segmentation tasks**

| Item | Paper (2004.07882) | Code | Disagreement |
|---|---|---|---|
| Backbone | 3D U-Net; encoder + decoder fine-tuned, last layer replaced by a 1x1x1 conv; all layers fine-tuned (Sec. 3.2) | `UNet3D`, channels 64/128/256/512, BatchNorm, transposed-conv upsampling, final 1x1x1 conv followed by a **built-in sigmoid** (`pytorch/unet3d.py:97-122`) | - |
| Weights | - | `Genesis_Chest_CT.pt` at `https://huggingface.co/MrGiovanni/ModelsGenesis/resolve/main/Genesis_Chest_CT.pt` (`pytorch/README.md:42`); checkpoint key `state_dict`, parameter names prefixed `module.` (`README.md:137-143`) | - |
| Optimiser | Adam, lr 1e-3, beta 0.9/0.999, eps 1e-8 (Sec. 3.3) | Keras configs: Adam 1e-3 (lung nodule), **1e-2 (liver)** (`keras/downstream_tasks/config.py:243-244,317-318`); PyTorch snippet: **SGD momentum 0.9, wd 0** (`pytorch/README.md:148`) | liver LR; PyTorch snippet contradicts the paper |
| Schedule | early stopping on the validation set (Sec. 3.3) | `ReduceLROnPlateau(factor 0.5, patience 6, min_lr 1e-6)` + early stopping, patience 50 (nodule) / 20 (liver) (`keras/downstream_tasks/utils.py:124-136`, `config.py:245,319`) | plateau scheduler not in paper |
| Epochs | not stated | `nb_epoch = 10000` cap (`config.py:250,324`) | - |
| Batch size | not stated | 16 (`config.py:247,321`) | - |
| Patch | pre-training 64x64x32; "input is not limited to sub-volumes with certain size" (Sec. 3.3); nodule task uses 64x64x32 crops at 1 mm (Sec. 3.2.2) | 64x64x32 (`config.py:238-240,312-314`); README: any size "divisible by 16", suggests 128x128x64 or 160x160x96 (`pytorch/README.md:167-170`) | the network has 3 pooling steps, so divisibility by 8 is what the code needs (`pytorch/unet3d.py:67-81`) |
| Spacing | 1x1x1 mm for the nodule task (Sec. 3.2.2); not stated for liver | not in code | - |
| HU / normalisation | clip [-1000, 1000], scale to [0, 1] (Sec. 2.1); "raw image intensities were normalized to the [0,1] range" for all tasks (Sec. 3.1) | `hu_min=-1000`, `hu_max=1000` (`config.py:310-311`; `pytorch/config.py:14-15`); README recommends the same for CT targets (`pytorch/README.md:165`) | - |
| Loss | not stated for segmentation | Dice loss, smooth 1 (`keras/downstream_tasks/utils.py:43-50,93-99`; `pytorch/README.md:123-127`) | - |
| Augmentation | random flipping, transposing, rotating, Gaussian noise (Sec. 3.3) | data generators in the Keras task files | - |
| Pos/neg sampling | not stated | not applicable (pre-extracted crops) | - |
| Inference | not stated | Keras `model.predict` on fixed crops; no sliding window anywhere | - |
| Repeats | 10 runs per task (Sec. 3.3) | `run` argument (`config.py:281`) | - |

**(b) Pre-training (context only)**

| Item | Paper | Code | Disagreement |
|---|---|---|---|
| Data | 623 chest CTs of LUNA 2016 (2004.07882 Sec. 3.1); the MICCAI version says 534 LIDC-IDRI CTs (1908.06912, "Experiment protocol") | LUNA16 cubes, folds 0-4 train, 5-6 validation (`pytorch/config.py:11-13`) | the two papers use different sets |
| Input | 64x64x32 sub-volumes, air-only and tissue-only crops excluded (Sec. 3.1) | 64x64x32, 32 cubes per scan (`config.py:16-19`) | - |
| Loss | MSE (Sec. 3.1) | `nn.MSELoss` (`pytorch/Genesis_Chest_CT.py:55`) | - |
| Optimiser | SGD, lr 1e0, `ReduceLROnPlateau` (Sec. 3.3) | SGD lr 1, momentum 0.9, **`StepLR(step 40, gamma 0.5)`** (`Genesis_Chest_CT.py:58,64`; `config.py:26,31-32`) | scheduler |
| Batch / epochs | not stated | batch 6, up to 10000 epochs, patience 50 (`config.py:25,30-31`) | - |
| Transform rates | - | non-linear 0.9, painting 0.9 (out 0.8 / in 0.2), local shuffle 0.5, flip 0.4 (`config.py:35-40`) | - |

### 2.3 Documented commands and data layout

- Pre-training only: `python -W ignore infinite_generator_3D.py --fold $subset --scale 32 --data <luna16-root> --save generated_cubes` for subsets 0..9, then `python -W ignore pytorch/Genesis_Chest_CT.py` (`pytorch/README.md:210-224`).
- Fine-tuning: no command. The README gives the loading snippet (`pytorch/README.md:134-148`) and the data advice in `:165-170`. No dataset list format or label encoding is defined.

### 2.4 Adaptation plan for PanTS

There is no original pipeline to reproduce, so any PanTS run is a new implementation built around the released weights. Two published reference points exist:

- the Models Genesis paper protocol (Adam 1e-3, early stopping, [-1000, 1000] -> [0, 1], Dice loss, small fixed crops);
- the SuPreM paper, which fine-tunes the released Models Genesis U-Net with the same settings as every other backbone (2501.11253 App. B.1.1, Table 6), using weights `self_supervised_models_genesis_unet_620.pt` (`SuPreM/target_applications/imagecas/README.md:51`).

Recommended route [inferred]: reuse the SuPreM fine-tuning code with `--model_backbone unet`, because it already contains the same `UNet3D` without the sigmoid and a Genesis weight loader.

1. **Loading the weights.** Copy the loader from `SuPreM/target_applications/imagecas/train.py:142-153`: read `checkpoint['state_dict']`, strip the leading `module.`, skip every `out_tr` parameter, and load the rest. The new `out_tr.final_conv` (64 -> 29 channels) stays randomly initialised.
2. **Output head.** Use a model without the final sigmoid (`SuPreM/.../model/unet3d.py:104-107` comments it out) so that softmax cross-entropy can be applied; `ModelsGenesis/pytorch/unet3d.py:105` applies sigmoid inside the network.
3. **Normalisation.** Use (HU + 1000) / 2000 to stay on the pre-training scale. With PanTS clipped to [-991, 500] the input range becomes about [0.005, 0.75]; values above 500 HU are already saturated in the data. Record this as a data-imposed deviation [inferred].
4. **Patch size.** Any size divisible by 8. The paper pre-trained on 64x64x32 and says larger inputs are allowed; the README suggests 128x128x64 or 160x160x96.
5. **Loss for 29 classes.** The paper's binary Dice loss does not define a multi-class form. Choose and document one (for example softmax Dice + CE as in SuPreM's code).
6. **Protocol choice.** Decide between (i) the Models Genesis paper optimiser settings and (ii) the SuPreM benchmark settings. They cannot both be followed. Option (ii) has complete public code; option (i) is closer to the cited paper.
7. **Sliding-window inference and export.** Take from the SuPreM pipeline (section 1.4 items 6-7).

### 2.5 What inference saves

Nothing in this repo. With the SuPreM pipeline: softmax -> argmax -> inverse transform -> uint8 NIfTI (section 1.5).

### 2.6 Default benchmark entry

`Genesis_Chest_CT.pt` loaded into the 19.08 M-parameter `UNet3D`, all layers fine-tuned [paper Sec. 3.2; inferred]. The Keras `.h5` weights need TensorFlow 1.14 and the nnU-Net weights only fit two MSD architectures, so neither is usable here.

### 2.7 Environment

- Pins [code]: `tensorflow-gpu==1.14.0`, `keras==2.2.4`, `torch==1.3.1` (`requirements.txt`); `pytorch/README.md:24-25` says Python 2.7+, PyTorch 1.3.1.
- `pytorch/unet3d.py` uses only `torch.nn`, so it should import under PyTorch 2.x [inferred, not executed]. The Keras path cannot run on current CUDA stacks [memory, unverified].
- `ContBatchNorm3d` uses batch statistics at inference here too (`pytorch/unet3d.py:13-17`).

---

## 3. CLIP-Driven Universal Model

### 3.1 What exists

Complete 3D pipeline: `label_transfer.py` (label conversion), `train.py`, `validation.py`, `test.py`, `pred_pseudo.py` [code]. It is written around 14 partially labelled public datasets and a fixed 32-class template.

### 3.2 Hyper-parameters

**(a) Training (the paper has a single training stage; there is no separate fine-tuning recipe in this repo)**

| Item | Paper (2301.00785) | Code default | Disagreement |
|---|---|---|---|
| Backbone | Swin UNETR as vision encoder (App. C.2); U-Net also evaluated (Sec. 5, Table 8) | `--backbone unet` in `train.py:214`; `swinunetr` in `test.py:135` | **paper main = Swin UNETR, training default = U-Net** |
| Initial weights | - | Swin UNETR: `swin_unetr.base_5000ep_f48_lr2e-4_pretrained.pt` from `https://github.com/Project-MONAI/MONAI-extra-test-data/releases/download/0.8.1/`; U-Net: `Genesis_Chest_CT.pt` (`pretrained_weights/README.md`); `--pretrain` default is `None` (`train.py:216`) | README training command passes no `--pretrain` |
| Released models | - | `clip_driven_universal_swin_unetr.pth`, `clip_driven_universal_unet.pth` at `https://huggingface.co/ljwztc/CLIP-Driven-Universal-Model/resolve/main/` (`README.md:50-51`) | - |
| Text embedding | CLIP ViT-B/32 text encoder, prompt "a computerized tomography of a [CLS]" (Sec. 3.2, App. C.2) | `pretrained_weights/txt_encoding.pth`, generated by `pretrained_weights/clip_embedding.py:17-26` | - |
| Optimiser | AdamW (Sec. 4) | AdamW (`train.py:147`) | - |
| LR | 4e-4 (Sec. 4) | 1e-4 (`train.py:226`) | **LR** |
| Weight decay | 1e-5 | 1e-5 (`train.py:227`) | - |
| Schedule | warm-up cosine, 50 epochs warm-up | warm-up 100 epochs (`train.py:149,225`) | **warm-up** |
| Epochs | not stated | 2000 (`train.py:223`) | - |
| Batch size | 6 per GPU, 4 GPUs with DDP; "trained on eight RTX A5000" (Sec. 4) | batch 1 (`train.py:237`) x `num_samples` 2 (`train.py:249`); README: 8 GPUs, `--num_samples 4` (`README.md:139`) | **batch size and GPU count** |
| Patch | 96x96x96 | 96^3 (`train.py:246-248`) | - |
| Spacing | 1.5 mm isotropic (App. C.1) | 1.5 (`train.py:243-245`; hard-coded again in `label_transfer.py:264-267`) | - |
| HU | [-175, 250] -> [0, 1] (App. C.1) | same (`train.py:239-242`) | - |
| Loss | BCE with masked back-propagation (Sec. 3.2) | sigmoid Dice + BCE, summed over the classes annotated for each dataset (`train.py:45-47,141-142`; `utils/loss.py:42-105`) | Dice term not in the paper text; Dice code appears broken (0.1 item 3) |
| Augmentation | foreground crop, random 96^3 crop, rot90 p=0.1, intensity shift 0.1 p=0.2, no mirroring (App. C.1) | same, plus `RandZoomd` p=0.3 for MSD datasets only (`dataset/dataloader.py:245-277,179-187`) | zoom not in paper |
| Pos:neg sampling | "predefined ratio" | pos 2 : neg 1 (`dataloader.py:248-257`); class-ratio crop 1:1:5 for LiTS and three MSD tasks (`:258-267,200-208`) | - |
| Dataset balancing | - | `--uniform_sample` cycles over dataset keys (`dataloader.py:57-124`) | - |
| Inference | not stated | sliding window 96^3, overlap 0.5, Gaussian, sigmoid, threshold 0.5 per class (`test.py:43-47`; `utils/utils.py:114-147,594-606`) | - |
| Post-processing | not stated | largest component for most organs; liver and kidney tumours restricted to their organ; **pancreas tumour (index 28) is left untouched** (`utils/utils.py:180-312`) | - |
| Model selection | best validation metric per fold, 5-fold CV (Sec. 4) | `validation.py` over saved epochs (`README.md:145`) | - |

**(b) Pre-training:** not applicable; the backbone initialisations above are third-party self-supervised weights.

### 3.3 Documented commands and data layout

[code, `README.md:89-151`]

```bash
pip install torch==1.11.0+cu113 torchvision==0.12.0+cu113 torchaudio==0.11.0 --extra-index-url https://download.pytorch.org/whl/cu113
pip install 'monai[all]'
pip install -r requirements.txt
cd pretrained_weights/
wget https://github.com/Project-MONAI/MONAI-extra-test-data/releases/download/0.8.1/swin_unetr.base_5000ep_f48_lr2e-4_pretrained.pt
cd ..
python -W ignore label_transfer.py     # after editing ORGAN_DATASET_DIR and NUM_WORKER
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python -W ignore -m torch.distributed.launch --nproc_per_node=8 --master_port=1234 \
  train.py --dist True --data_root_path DATA_DIR --num_workers 12 --num_samples 4 --cache_dataset --cache_rate 0.6 --uniform_sample
CUDA_VISIBLE_DEVICES=0 python -W ignore validation.py --data_root_path DATA_DIR --start_epoch 10 --end_epoch 40 --epoch_interval 10 --cache_dataset --cache_rate 0.6
CUDA_VISIBLE_DEVICES=0 python -W ignore test.py --resume ./out/epoch_61.pth --data_root_path DATA_DIR --store_result --cache_dataset --cache_rate 0.6
```

Data layout [code]:

- List files `dataset/dataset_list/<name>_{train,val,test}.txt`; each line is `<image path> <label path>` relative to `--data_root_path`, e.g. `01_Multi-Atlas_Labeling/img/img0001.nii.gz  01_Multi-Atlas_Labeling/label/label0001.nii.gz` (`dataloader.py:313-319`).
- The dataset key is the first two characters of the label path, parsed as an integer (`utils/utils.py:705-713`; `utils/loss.py:51-61,87-97`). The dataset folder must therefore start with a two-digit number.
- Label: one integer label map per case in the dataset's own numbering. `label_transfer.py` maps it to the template (`TEMPLATE`, `:58-76`), resamples to 1.5 mm and writes a multi-channel binary `post_label` to `<path with 'label' replaced by 'post_label'>.h5` (`:257-300`; read at `dataloader.py:173-176,318`). Classes not annotated in a dataset are stored as -1 cast to uint8 (`label_transfer.py:236-241,295`).
- Convention for tumours: tumour voxels also count as the organ in the organ channel (`label_transfer.py:129-136,243-247`; `documents/common_code_questions.md`, "noisy label").

### 3.4 Adaptation plan for PanTS

Documented extension route: `README.md:128-132` and `documents/common_code_questions.md` ("How to train new dataset with new organ?").

1. **Folder and key.** Place the data as `16_PanTS/img/<case>.nii.gz` and `16_PanTS/label/<case>.nii.gz` (keys `14` and `15` are taken, `utils/utils.py:52,59`). No change to `get_key` or the loss is then needed. File names must not contain the substring `label`, because the h5 path is built with `str.replace` (`dataloader.py:318`).
2. **Class table.** Two options:
   - *Append* (documented route): keep indices 1..32 and add 33.. for the PanTS structures missing from the template (common bile duct, pancreas head/body/tail, pancreatic duct, superior mesenteric artery, veins). Existing post-processing indices stay valid.
   - *Replace* (simpler output): set `NUM_CLASS = 28` and use the PanTS order, so channel k is PanTS id k+1. Then every index-based table and function below must be rewritten.
3. **Tables to edit in `utils/utils.py`:** `NUM_CLASS` (`:35`), `TEMPLATE['16']` listing all trained classes (`:39-60`), `ORGAN_NAME` (`:62-67`), `MERGE_MAPPING_v1['16']` and `MERGE_MAPPING_v2['16']` (`:70-112`), `THRESHOLD_DIC` with exactly `NUM_CLASS` entries because `threshold_organ` iterates it (`:114-147,594-606`), `TUMOR_SIZE` / `TUMOR_NUM` / `TUMOR_ORGAN` (`:149-177`), and the hard-coded indices in `organ_post_process` (`:188-311`).
4. **Tables to edit in `label_transfer.py`:** `ORGAN_DATASET_DIR`, `ORGAN_LIST`, `NUM_CLASS`, `TRANSFER_LIST = ['16']`, `TEMPLATE['16']` (`:51-76`). `TEMPLATE['16']` here is the list "PanTS id i -> template index" in PanTS id order. Add a `POST_TUMOR_DICT` entry if the lesion should also count as pancreas (`:78-83,159-162,244-247`).
5. **Partial labels are not needed.** PanTS is fully annotated, so one `TEMPLATE` key lists every class and the masked loss reduces to ordinary multi-label training [inferred].
6. **Nested structures.** The model is one-vs-all sigmoid, so channels may overlap. Following the repo's own convention, the `pancreas` channel should include the sub-parts, the duct and the lesion (ids 17-21 and 28). This is a labelling decision that changes the pancreas channel only [inferred].
7. **CLIP text embedding.** Edit `ORGAN_NAME` in `pretrained_weights/clip_embedding.py:7-13` (one natural-language name per channel, in channel order) and run it with the OpenAI `clip` package (`clip.load('ViT-B/32')`, `:17`). It writes `txt_encoding.pth` of shape [NUM_CLASS, 512] (`:20-26`); `train.py:129-131` loads it. Note that the shipped script spells one name "Arota" (`:8`), so the shipped embedding was presumably built with that spelling.
8. **Spacing.** Keep 1.5 mm: `label_transfer.py:266` is hard-coded and must equal `--space_x/y/z`, otherwise image and `post_label` grids differ.
9. **Dice loss fix.** Change `utils/loss.py:20-21` to `view(predict.shape[0], -1)` as in SuPreM (0.1 item 3).
10. **Run flags.** Add `--backbone swinunetr --pretrain ./pretrained_weights/swin_unetr.base_5000ep_f48_lr2e-4_pretrained.pt --dataset_list <PanTS list name>`. Do not pass `--batch_size` on the command line: it has no `type` and becomes a string (`train.py:237`). `--dist` is `type=bool`, so any non-empty value means true (`train.py:206`). Without `--uniform_sample`, `--datasetkey` is ignored.
11. **Disk.** 9,000 h5 files with 28+ channels at 1.5 mm, gzip level 9 [inferred: plan storage and conversion time].

### 3.5 What inference saves

- `test.py --store_result`: `np.savez_compressed` with `pred` = sigmoid x 255 as uint8 for all channels and `label`, **in the resampled, foreground-cropped space** (`test.py:68-72`).
- The same flag also writes hard single-channel NIfTI maps in the input geometry: `merge_label` paints channels into one map following `MERGE_MAPPING_v1/v2`, later tuples overwriting earlier ones (`utils/utils.py:684-702`), then `Invertd` (nearest) and `SaveImaged(resample=False)` (`utils/utils.py:609-650`; `test.py:74-82`).
- `pred_pseudo.py` writes one binary NIfTI per class in the input geometry (`utils/utils.py:652-681`).
- Hard 29-class map: define `MERGE_MAPPING_v1['16'] = [(channel, pants_id), ...]` ordered so that the lesion is painted last (organs, then pancreas, then sub-parts and duct, then lesion). The overlap priority is a rule added for PanTS, not something the authors specify [inferred]. Bypass or rewrite `organ_post_process` if the class order was replaced.

### 3.6 Default benchmark entry

Swin UNETR backbone with CLIP ViT-B/32 text embedding [paper App. C.2]. U-Net is the code default but a secondary result in the paper (Sec. 5: 76.73 vs 76.11 average DSC).

### 3.7 Environment

- Pins [code]: `monai==0.9.0`, `torch==1.11.0`, `h5py==3.6.0`, `SimpleITK==1.2.4` (`requirements.txt`); the README says Python 3.7 and installs `monai[all]` unpinned (`README.md:74-79`), which conflicts with the pin.
- `AddChanneld` in `dataset/dataloader.py:230,285,397` and `label_transfer.py:260`; positional `LoadImage` arguments (`dataloader.py:143`); same notes as 1.7.
- `--local_rank` with `torch.distributed.launch` (`train.py:208`), same note as 1.7.
- `SimpleITK==1.2.4` has no wheels for recent Python versions [memory, unverified].
- `ORGAN_NAME` is used but not imported in `train.py:92,100` (only reached by the unused in-training validation).

---

## 4. TransUNet

### 4.1 Which entry is faithful

- The PanTS table cites arXiv 2102.04306 and Beckschen/TransUNet (`PanTS/README.md:84`). That paper and repo are **2D**: R50-ViT-B/16 on 224x224 axial slices, with 3D volumes predicted slice by slice and stacked (2102.04306 Sec. 4.2; `TransUNet/utils.py:61-80`).
- 3D TransUNet (2310.07781) is built on nnU-Net with a ViT bottleneck and a query-based mask-classification decoder. It is a different model under a similar name.
- **Decision (2026-12-11): the benchmark uses 3D TransUNet** (section 4b, `models/transunet3d`), because PanTS is a 3D task. The text below was written before.
- Recommendation [inferred]: the row named "TransUNet" should be the 2D slice pipeline, because that is what the citation and repo define and it is how the paper itself evaluates 3D CT. If a 3D-native model is wanted, report 3D TransUNet as a separately named row. Which one the PanTS authors intended is not documented; the row is empty.

### 4.2 Hyper-parameters (2D TransUNet)

**(a) Training on the target dataset**

| Item | Paper (2102.04306 Sec. 4.2) | Code default | Disagreement |
|---|---|---|---|
| Backbone | R50-ViT-B/16 hybrid encoder + cascaded upsampler, 3 skip connections | `--vit_name R50-ViT-B_16`, `--n_skip 3` (`train.py:36-39`) | `test.py:35` defaults to `ViT-B_16` |
| Weights | ViT and ResNet-50 pre-trained on ImageNet | `../model/vit_checkpoint/imagenet21k/R50+ViT-B_16.npz` (`networks/vit_seg_configs.py:51`); URL `https://storage.googleapis.com/vit_models/imagenet21k/R50+ViT-B_16.npz` (`README.md:25`); README notes the official link appears expired and points to a Drive mirror (`README.md:30-32`) | - |
| Optimiser | SGD, lr 0.01, momentum 0.9, wd 1e-4 | same (`trainer.py:43`; `train.py:30`) | - |
| Schedule | not stated | poly decay, power 0.9, per iteration (`trainer.py:62-64`) | - |
| Iterations | 14k for Synapse (20k for ACDC) | 150 epochs x 93 iterations = 13,950 for 2,211 slices at batch 24 (`train.py:23-24`; `trainer.py:47`; `lists/lists_Synapse/train.txt`) | consistent |
| Batch size | 24 | 24 (`train.py:25`); README: reduce LR linearly with batch (`README.md:44`) | - |
| Input | 224x224, patch size 16 | 224 (`train.py:32`); slices resized with cubic (image) / nearest (label) interpolation (`datasets/dataset_synapse.py:39-42`) | - |
| Spacing | none (native slices) | none | - |
| HU / normalisation | not stated | clip [-125, 275], normalise each 3D volume to [0, 1] (`datasets/README.md:4`); no preprocessing script in the repo | - |
| Loss | not stated | 0.5 CE + 0.5 Dice, softmax (`trainer.py:56-58`; `utils.py:9-45`) | - |
| Augmentation | random rotation and flipping | rot90 + flip (p 0.5), else rotation within +/-20 degrees (p 0.25) (`dataset_synapse.py:11-38`) | - |
| Sampling | - | uniform over all slices | - |
| Inference | slice by slice, stacked | resize to 224, softmax, argmax, resize back with nearest (`utils.py:61-80`) | - |
| Post-processing | none | none | - |
| Seed | - | 1234, deterministic cuDNN (`train.py:28,34,46-56`) | - |

**(b) Pre-training:** ImageNet-21k ViT weights from Google; not reproduced here.

### 4.3 Documented commands and data layout

[code, `README.md:22-54`, `datasets/README.md`]

```bash
wget https://storage.googleapis.com/vit_models/imagenet21k/R50+ViT-B_16.npz   # place in ../model/vit_checkpoint/imagenet21k/
pip install -r requirements.txt        # python 3.7
CUDA_VISIBLE_DEVICES=0 python train.py --dataset Synapse --vit_name R50-ViT-B_16
python test.py --dataset Synapse --vit_name R50-ViT-B_16
```

- Training data: `../data/Synapse/train_npz/<case>_slice<NNN>.npz` with arrays `image` (2D, float, in [0, 1]) and `label` (2D integer map) (`datasets/dataset_synapse.py:60-64`).
- Test data: `../data/Synapse/test_vol_h5/<case>.npy.h5` with datasets `image` and `label` (3D) (`:66-69`).
- Lists: `lists/lists_Synapse/train.txt` (one slice name per line) and `test_vol.txt` (one case per line).
- Label encoding: single integer map, softmax over `num_classes` including background.

### 4.4 Adaptation plan for PanTS (2D)

1. **Dataset entry.** Add `'PanTS': {'root_path': ..., 'list_dir': './lists/lists_PanTS', 'num_classes': 29}` to `dataset_config` (`train.py:58-64`) and `'PanTS': trainer_synapse` to the trainer dict (`train.py:92`). `train.py:65` overwrites `--num_classes` from this table.
2. **Test entry.** Add the matching entry with `Dataset`, `volume_path`, `list_dir`, `num_classes: 29`, `z_spacing: 1` (`test.py:80-88`).
3. **Preprocessing script (missing from the repo).** From each 1 mm volume: clip to [-125, 275], min-max normalise the volume to [0, 1], write axial slices and the list files. [-125, 275] lies inside the PanTS clip range, so nothing is lost [inferred].
4. **Storage.** 9,000 volumes at 1 mm give several million slices. Reading slices from the volume files inside a modified `Synapse_dataset.__getitem__` (`datasets/dataset_synapse.py:59-64`) avoids writing them as `.npz`; this changes I/O only.
5. **Schedule.** See section 5.1: the paper's 14k iterations at batch 24 cover only a small fraction of one pass over PanTS, while 150 epochs over all slices is far beyond the original budget.
6. **Test invocation.** Pass `--vit_name R50-ViT-B_16 --max_epochs 150` so that the snapshot path matches (`test.py:28,35,101-104`); `test.py:120-121` falls back from `best_model.pth` to `epoch_149.pth`.
7. **Export.** `test_single_volume` saves float32 NIfTI with spacing `(1, 1, z_spacing)` and no origin or direction (`utils.py:92-101`). Change it to uint8 and copy the geometry of the source CT. Skip or replace the per-class HD95 (`utils.py:48-58,88-90`), which is slow for 28 classes on full volumes.
8. **TensorBoard image logging** indexes batch element 1 (`trainer.py:74-80`); batch size must stay at least 2.

### 4.5 What inference saves

Hard argmax label map only (`utils.py:74,99`), with `--is_savenii`. No probabilities. Resizing back to the slice size uses nearest interpolation, so the map is on the input grid once the geometry is copied.

### 4.6 Default benchmark entry

`R50-ViT-B_16`, 224x224, 3 skip connections, ImageNet-21k weights [paper Sec. 4.2 and Table 1].

### 4.7 Environment

- Pins [code]: `torch==1.4.0`, `torchvision==0.5.0`, Python 3.7 (`requirements.txt`, `README.md:40`).
- `from scipy.ndimage.interpolation import zoom` (`datasets/dataset_synapse.py:7`) uses a deprecated SciPy namespace [memory, unverified].
- Single GPU, no distributed launcher; `nn.DataParallel` when `--n_gpu > 1` (`trainer.py:38-39`).

---

## 4b. 3D-TransUNet audit (Beckschen/3D-TransUNet)

| Question | Answer |
|---|---|
| Framework | nnU-Net **v1**. It imports `nnunet.*` modules throughout (`train.py:24-25`; `nn_transunet/trainer/nnUNetTrainerV2_DDP.py:29-39`), uses the `nnUNetPlansv2.1` identifier (`nn_transunet/configuration.py:21-22`), `.model` checkpoints and the v1 environment variables (`scripts/train.sh:3-6`). The version is **not pinned**: `pip install nnunet` (`scripts/install.sh:13`) [code]. |
| Documentation | `README.md` points to three shell scripts; `doc/data.md` and `doc/usage.md` are empty [code]. |
| Training on a new CT dataset | (1) Convert to an nnU-Net v1 task (`TaskXXX_Name/imagesTr/<case>_0000.nii.gz`, `labelsTr/<case>.nii.gz`, `dataset.json`). (2) Run nnU-Net v1 planning and preprocessing (README: "See nnUNet for self-configuring data preprocessing"). (3) Write a YAML config with `task`, `model_params`, optional `crop_size`. (4) `bash scripts/train.sh <config>`, which launches 8 GPUs and fold 0 (`scripts/train.sh:14-18`). (5) `bash scripts/inference.sh <fold>` [code]. |
| Configs | `configs/{Synapse,Vessel,Brats}/{encoder_only,decoder_only,encoder_plus_decoder}.yaml`. No pancreas config, although the paper's Table I has a Pancreas column [code, paper]. |
| Pre-trained weights | Only when `is_vit_pretrain: True` (12-layer ViT): `./vit_checkpoint/imagenet21k/R50+ViT-B_16.npz`, relative to the working directory (`nn_transunet/networks/vit_configs.py:51`; `transunet3d_model.py:442-443`). Decoder-only configs need none. No trained 3D TransUNet checkpoint is linked in the repo [code]. |
| Many classes | Encoder-only: ordinary softmax head with `num_classes = plans + 1` (`nn_transunet/trainer/nnUNetTrainer.py:408`), so 29 classes work. Decoder variants: every config sets `num_queries: 20`; the paper requires at least one query per class (2310.07781 Sec. IV-D1) and the matching targets include background (`nnUNetTrainerV2_DDP.py:613-621`), so set `num_queries >= 29` (the constructor default is `num_classes`, `transunet3d_model.py:451`) [code, paper]. |
| Licence | Apache-2.0 |
| HEAD | `9f18182f5f7b26fc81e2f2d70fb5c40ee8a58908` |

**Hyper-parameters**

| Item | Paper (2310.07781 Sec. IV-B, Table I) | Code | Disagreement |
|---|---|---|---|
| Optimiser / LR | Synapse: SGD 8e-2; vessel, BraTS, pancreas: AdamW 3e-4 | Synapse 0.08 (`configs/Synapse/*.yaml`), others `3e-4` + `optim_name: adamw`; SGD momentum 0.99 Nesterov (`nnUNetTrainerV2_DDP.py:440-446`) | - |
| Weight decay | not stated | 3e-5 (`train.py:107`) | - |
| Schedule | cosine | `warmup_cosine`, 10 warm-up epochs (configs; `nnUNetTrainerV2_DDP.py:448-451`) | warm-up not in paper |
| Epochs | not stated | `max_num_epochs: 125  # used 8 cards as default`; 250 iterations per epoch (`network_trainer.py:131`) | - |
| Batch size | 2 on one RTX 8000 | plans batch size per GPU x 8 GPUs (`scripts/train.sh:16-17`; `nnUNetTrainer.py:372`; `nnUNetTrainerV2_DDP.py:213`); the `batch_size` key in the YAML is not read by the trainer | **1 GPU vs 8 GPUs** |
| Crop | Synapse 40x224x192, vessel 64x192x192, BraTS 128^3, pancreas 40x224x192 | from plans unless `crop_size` is set (`train.py:202-204`); vessel and BraTS configs set it | Synapse crop comes from plans |
| Normalisation | nnU-Net | nnU-Net CT scheme from plans; inference re-implements clip to 0.5/99.5 percentiles and z-score (`inference.py:158-162,294-300`) | - |
| Loss | encoder-only: CE + Dice; decoder: Hungarian loss with weights 0.7 (mask) and 0.3 (class) | 0.2 class + 0.5 mask BCE + 0.5 mask Dice (`transunet3d_model.py:943`; `nnUNetTrainerV2_DDP.py:627`) | **loss weights** |
| Queries / decoder layers | 20 queries, 3 coarse-to-fine stages | `num_queries: 20`, `max_dec_layers: 3` | - |
| Augmentation | nnU-Net default | nnU-Net v1 generators | - |
| Foreground oversampling | - | 0.33 (`nnUNetTrainer.py:165`) | - |
| Inference | sliding window + argmax | own implementation: step 0.7 of the patch, Gaussian weighting, no mirroring, prefers `model_best.model` (`inference.py:114-122,302,312-375`) | - |
| Recommended variant | encoder-only for multi-organ, decoder-only for small tumours; encoder+decoder gives no further gain (Sec. IV-C); pancreatic tumour table favours decoder-only (Table VII) | - | - |

**Traps found in the code**

- Behaviour switches on substrings of the task name, plans path or config path: `'500'`, `'500Region'`, `'001'`, `'002'`, `'004'`, `'005'` (`train.py:192-197`; `inference.py:129-142,302,343,379,478,682`). A PanTS task id, and every directory in the preprocessed path, must avoid these strings.
- `resolution_index = 1` is assumed (`train.py:190,202`; `inference.py:128,144`), so the plans must contain two stages (low-res and full-res). Whether nnU-Net v1 plans two stages for PanTS was not checked.
- `--save_npz` stores Gaussian-weighted sums that are not normalised for non-BraTS tasks (`inference.py:346-350,379-380,475`); they are not probabilities.
- `train.py:109` declares `--local-rank` while `inference.py:54` declares `--local_rank`. The training script therefore needs a launcher that passes `--local-rank`, i.e. PyTorch 2.x [memory, unverified], while `scripts/install.sh:3` requests `pytorch-cuda=11.6`, which is tied to PyTorch 1.12/1.13 [memory, unverified].
- Environment is unpinned except `numpy==1.23` and Python 3.8 (`scripts/install.sh`); `fvcore` is imported (`nn_transunet/networks/d2util.py:9`), `detectron2` is installed but only referenced in comments.

**Inference output:** hard uint8 label map via SimpleITK with the source image geometry (`inference.py:654-661`), after trilinear interpolation of the score maps back to the raw size (`:633-638`). With softmax and 29 outputs, argmax indices are the PanTS ids.

---

## 5. Cross-cutting points

### 5.1 Schedule transfer (needs a decision)

| Model | Original unit | Original budget | Same epochs on 9,000 PanTS volumes |
|---|---|---|---|
| SuPreM (paper recipe) | epoch over volumes, 1 crop each | 200 epochs x up to 1,081 volumes | 1.8 M volume loads (about 8x) |
| SuPreM (pancreas recipe) | epoch over volumes, 2-4 crops each | 800-1000 epochs x 3,159 volumes | 7-9 M volume loads (about 3x) |
| Universal Model | epoch over volumes, 2-4 crops each | 2000 epochs x about 2,200 volumes | 18 M volume loads (about 4x) |
| TransUNet 2D | iterations over slices | 14k iterations x batch 24 (150 epochs of 2,211 slices) | 150 epochs over all slices is thousands of times the original budget |
| Models Genesis | early stopping | no fixed budget | - |

Options: keep the epoch count (faithful to the config value, cost grows with dataset size), or keep the number of optimiser steps (faithful to the compute budget, sees each case less often). For TransUNet only the second is feasible. Whichever rule is chosen should be applied to all models and stated in the benchmark description [inferred].

### 5.2 Label handling

- SuPreM, Models Genesis (via SuPreM code), TransUNet and 3D TransUNet encoder-only use softmax over 29 classes; the PanTS single-label map can be used as is and argmax gives PanTS ids directly.
- The Universal Model is multi-label sigmoid: it needs a multi-channel `post_label` and an explicit merge rule to return to a single-label map (section 3.5).

### 5.3 HU range versus the PanTS clip [-991, 500]

| Model | Window in the original recipe | Affected by the clip? |
|---|---|---|
| SuPreM | [-250, 250] or [-100, 200]; pre-training [-175, 250] | No [inferred] |
| Universal Model | [-175, 250] | No [inferred] |
| TransUNet 2D | [-125, 275] | No [inferred] |
| Models Genesis | [-1000, 1000] | Yes: values above 500 HU are saturated, lower bound differs by 9 HU |
| 3D TransUNet | percentiles from the data | Statistics are computed on the clipped data |

### 5.4 Environment summary

| Model | Pinned by the authors | Main blockers on PyTorch 2.x / recent MONAI |
|---|---|---|
| SuPreM | Python 3.8, torch 1.11.0+cu113, MONAI 0.9.0 | `AddChanneld`; positional `LoadImage`; `--local_rank`; `torch.load` default |
| Universal Model | Python 3.7, torch 1.11.0, MONAI 0.9.0, SimpleITK 1.2.4 | same as SuPreM; SimpleITK pin; Dice loss bug |
| Models Genesis | torch 1.3.1 (TF 1.14 / Keras 2.2.4 for Keras path) | PyTorch model file is plain `torch.nn`; Keras path unusable |
| TransUNet 2D | Python 3.7, torch 1.4.0 | deprecated SciPy import |
| 3D TransUNet | Python 3.8, numpy 1.23, everything else unpinned | launcher flag mismatch; unpinned nnU-Net v1 |

The compatibility statements marked [memory, unverified] were not tested; nothing was installed or run in this audit.

## 6. Not verified

- No model weights were downloaded, so checkpoint key names and head shapes are taken from the loading code only.
- No code was executed. The Universal Model Dice-loss failure (0.1 item 3) is from reading the source.
- The PanTS benchmark table gives no configuration for any of the four rows, so none of the plans above can be checked against the PanTS authors' own runs.
- The SuPreM paper does not state spacing, HU window or augmentation for fine-tuning; those values come from the code.
- The TransUNet paper does not state the loss, the LR schedule or the HU window; those values come from the code and `datasets/README.md`.
- Whether nnU-Net v1 produces a two-stage plan for PanTS (needed by 3D-TransUNet as written) was not checked.
