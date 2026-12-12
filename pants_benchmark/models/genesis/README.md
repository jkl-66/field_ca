# Models Genesis on PanTS: how it is done

One command on a login node, nothing to edit:

```bash
cd /groups/bodymaps/hjin37/field_ca && git pull
bash pants_benchmark/train/genesis.sh
```

The script runs the steps below in order. Steps that are already done are skipped; running it again continues from the last checkpoint.

## What is trained

- **Network:** the 3D U-Net of Models Genesis.
- **Start:** the released weights `Genesis_Chest_CT.pt` (Hugging Face `MrGiovanni/ModelsGenesis`), then training on PanTS (fine-tuning).
- **Training code:** `third_party/SuPreM/target_applications/pancreas_tumor_detection/train.py`, not modified.
  The Models Genesis repository has weights but no PyTorch segmentation training. SuPreM comes from the same group, and its
  `--model_backbone unet` is the Models Genesis network.
- **Labels:** 0 background, 1 pancreas, 2 pancreatic lesion (`--num_class 3`).

## Steps

| # | Step | File | Runs as | Output |
|---|---|---|---|---|
| 1 | Fetch code (SuPreM, ModelsGenesis, pinned commits) | `setup/fetch_code.sh` | login node | `third_party/` |
| 2 | Environment | `models/genesis/env.sh` | login node | `$PB_WORK/envs/genesis` |
| 3 | Download and rename the weights | `models/genesis/weights.sh` | login node | `$PB_WORK/weights/Genesis_Chest_CT_for_suprem.pth` |
| 4 | Shared data preparation (skipped when `$PB_NIFTI/.done` exists) | `data/prepare.py` | job `pants_data` | `$PB_NIFTI/{Tr,Te}` |
| 5 | Preprocessing, shared with SuPreM | `models/genesis/preprocess.sh` -> `data/monai_cases.py suprem` | job `pants_suprem_cases` | `$PB_WORK/3labels/cases15/suprem` |
| 6 | Training | `models/genesis/train.sh` | job `pants_genesis_train` | `$PB_WORK/3labels/genesis/results/PanTS/` |

### Step 3: weights

`train.py` loads `checkpoint['net']` with keys named `module.backbone.*`. The released file has `state_dict` with keys `module.*`.
`weights.sh` writes the same tensors under the expected names. The output layer (`out_tr`) is left out, because it has another number
of classes; it starts from random values.

### Step 5: preprocessing (the same files as SuPreM)

`data/monai_cases.py suprem` reads the 9,000 training cases of `$PB_NIFTI/Tr` and writes, for each case:

```
$PB_WORK/3labels/cases15/suprem/<ID>/ct.nii.gz
$PB_WORK/3labels/cases15/suprem/<ID>/segmentations/{pancreas,pdac,cyst,pnet}.nii.gz
$PB_WORK/3labels/cases15/suprem_PanTS.txt
```

- Orientation RAS, spacing 1.5 mm (image linear, label nearest), done with MONAI. `train.py` does not resample, so this has to be done before.
- `pancreas` = pancreas including the lesion, `pdac` = the PanTS lesion. `cyst` and `pnet` are empty: the loader opens them, but PanTS
  does not tell tumour types apart.
- This is the layout the original loader reads. Intensity clipping and cropping are done by `train.py` itself during training.

The step is the same job as for SuPreM (`pants_suprem_cases`). It is skipped when `$PB_WORK/status/pants_suprem_cases.done` exists,
so **use the same output folder (`PB_WORK`) as the SuPreM run**; otherwise the 1.5 mm cases are written a second time (about a day on 32 CPUs).

### Step 6: training

```
python train.py --dist --local_rank 0 --model_backbone unet --pretrain Genesis_Chest_CT_for_suprem.pth --num_class 3
    --dataset_path cases15/suprem --data_txt_path cases15 --dataset_list suprem_PanTS
    --lr 1e-3 --batch_size 2 --num_samples 2 --a_min -1000 --a_max 1000 --roi_x 128 --roi_y 128 --roi_z 64 --max_epoch 200 --stage train
```

| Setting | Value | From |
|---|---|---|
| Intensity window | HU -1000 to 1000 | Models Genesis `pytorch/README.md` |
| Learning rate | 1e-3 (AdamW of `train.py`) | Models Genesis `pytorch/README.md` |
| Patch | 128 x 128 x 64 | Models Genesis `pytorch/README.md` |
| Batch | 2 cases x 2 crops | SuPreM `step1.train.singlegpu.sh` |
| Epochs | 200 | as `suprem` (800 in SuPreM's script; PanTS has 2.6 times as many cases per epoch) |
| GPU | one, 40 GB or more requested (`job.conf`) | |

- One job runs at most 72 hours. When it starts it queues one successor, which continues from the newest readable checkpoint
  (`--resume`) only if the job reaches the time limit.
- Final model: `$PB_WORK/3labels/genesis/results/PanTS/checkpoint_epoch_200.pth`.
- Logs: `$PB_WORK/logs/pants_genesis_train_<job>.out`. Markers: `$PB_WORK/status/pants_genesis_train.{done,failed}`.

## Not checked yet

- The training time and the GPU memory on Discovery are not measured (about a week is expected).
- Prediction and evaluation of the 901 test cases are not part of this script yet.
