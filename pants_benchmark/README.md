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
bash pants_benchmark/train/transunet.sh     # TransUNet
```

Each script is the complete training of that model: it fetches the original code at a pinned commit, builds the model's
environment, downloads its pre-trained weights, and submits the data conversion, the preprocessing and the training. The
scripts are independent and can be started in any order or all at once (one after the other in the same shell). What is
shared, the data conversion, is done once by whichever script comes first; the others wait for it.

- **Data**: `/groups/bodymaps/Data/AbdomenAtlas3.0MedformerNpz` with `PanTS_train.csv` and `PanTS_test.csv` in
  `/groups/bodymaps/Data`. Only cases of the training CSV are used for training. All paths are in [`config.sh`](config.sh).
- **Output**: `/groups/bodymaps/hjin37/pants_benchmark`.
- **Slurm**: partition, GPU type, account, QOS and time limit are found automatically (`configs/site.yaml` is used when it
  exists). Nothing runs on the login node except downloads and installation (10 to 20 minutes for the first model).
- **Running a script again is safe.** Finished steps are skipped and training continues from its last checkpoint. Training
  is submitted as a chain of jobs, so that it also survives the time limit of a single job.
- If the cluster limits the number of submitted jobs, the script waits and prints a message; leave it running (`tmux`).

```bash
squeue -u $USER                                                              # jobs: pants_data, pants_<model>_pre, pants_<model>_train
tail -f /groups/bodymaps/hjin37/pants_benchmark/logs/pants_nnunet_train_*.out
```

If a job fails, send the last 40 lines of its log; after a fix, run the same script again.

## Models

Every model keeps its original settings ([`docs/HYPERPARAMS.md`](docs/HYPERPARAMS.md), with the source of each value).

| Script | Network | Start | Optimiser | Length | Trained model (below the output folder) |
|---|---|---|---|---|---|
| `nnunet` | ResEnc-M U-Net, official PanTS recipe and plans | scratch | SGD 0.01 | 1000 x 250 | `nnunet/results/.../fold_all/checkpoint_final.pth` |
| `unetpp` | 3D UNet++ (nnU-Net v1) | scratch | SGD 0.01 | 1000 x 250 | `unetpp/results/.../all/model_final_checkpoint.model` |
| `mednext` | MedNeXt-L, kernel 3 | scratch | AdamW 1e-3 | 1000 x 250 | `mednext/results/.../all/model_final_checkpoint.model` |
| `lhunet` | LHU-Net, abdominal CT configuration | scratch | SGD 0.003 | 1000 x 250 | `lhunet/results/.../fold_all/checkpoint_final.pth` |
| `uniseg` | UniSeg | released 11-task model | SGD 0.01 | 100 x 250 | `uniseg/results/.../all/model_final_checkpoint.model` |
| `suprem` | Swin UNETR | released SuPreM weights | AdamW 1e-4 | 200 epochs | `suprem/results/best.pth`, `final.pth` |
| `genesis` | 3D U-Net | released Genesis Chest CT weights | Adam 1e-3 | early stopping, at most 200 epochs | `genesis/results/best.pth` |
| `universal` | Swin UNETR + CLIP text encoding | self-supervised Swin UNETR | AdamW 1e-4 | 2000 x 262 | `universal/results/best.pth`, `final.pth` |
| `transunet` | R50-ViT-B_16, 2D | ImageNet-21k | SGD 0.01 | 14,000 iterations | `transunet/results/final.pth` |

Run time and GPU memory, measured with these scripts on one A800 (80 GB) with 8 CPUs and six training cases. Only the first epochs
were run (SuPreM and Models Genesis: to the end), so this shows that the trainings run, not how accurate the models become.

| Model | Time | Full training, estimated | GPU requested |
|---|---|---|---|
| nnU-Net | 150 s per epoch | 42 h | 16 GB or more |
| UNet++ | 310 s per epoch | 86 h | 24 GB or more |
| MedNeXt | 245 s per epoch | 68 h | 24 GB or more |
| LHU-Net | 50 s per epoch | 14 h | 16 GB or more |
| UniSeg | 330 s per epoch | 9 h | 24 GB or more |
| SuPreM, Models Genesis | depends on the number of cases | several days at most | 24 GB, 40 GB or more |
| Universal Model | 180 to 310 s per epoch | 100 to 170 h | 40 GB or more |
| TransUNet | 0.3 s per iteration | 1.2 h | 16 GB or more |

MedFormer and R-Super already have official PanTS weights (Hugging Face `AbdomenAtlas/MedFormerPanTS`,
`AbdomenAtlas/R-SuperPanTSMerlin`).

Three places where "original" needed a decision:

1. **UNet++ loss.** At the pinned commit the repository applies the loss to the shallowest output only, while inference uses
   the deepest one. A gradient check confirms that the output used for prediction and the deepest encoder stage receive a
   gradient of exactly zero. `models/unetpp/nnUNetPlusPlusTrainerV2_DS.py` applies the loss to all outputs with equal
   weights, the deep supervision described in the paper. Nothing else is changed.
2. **TransUNet** is trained for the paper's 14,000 iterations. That was chosen for 18 CT scans; on PanTS the model sees only
   about 340,000 of several million slices and may be undertrained. Change `ITERATIONS` in `models/transunet/run.sh` for a
   longer run.
3. **Models Genesis** publishes weights but no segmentation training code. Optimiser, loss, intensity range and stopping rule
   are those of the paper, the patch size that of its README; crop sampling follows the SuPreM code.

## Preprocessing

`data/prepare.py` turns the npz cache into NIfTI once ([`docs/DATA.md`](docs/DATA.md)): HU are recovered exactly from the
z-scored images, the 42 mask channels become one label map with the official PanTS ids (lesion = 28), and the orientation is
written into the header. Before anything is converted it checks the lesion channel against the lesion counts of the CSV, organ
volumes and orientation. Afterwards every model applies its own original preprocessing (spacing, HU window, normalisation,
patches). `nifti/SUMMARY.json` in the output folder lists converted, missing and failed cases.

Disk space below the output folder, estimated: NIfTI 0.5 TB (shared); `nnunet`, `lhunet` 0.55 TB each; `unetpp`, `mednext`,
`uniseg` 0.7 TB each (plus 0.6 TB while preprocessing); `suprem`, `genesis`, `universal` 0.4 TB together; `transunet` 0.1 TB.

## Evaluation

`eval/pants_eval.py` computes P-Sen, T-Sen, Spe, AUC and DSC from predicted label maps ([`docs/METRICS.md`](docs/METRICS.md)).
It reproduces the published numbers of the official nnU-Net model (82.1 / 77.5 / 90.0 / 0.911 / 51.1 against 82.1 / 78.2 /
90.1 / 0.912 / 51.9 on its model card).

## Folder

```
config.sh       the bodymaps paths              data/          npz cache -> NIfTI, nnU-Net dataset folders
train/          one script per model            models/<m>/    env.sh, weights.sh, run.sh (preprocess, train), job.conf, our files
lib/            launcher, Slurm, environments   third_party/   original repositories (git submodules, not edited)
eval/           evaluation script               docs/          data format, hyper-parameters, metric definitions
```
