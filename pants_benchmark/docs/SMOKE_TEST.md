# What has been run, and what has not (2026-12-11)

Two test beds, both with the same 12 official PanTS cases (6 training, 6 test, half with a lesion) turned into an npz
cache by R-Super's own scripts and the 42-name label list:

- **A. Development cluster (Slurm, 80 GB GPUs).** Existing environments: Python 3.10.20, torch 2.5.1 (cu118), numpy 1.26.4,
  nnunetv2 2.8.1 with the official `custom_code` on `nnUNet_extTrainer`, batchgenerators 0.25.1 / 0.21.
- **B. A workstation without Slurm (fresh clone of the pushed repository).** Conda installed from scratch, environments
  built by `envs/*.sh`, job scripts executed in order by a stand-in for `sbatch` (`PB_SBATCH`). Its GPUs could not be
  used: the NVIDIA driver there is too old for the pinned PyTorch.

## Passed

| Stage | Where | Result |
|---|---|---|
| `setup/fetch_code.sh` from a fresh clone | B | repositories checked out at the pinned commits |
| `envs/base.sh`, `nnunet.sh`, `unetpp.sh`, `mednext.sh` on a fresh conda | B | all four exit 0; `pb.py check` finds them at the default place. Two gaps found there and fixed in the scripts: torchvision is now installed from the same index as PyTorch, and the MedNeXt environment now also installs stock `nnunet` 1.7.0 (MedNeXt's preprocessing imports `nnunet.preprocessing`) |
| `pb.py check`, `pb.py submit` with `--after`, `--afterany`, `--array` | A, B | job chains submitted and executed in order |
| `run/00_data.sh`: inspect, convert (array), summary | A, B | inspection PASS including `orientation_is_RAI` on real anatomy (liver at higher x than spleen, lungs at lower z than kidneys in every case); 12 of 12 converted; written NIfTI has axis codes R, A, I |
| Restored HU and label maps against R-Super's intermediate NIfTI | A | identical arrays in 12 of 12 cases |
| `run/05_smoke.sh` driver: chains for three models, v1 preprocessing ordered | A, B | as designed |
| nnU-Net `raw`, `preprocess` (official plans) | A, B | pass |
| nnU-Net `train` (2 epochs x 10 iterations, official trainer, torch.compile on) | A | trains, writes `checkpoint_final.pth`. The first run then aborted at interpreter exit; `train_no_val.py` now leaves with `os._exit(0)` once the final checkpoint exists (that fix has not yet been re-run on a GPU) |
| nnU-Net `predict` + `eval` on the smoke checkpoint | A (CPU, `PB_DEVICE=cpu`, 30 min) | 6 of 6 test predictions written on the input grid; `metrics.json` status OK (3 positive, 3 negative; the values mean nothing after 20 training iterations) |
| UNet++ `raw`, `preprocess` | A, B | pass; plans: two stages, full-resolution patch 112 x 112 x 160, batch 2 |
| UNet++ `train` start-up with `nnUNetPlusPlusTrainerV2_DS` | B | trainer built, compressed data loaded, network on the GPU, first forward pass started (then the driver problem of that machine) |
| MedNeXt `raw`, `preprocess` (1 mm planner) | A, B | pass (on B only after adding stock `nnunet`, see above) |
| MedNeXt `train` start-up (`nnUNetTrainerV2_MedNeXt_S_kernel3`, patch 128³) | B | trainer built, data loaded, forward pass done, failure inside the loss computation (driver / memory of that machine) |
| `eval/pants_eval.py` | A | self-test; official nnU-Net predictions for 901 cases (see `METRICS.md`) |
| `tests/test_data.py` | A, B, Windows | all pass |

Errors found by these runs and fixed: the UNet++ fork's `get_default_configuration` returns seven values; the exit
abort of the nnU-Net training process; the two environment gaps above.

## Still open

| Stage | State | Risk |
|---|---|---|
| A complete training loop (backward pass, checkpoint, clean exit) of UNet++ and MedNeXt | not yet seen to finish anywhere. Smoke jobs are queued on cluster A behind other users | a script error would show in the first minutes of `run/05_smoke.sh` |
| `predict` and `eval` of UNet++ and MedNeXt | depend on the above | same |
| nnU-Net `predict` on a GPU | only run on CPU | low: same command, other device |
| UNet++ loss finding (README section 7.2) | from reading the code; no gradient check | a decision for the PI either way |
| GPU memory of UNet++ and MedNeXt with 29 output classes | not measured. The loss alone holds several tensors of batch x 29 x patch voxels | plan for 40 GB or more per training job; MedNeXt-L kernel 3 is reported at 17 GB with few classes |
| MedNeXt `train_k5` (UpKern) | depends on a finished kernel-3 model | untested |
| Anything on the full dataset | out of scope | disk and time figures in the README are extrapolations from 6 cases |

So on the target cluster `run/05_smoke.sh` is still the first complete test of the v1 models. Run it before
`run/20_launch_all.sh`, and send back the last 40 lines of any failing log.

Smoke options for small or old machines (never for benchmark numbers): `PB_SMOKE_BATCH=1`, `PB_DEVICE=cpu` (nnU-Net
prediction), `nnUNet_compile=false`.

Measurements used for the estimates in the README (6 training cases, 26.3 M voxels per case on average): NIfTI 164 MB,
nnU-Net v2 preprocessed 184 MB, nnU-Net v1 cropped 202 MB, nnU-Net v1 preprocessed 154 MB (low-res stage) + 227 MB
(full-res stage). Environments: 0.7 GB (`base`), 8 GB (`nnunet`), 6 GB each (`unetpp`, `mednext`).
