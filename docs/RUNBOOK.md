# Runbook: synthesise, then fine-tune for 1000 epochs, in one chain

This file is written for an AI assistant (or a person) who has to run this repo on a Slurm cluster without prior
context. Follow the steps in order. Run every command from the repo root.

Status of the code: release v1. The chain has not yet been verified end to end by its authors; step 4 (pilot) exists to
find problems on your cluster before the long run.

## What the chain does

One command submits a chain of dependent Slurm jobs:

`fc_prep` (tests, healthy hosts, plan) → `fc_grow` (array, CPU) → `fc_render` (array, GPU) → `fc_finish` (per-case QC,
cohort report, dataset export) → for each arm `ft_data` (prepare and preprocess) → `ft_train` (fine-tune from the
official PanTS weights) → `ft_eval` (inference on the test set and the normal set, patient-level scores) → `ft_compare`
(FT_SYN against FT_REAL, paired).

Two arms are trained with the same recipe and seed: FT_REAL (real PanTS TRAIN only) and FT_SYN (real + synthetic).
A job starts only when the job before it succeeded; when one fails, the jobs after it are cancelled.

## Rules for the assistant

1. Do not edit code, QC thresholds, calibration files or configs other than `configs/site.yaml` to make a step pass.
   If a step fails, show the failing log lines and stop.
2. Never commit `configs/site.yaml`, data, images or checkpoints.
3. Do not delete a run directory. Re-running the same command resumes it.
4. Report numbers as they are printed. Do not summarise a failed step as passed.

## Step 1. Site file

```bash
cp configs/site.example.yaml configs/site.yaml
```

Edit `configs/site.yaml`:

| key | value |
|---|---|
| `roots.data_root` | folder that holds all inputs (layout in step 2) |
| `roots.work_root` | folder for shared outputs |
| `python` | interpreter of an environment with numpy, scipy, scikit-image, nibabel, pyyaml, torch and nnunetv2 |
| `env_activate` | optional line run first in every job, e.g. `module load cuda` |
| `slurm.account`, `slurm.qos` | your account and QOS (empty string if not used) |
| `slurm.partition_cpu`, `slurm.partition_gpu` | partition names (`sinfo` lists them) |
| `slurm.gpu_gres` | GPU request, e.g. `gpu:1` or `gpu:a100:1` |
| `slurm.max_jobs` | how many jobs you may have queued at once |
| `generator.grow_tasks`, `generator.render_tasks` | array sizes; launch refuses to submit when your queued jobs + grow_tasks + render_tasks + 9 exceed `slurm.max_jobs` |
| `slurm.resources.ft_train.time` | the longest wall time the GPU partition allows, e.g. `"72:00:00"` |

nnunetv2 should be the version of the official fork. The safest way is to install the fork itself after step 2:
`<python> -m pip install -e <data_root>/pants_official/code`.

## Step 2. Inputs

```bash
python scripts/pants_official_fetch.py --fetch     # official weights (0.8 GB) and code fork -> <data_root>/pants_official/
python scripts/difftumor_fetch.py --fetch          # DiffTumor source, weights, VGG16      -> <data_root>/difftumor/, torch_cache/
mkdir -p <data_root>/splits && cp assets/splits/*.json <data_root>/splits/
```

If huggingface.co is not reachable, set `export HF_ENDPOINT=<mirror url>` first, or download elsewhere, copy the files
to the same locations and run the scripts with `--check`.

The PanTS dataset must be placed by the user (it is not downloaded by this repo):

```
<data_root>/PanTS/ImageTr/<case_id>/ct.nii.gz
<data_root>/PanTS/LabelTr/<case_id>/combined_labels.nii.gz
<data_root>/PanTS/ImageTe/<case_id>/ct.nii.gz                (evaluation only)
<data_root>/PanTS/LabelTe/<case_id>/combined_labels.nii.gz   (evaluation only)
<data_root>/PanTS/metadata.xlsx
```

If the dataset lives elsewhere, do not move it: set the locations under `inputs:` in `configs/site.yaml`
(`pants_images`, `pants_labels`, `pants_metadata`, `pants_images_test`, `pants_labels_test`; see `fieldca/site.py` `DEFAULTS` for every key).

## Step 3. Preflight (submits nothing)

```bash
bash scripts/launch.sh --site configs/site.yaml --out runs/pilot --pilot --finetune --dry-run
```

Every check line must say `OK` (`INFO` lines only report counts) and the last line must be `PREFLIGHT PASSED`. A `MISSING`
or `BAD` line names the expected location and how to get the file. Fix and repeat.

## Step 4. Pilot (15 lesions, then a fine-tune smoke of 3 epochs x 7 iterations)

```bash
bash scripts/launch.sh --site configs/site.yaml --out runs/pilot --pilot --finetune --ft-smoke
bash scripts/status.sh runs/pilot          # repeat until every stage is done
```

Continue only when `status.sh` shows exported cases, both arms trained and evaluated, and no `LOGS WITH ERRORS`.
The smoke models are not meaningful; only the chain is tested. Read the measured seconds per iteration in the
`ft FT_REAL ...` line: 1000 epochs are 250,000 iterations per arm, so

    hours per arm ≈ 250000 × seconds_per_iteration / 3600   (plus validation, roughly 10 % more)

## Step 5. The real run: synthesis, then 1000 epochs

```bash
bash scripts/launch.sh --site configs/site.yaml --config configs/categories_2k.yaml --out runs/gen2k --finetune --epochs 1000
```

Use a new `--out` directory, not the pilot directory. Nothing else is needed: the fine-tune jobs wait for the synthesis
jobs through Slurm dependencies.

Monitor:

```bash
bash scripts/status.sh runs/gen2k
squeue -u $USER
tail -n 50 runs/gen2k/_logs/<job name>_<job id>.out              # array stages: <job name>_<array job id>_<task>.out
```

## Step 6. When something stops

* A job failed or hit its time limit: read the last lines of its log in `runs/gen2k/_logs/`, fix the cause if it is an
  environment problem (missing module, wrong partition, out of memory → raise `slurm.resources.<stage>.mem`), then run
  the **same launch command again**. Finished work is skipped.
* `ft_train` hit the wall-time limit: this is expected for 1000 epochs on clusters with short limits. Run the same
  launch command again. Training resumes from `checkpoint_latest.pth` (written every 10 epochs) and the log prints
  `RESUME from ... at epoch N of 1000`. Repeat until `status.sh` shows `trained yes` for both arms.
* `job budget: ... > slurm.max_jobs`: lower `generator.grow_tasks` / `generator.render_tasks` or wait for the queue.
* Per-case QC never blocks the chain: a case that fails a hard check is simply not exported. The cohort report is
  report-only in v1; `fc_finish` fails only if no case passed QC.
* `jobs of the previous launch of this run are still in the queue`: launch refuses to re-submit while any job of the
  previous launch of the same `--out` is pending or running (it would run twice). Wait, or `scancel` those jobs, then re-run.

## Step 7. Results

```
runs/gen2k/COHORT_REPORT.json                      synthetic cohort against TRAIN targets, per-case QC table
runs/gen2k/dataset/MANIFEST.json                   exported synthetic cases
runs/gen2k/ft/pred/FT_REAL/PATIENT.json            patient-level scores of the real-only arm
runs/gen2k/ft/pred/FT_SYN/PATIENT.json             patient-level scores of the real + synthetic arm
runs/gen2k/ft/COMPARE_FT_SYN_vs_FT_REAL.json       paired difference with bootstrap 95 % CIs, overall and per size stratum
```

Report `COMPARE_FT_SYN_vs_FT_REAL.json` in full, including the confidence intervals and the tiny / small / large strata.

## Only fine-tune (synthetic set already exported)

```bash
bash scripts/launch.sh --site configs/site.yaml --out runs/ft1000 --finetune-only --synthetic runs/gen2k/dataset --epochs 1000
```

## Notes on the 1000-epoch choice

`configs/finetune.yaml` defaults to 100 epochs at learning rate 1e-3 (one tenth of the official schedule and learning
rate). `--epochs 1000` keeps the learning rate at 1e-3 unless `lr` is changed in that file. Both values are choices, not
derived from data; state them when reporting results.
