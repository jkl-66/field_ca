# SuPreM issue note (2026-12-13)

## What failed

Attempting to submit SuPreM with strict A100 + 32 CPU failed at submission time:

- partition: `gpua100`
- gres: `gpu:A100:1`
- cpus-per-task: `32`
- error: `Requested node configuration is not available`

This is a scheduler resource-shape mismatch, not a training-code crash.

## Current safe workaround

Use a simple fixed script with:

- partition: `gpu`
- gres: `gpu:1`
- cpus-per-task: `32`

Script location:

- `docs/experiment_report/slurm_fixed/suprem_train_fixed.sbatch`

## Data/cache settings used

- shared prepared data: `/groups/bodymaps/hjin37/repro_fieldca/pants_benchmark/3labels/cases15`
- dataset cache enabled: `--cache_dataset --cache_rate 0.3`
- dataloader memory settings: `--pin_memory --persistent_workers --prefetch_factor 2`

## Unetpp current path record (no resubmit)

Observed from running job metadata:

- job id: `8404681`
- sbatch path: `/groups/bodymaps/hjin37/repro_fieldca/models/unetpp/work/status/pants_unetpp_train.sbatch`
- stdout log: `/groups/bodymaps/hjin37/repro_fieldca/models/unetpp/work/logs/pants_unetpp_train_8404681.out`
- work dir: `/groups/bodymaps/hjin37/field_ca`
