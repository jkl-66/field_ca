# 2026-12-11 SuPreM Reproduction Worklog

## Scope

This log records only the reproduction workflow for SuPreM training.
It does not include synthetic generation tasks.

## Objective

- Use a new isolated folder to run SuPreM reproduction.
- Fetch/use official SuPreM code and official pretrained weight.
- Submit the Slurm training chain successfully.
- Keep all run artifacts in the new reproduction workspace.

## Workspace and paths used

- Working root: `/groups/bodymaps/hjin37`
- Source repo: `/groups/bodymaps/hjin37/field_ca`
- New reproduction workspace: `/groups/bodymaps/hjin37/repro_fieldca`
- Reproduction benchmark output root: `/groups/bodymaps/hjin37/repro_fieldca/pants_benchmark`
- Reproduction config override: `/groups/bodymaps/hjin37/repro_fieldca/pants_benchmark_config.sh`

## Actions completed

1. Confirmed benchmark reproduction entrypoint in `pants_benchmark/README.md` and `pants_benchmark/train/suprem.sh`.
2. Created isolated reproduction workspace under `/groups/bodymaps/hjin37/repro_fieldca`.
3. Created dedicated benchmark config override file to redirect output to the new workspace.
4. Confirmed official SuPreM source is present and pinned at commit `3e729951c6`.
5. Ran launcher with `PB_CONFIG` override and completed the four launch phases:
   - code check/fetch;
   - environment readiness checks;
   - pretrained weight fetch;
   - Slurm chain submission.
6. Verified queue state after submission.

## Issues encountered and handling

1. Network proxy blocked access to `pypi.nvidia.com` during one environment install path (`403 Forbidden`).
2. Home filesystem space pressure occurred while trying alternative package install paths.
3. Final run used the already-ready environment path recognized by the launcher and proceeded to successful job submission.

## Submitted jobs (reproduction chain)

- `pants_data`: `8401596`
- `pants_suprem_cases`: `8401598`
- `pants_suprem_train` chain: `8401600`, `8401601`, `8401602`, `8401603`, `8401604`

## Current observed status at submission check

- `pants_data` running.
- `pants_suprem_cases` pending on dependency.
- `pants_suprem_train` jobs pending on dependency.

## Latest status update (log check)

Checked from `/groups/bodymaps/hjin37/repro_fieldca/pants_benchmark/logs`:

1. `pants_data_8401596.out` ended with:
   - `CHECK FAILED: lesion channel (best match: liver_lesion). Nothing was converted.`
   - Therefore the SuPreM preprocessing dataset was not produced successfully.
2. `pants_suprem_train_8401604.out` reached `train.py` startup with pretrained SuPreM weights, then failed at dataloader transform initialization:
   - `OverflowError: Python integer 4294967296 out of bounds for uint32`
   - No final checkpoint was written.

Operational conclusion at this timestamp:

- Data preprocessing is not complete.
- Effective fine-tuning did not proceed.

## Monitoring commands

```bash
squeue -u $USER
ls -lt /groups/bodymaps/hjin37/repro_fieldca/pants_benchmark/logs | head
```

## Notes for external confirmation (Claude)

Please confirm with references (URL + commit + file path + line):

1. SuPreM pancreas-tumor official recipe details at commit `3e729951c6` (spacing, crops, labels, resume behavior).
2. Compatibility notes for SuPreM `train.py` with newer PyTorch/CUDA stacks.
3. Any strict/non-strict checkpoint loading requirements for `supervised_suprem_swinunetr_2100.pth`.
4. Officially recommended evaluation command/script for comparable pancreas tumor metrics.
