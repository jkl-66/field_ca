# SuPreM issue note (2026-12-13)

## What failed

Attempting to submit SuPreM with strict A100 + 32 CPU failed at submission time:

- partition: `gpua100`
- gres: `gpu:A100:1`
- cpus-per-task: `32`
- error: `Requested node configuration is not available`

Separately, A100 job `8440027` reached Python but exited because SuPreM's parser rejected `--pin_memory` and `--persistent_workers`. Those flags were removed from the launcher. Genesis job `8408481` failed because its configured environment and working directory did not exist; the replacement uses the existing SuPreM environment and the Genesis model work directory.

## Current safe workaround

Use a simple fixed script with:

- partition: `gpua100`
- gres: `gpu:A100:1`
- cpus-per-task: `16`

Script location:

- `docs/experiment_report/slurm_fixed/suprem_train_fixed.sbatch`

## Data/cache settings used

- shared prepared data: `/groups/bodymaps/hjin37/repro_fieldca/pants_benchmark/3labels/cases15`
- dataset cache: `--cache_dataset --cache_rate 0.005`
- On a clean checkout, apply the tracked cache patch once from the repository root. The pinned loader otherwise ignores the cache flags. This patch is already applied on the cluster used for these jobs.

	```sh
	git -C pants_benchmark/third_party/SuPreM apply --unidiff-zero "$(pwd)/pants_benchmark/models/suprem/cache_dataset.patch"
	```

## Unetpp current path record (no resubmit)

Observed from running job metadata:

- job id: `8404681`
- sbatch path: `/groups/bodymaps/hjin37/repro_fieldca/models/unetpp/work/status/pants_unetpp_train.sbatch`
- stdout log: `/groups/bodymaps/hjin37/repro_fieldca/models/unetpp/work/logs/pants_unetpp_train_8404681.out`
- work dir: `/groups/bodymaps/hjin37/field_ca`
