# 2026-12-06 2,000-Case Synthesis Experiment Report

## Working directory convention

- Canonical working root: `/groups/bodymaps/hjin37`
- Project repository: `/groups/bodymaps/hjin37/field_ca`
- Repro workspace used in this run: `/groups/bodymaps/hjin37/repro_fieldca`
- Do not use `/home/hjin37/CA` for this workflow.

## External confirmation items (for Claude)

Please confirm externally and return exact references (URL, commit, file path, line), so we can keep local runs token-light.

1. SuPreM official pancreas-tumor training recipe details at pinned commit `3e729951c6`:
	- expected preprocessing spacing and crop policy;
	- expected labels/class mapping for pancreas + lesion task;
	- default checkpoint naming and resume behavior.
2. Whether SuPreM `train.py` has known compatibility caveats with newer PyTorch/CUDA stacks (we are currently on torch `2.14.1+cu130`).
3. Whether the released checkpoint `supervised_suprem_swinunetr_2100.pth` requires strict key matching or any documented conversion when resumed/fine-tuned.
4. Recommended eval command/metric script from SuPreM authors for pancreas tumor task to ensure benchmark comparability.

## Core training data path note

- Core data-path document for training setup: `docs/experiment_report/CORE_DATA_README.md`

## Additional report (2026-12-07)

- NIfTI overwrite conversion summary: `docs/experiment_report/NIIGZ_CONVERSION_REPORT_2026-12-07.md`

## Additional report (2026-12-11)

- SuPreM reproduction worklog: `docs/experiment_report/SUPREM_REPRO_WORKLOG_2026-12-11.md`

## Additional report (2026-12-13)

- SuPreM issue note and current unetpp runtime path record: `docs/experiment_report/SUPREM_ERROR_2026-12-13.md`

## Fixed slurm scripts (minimal)

- Genesis train (shared prepared data + cache flags): `docs/experiment_report/slurm_fixed/genesis_train_fixed.sbatch`
- UNet++ preprocess (shared NIfTI -> nnUNet raw/preprocessed): `docs/experiment_report/slurm_fixed/unetpp_preprocess_fixed.sbatch`
- UNet++ train (fixed trainer/resources): `docs/experiment_report/slurm_fixed/unetpp_train_fixed.sbatch`
- SuPreM train (shared prepared data + cache flags): `docs/experiment_report/slurm_fixed/suprem_train_fixed.sbatch`
- UniSeg, in this order:
  1. setup on a login node (code, environment, released weights): `bash docs/experiment_report/slurm_fixed/uniseg_setup.sh`
  2. preprocess (shared NIfTI -> nnU-Net raw/preprocessed, plan of the released model): `sbatch docs/experiment_report/slurm_fixed/uniseg_preprocess_fixed.sbatch`
  3. train, after step 2 has finished: `sbatch docs/experiment_report/slurm_fixed/uniseg_train_fixed.sbatch`
  4. predict the 901 test cases and compute the metrics, after step 3: `sbatch docs/experiment_report/slurm_fixed/uniseg_eval_fixed.sbatch`

## Prepared Data Paths (for Claude handoff)

Use the following as the canonical prepared-data locations for the current UNet++ reproduction run.

### Shared cleaned NIfTI output (`pants_data`)

- Root: `/groups/bodymaps/hjin37/repro_fieldca/models/unetpp/work/nifti`
- Train cases: `/groups/bodymaps/hjin37/repro_fieldca/models/unetpp/work/nifti/Tr`
- Test cases: `/groups/bodymaps/hjin37/repro_fieldca/models/unetpp/work/nifti/Te`
- Train id list: `/groups/bodymaps/hjin37/repro_fieldca/models/unetpp/work/nifti/Tr_ids.txt`
- Test id list: `/groups/bodymaps/hjin37/repro_fieldca/models/unetpp/work/nifti/Te_ids.txt`
- Conversion summary: `/groups/bodymaps/hjin37/repro_fieldca/models/unetpp/work/nifti/SUMMARY.json`

### UNet++ model-specific preprocessing output

- Root: `/groups/bodymaps/hjin37/repro_fieldca/models/unetpp/work/3labels/unetpp`
- nnU-Net raw: `/groups/bodymaps/hjin37/repro_fieldca/models/unetpp/work/3labels/unetpp/raw`
- nnU-Net preprocessed: `/groups/bodymaps/hjin37/repro_fieldca/models/unetpp/work/3labels/unetpp/preprocessed`
- nnU-Net results/checkpoints: `/groups/bodymaps/hjin37/repro_fieldca/models/unetpp/work/3labels/unetpp/results`

### Runtime status/log paths

- Stage status files: `/groups/bodymaps/hjin37/repro_fieldca/models/unetpp/work/status`
- Slurm logs: `/groups/bodymaps/hjin37/repro_fieldca/models/unetpp/work/logs`

## Summary

The first Stage C 2,000-case launch did **not** produce any generated, rendered, QC-passed, or exported cases.

- Planned cases: `0`
- Grown cases: `0`
- Rendered cases: `0`
- QC-passed cases: `0`
- Export manifest: missing
- Final verdict: `FAIL - no case passed QC`

## Current status

The synthesis chain prep stage completed, but the plan contained zero slots. The grow and render stages therefore did not produce usable cases, and the finish/export stage failed.

The latest submit chain was:

- `fc_prep`: completed
- `fc_grow`: 64 tasks completed, with zero accepted masks in the status report
- `fc_render`: 16 tasks completed, but no rendered cases were reported
- `fc_finish`: failed

## Root cause 1: Host pool became empty

The host rebuild reported:

- metadata rows: `8999`
- tumour-free training metadata: `8073`
- labelled with CT and label: `0`
- image-only or missing: `8073`
- checked: `0`
- eligible hosts: `0`

This happened after NPZ restaging: the host generator could not find the staged `ImageTr/LabelTr` layout expected by the host checker.

## Root cause 2: NPZ label mapping was changed incorrectly

A manual 42-channel mapping was introduced in `fieldca/io/pants_npz.py` without a confirmed pancreatic-lesion channel index.

The earlier host pool had 7,510 checked tumour-free candidates, but 7,463 were marked `HAS_LESION_LABEL`, indicating likely incorrect lesion-channel/combined-label conversion. This must be corrected before synthesis resumes.

## Root cause 3: Cohort gate configuration is incomplete

The finish log also reported:

```text
COHORT GATE not computed: KeyError: 'inputs.eval_root missing in ... and no default'
```

The resolved site configuration therefore needs the evaluation input keys used by the cohort gate.

## Other resolved issues

- No login-node synthesis: current generation work is submitted through Slurm.
- Conda environment: `jkl` was created and contains NumPy, SciPy, nibabel, SimpleITK, PyTorch, torchvision, scikit-image, pandas, and nnUNetv2.
- Grow CPU allocation was increased to 16 CPUs per grow task.
- Repository CRLF/site-string tests were fixed to exclude generated `work/` and `runs/` output.
- Official PanTS weights and code remain external dependencies and must not be committed to Git.

## Required before rerun

1. Recover and verify the official AbdomenAtlas PanTS label-name channel order.
2. Correct NPZ-to-28-class conversion in `fieldca/io/pants_npz.py`.
3. Restage PanTS data through Slurm and verify tumour-free labels contain zero lesion voxels.
4. Rebuild `HOSTS.json` and require at least one eligible host.
5. Add `eval_root` and all cohort-gate inputs to the resolved site configuration.
6. Run a small pilot/array first, verify it passes host and QC, then rerun the 2,000-case plan.

## Commands/status

```bash
bash scripts/status.sh runs/gen2k
git status --short --branch
```

No `.nii.gz`, `.npz`, checkpoint, manifest, work directory, run directory, or credential was added to this report folder.
