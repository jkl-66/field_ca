# 2026-12-06 2,000-Case Synthesis Experiment Report

## Core training data path note

- Core data-path document for training setup: `docs/experiment_report/CORE_DATA_README.md`

## Additional report (2026-12-07)

- NIfTI overwrite conversion summary: `docs/experiment_report/NIIGZ_CONVERSION_REPORT_2026-12-07.md`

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
