# 2026-12-07 NIfTI Overwrite Conversion Report

## Purpose

This file records what was converted, where outputs were written, and what analysis was done, so the status is visible on GitHub.

## What was done

1. Vendored upstream preprocessing reference code under `tools/R-Super/`.
2. Added local conversion wrapper `tools/prepare_pants_nifti.py`.
3. Submitted Slurm conversion job to overwrite/rebuild `ct.nii.gz` from NPZ source.

## Slurm run evidence

- Job ID: `7962092`
- Accounting status:
  - `7962092|COMPLETED|0:0|01:07:23`
  - `7962092.batch|COMPLETED|0:0|01:07:23`
  - `7962092.extern|COMPLETED|0:0|01:07:23`
- Log file:
  - `/groups/bodymaps/hjin37/field_ca/work/logs/pants_nifti_rebuild_7962092.out`

## Output locations

- Train output root:
  - `/groups/bodymaps/hjin37/field_ca/work/fieldca_pants_nifti/ImageTr`
- Test output root:
  - `/groups/bodymaps/hjin37/field_ca/work/fieldca_pants_nifti/ImageTe`

Example generated files:

- `/groups/bodymaps/hjin37/field_ca/work/fieldca_pants_nifti/ImageTr/BDMAP_00000002/ct.nii.gz`
- `/groups/bodymaps/hjin37/field_ca/work/fieldca_pants_nifti/ImageTr/BDMAP_00000003/ct.nii.gz`
- `/groups/bodymaps/hjin37/field_ca/work/fieldca_pants_nifti/ImageTe/BDMAP_00000001/ct.nii.gz`
- `/groups/bodymaps/hjin37/field_ca/work/fieldca_pants_nifti/ImageTe/BDMAP_00000010/ct.nii.gz`

## Counts

- Expected from CSV manifests:
  - Train (`PanTS_train.csv`): `8999`
  - Test (`PanTS_test.csv`): `901`
  - Total expected: `9900`
- Converted outputs found:
  - `ImageTr` `ct.nii.gz`: `8327`
  - `ImageTe` `ct.nii.gz`: `899`
  - Total converted: `9226`
- Missing total: `674`

## Missing-case analysis

- Missing count in conversion log (`[missing]` lines): `674`
- Spot checks were run against NPZ source root:
  - Source NPZ root: `/groups/bodymaps/Data/AbdomenAtlas3.0MedformerNpz`
  - Representative missing IDs did not exist in source NPZ files.
- Conclusion:
  - The conversion itself completed successfully.
  - Remaining gaps are due to missing source NPZ inputs, not conversion runtime failure.

## Commands used for verification

```bash
# completion status
sacct -j 7962092 --format=JobID,State,ExitCode,Elapsed -P -n

# converted counts
find /groups/bodymaps/hjin37/field_ca/work/fieldca_pants_nifti/ImageTr -maxdepth 2 -name ct.nii.gz | wc -l
find /groups/bodymaps/hjin37/field_ca/work/fieldca_pants_nifti/ImageTe -maxdepth 2 -name ct.nii.gz | wc -l

# expected counts
python3 - <<'PY'
import csv
for p in ['/groups/bodymaps/Data/PanTS_train.csv','/groups/bodymaps/Data/PanTS_test.csv']:
    with open(p, newline='', encoding='utf-8-sig') as f:
        print(p, sum(1 for _ in csv.DictReader(f)))
PY

# missing lines from conversion log
grep -c '^\[missing\]' /groups/bodymaps/hjin37/field_ca/work/logs/pants_nifti_rebuild_7962092.out
```

## Files added for this work

- `tools/prepare_pants_nifti.py`
- `tools/R-Super/` (vendored reference preprocessing code)
- `docs/experiment_report/NIIGZ_CONVERSION_REPORT_2026-12-07.md`
