# field_ca — release v1 ("difftumor")

> **Status (2026-12-04): not yet verified end to end.** The pilot run of the full chain (generate, QC, fine-tune smoke,
> inference, evaluation) is still in progress. Expect fixes; this note is removed once the pilot passes.

Synthetic pancreatic lesions grown with a field cellular automaton (CA) in healthy PanTS CT. Every placement, size,
contact, attenuation and edge parameter comes from a TRAIN measurement, the literature, or physics. The labels are
written in the 28-class space of the official PanTS model, and the repo also holds the code that fine-tunes and
evaluates that model.

* `fieldca/field`: the field-CA engine (pinned `field_ca_v3`) and its label-field wrapper.
* `fieldca/place`, `fieldca/render`, `fieldca/qc`: the C6 generator (synth_v8 + edge model). It is kept byte-compatible,
  and `scripts/regress.py` proves it.
* `fieldca/calib`: TRAIN calibration. It covers encasement / narrowing priors, cuff descriptors, edge fits, lesion
  visibility signs, geometry targets and attenuation classes.
* `fieldca/gen`: the C7 generator, with geometry × attenuation categories, healthy official-TRAIN hosts, the 28-class
  labels, QC, gates and the organised dataset export.
* `fieldca/metrics`: contact-interface metrics and angle metrics (PanVasc), plus the patient-level scores.
* `fieldca/train`: fine-tuning of the official model (`ft_official`) and inference. `train/legacy` holds the earlier
  8-class PanVasc recipe.
* `scripts/`: the CLIs. `slurm/` holds the job drivers (headers come from the site config), `configs/` the site
  template and category quotas, and `docs/` the design, provenance, hosts and omissions.

## Release v1

This snapshot is the configuration pilot-tested as `pilot_v3p_img`, selected by the generator profile `v1`
(`fieldca/place/params.py`, site key `generator.profile`; the development state is profile `c` in the same code):

* image-level delta target, no-holes relabel (label = filled tumour extent), tiny cysts below 0.5 ml withheld;
* DiffTumor interior (third-party model, not shipped; see "DiffTumor" below);
* growth support of synth_v8: label-0 voxels at -160..0 HU within reach, in-gland HU fluid exclusion; no surface tension,
  no duct obstruction, no duct-aware placement, no extrapancreatic resistance;
* the label-fill QC is computed and reported but does not gate (it gates in profile `c`).

Known v1 limitations (measured in the pilots; addressed in the next version, not here):

* rough outlines on large masks (field-CA growth without surface tension);
* DiffTumor adds interior heterogeneity that TRAIN lesions of the same class do not show;
* no duct obstruction (no upstream duct dilatation);
* cyst edges are softer than TRAIN cyst edges;
* no lesion has a smooth interior (TRAIN has smooth ones).

## Run

Step-by-step instructions for a first run on a new cluster, including the 1000-epoch fine-tune and what to do when a
job stops: `docs/RUNBOOK.md`.

### Folder layout

One input root (`roots.data_root`) and one output directory per run:

```
<data_root>/
  PanTS/ImageTr/<case_id>/ct.nii.gz                  official PanTS TRAIN CT
  PanTS/LabelTr/<case_id>/combined_labels.nii.gz     official PanTS TRAIN labels (28 classes)
  PanTS/ImageTe/<case_id>/ct.nii.gz                  official PanTS TEST CT      (evaluation only; needed for --finetune)
  PanTS/LabelTe/<case_id>/combined_labels.nii.gz     official PanTS TEST labels  (evaluation only; needed for --finetune)
  PanTS/metadata.xlsx                                official PanTS metadata
  pants_official/model/                              plans.json, dataset.json, dataset_fingerprint.json, fold_all/checkpoint_final.pth   } fetched by
  pants_official/code/                               official PanTS nnU-Net fork (nnunetv2/custom_code)                                  } scripts/pants_official_fetch.py --fetch
  splits/TEST_SET.json  splits/NORMAL_ALL.json       copy from assets/splits/ (case ids only)
  difftumor/source/                                  DiffTumor @ ad45fb4e (17 files used)        } fetched by
  difftumor/weights/AutoencoderModel.ckpt                                                        } scripts/difftumor_fetch.py
  difftumor/assets/pancreas_noearly.pt                                                           } --fetch
  torch_cache/hub/checkpoints/vgg16-397923af.pth                                                 }
<run_dir>/                                           written by launch.sh (--out)
  PLAN.json  cases/S####/  rejected/  QC_CASES.json  COHORT_REPORT.json  COHORT_GATE.json
  dataset/   MANIFEST.json + images/labels (relative paths; the synthetic training set)
  ft/        nnUNet_raw  nnUNet_preprocessed  nnUNet_results  pred/<ARM>/PATIENT.json  COMPARE_FT_SYN_vs_FT_REAL.json
  _site/ _slurm/ _logs/ LAUNCH.json                  resolved manifests, job scripts, logs, submitted job ids
<work_root>/hosts/HOSTS.json                         healthy TRAIN hosts (built once, reused by every run)
```

PanTS TEST is never read by generation or calibration; only the evaluation stage reads it.

### Commands

```bash
cp configs/site.example.yaml configs/site.yaml        # fill in roots, python, slurm (never commit site.yaml)
python scripts/difftumor_fetch.py --fetch             # DiffTumor source + weights + VGG16 (once; verified by sha)
python scripts/pants_official_fetch.py --fetch        # official PanTS nnU-Net weights (0.8 GB) + its code fork (once; sha checked)

# preflight only (checklist; nothing submitted)
bash scripts/launch.sh --site configs/site.yaml --out RUN --pilot --finetune --dry-run
# pilot: 15 slots (configs/categories_pilot_v1.yaml)
bash scripts/launch.sh --site configs/site.yaml --out runs/pilot --pilot
# full generation (configs/categories_2k.yaml)
bash scripts/launch.sh --site configs/site.yaml --config configs/categories_2k.yaml --out runs/gen2k
# generation + fine-tune FT_REAL and FT_SYN + inference + evaluation
bash scripts/launch.sh --site configs/site.yaml --config configs/categories_2k.yaml --out runs/gen2k --finetune [--epochs N]
# fine-tune only, on an existing exported synthetic dataset
bash scripts/launch.sh --site configs/site.yaml --out runs/ft --finetune-only --synthetic runs/gen2k/dataset
# smoke of the fine-tune / inference / evaluation chain (4 real + 3 synthetic cases, 3 epochs x 7 iterations, 2 test + 1 normal case)
bash scripts/launch.sh --site configs/site.yaml --out runs/pilot --pilot --finetune --ft-smoke
# progress, per stage, with failures
bash scripts/status.sh runs/gen2k
```

* **Preflight** runs on the login node before anything is submitted and prints an OK / MISSING / BAD checklist with the
  expected location of every input and where to get it: the PanTS folders, the shipped calibration files (sha256 against
  `assets/calib/MANIFEST.json`), the DiffTumor files (Git blob sha1 / sha256, only when the DiffTumor interior is used),
  the official checkpoint sha256 and fork source (only with `--finetune`), the python modules. Any problem: exit code 1,
  no job submitted.
* **Chain** (Slurm, `afterok` dependencies): `fc_prep` (tests, hosts if missing, plan) → `fc_grow` (array) → `fc_render`
  (array; GPU for DiffTumor) → `fc_finish` (per-case QC, cohort report, export) → per arm `ft_data` (prepare +
  preprocess) → `ft_train` (from the official weights) → `ft_eval` (official-code inference on TEST + NORMAL, patient-level
  evaluation) → `ft_compare` (paired FT_SYN vs FT_REAL).
* **Resume**: `ft_train` continues from `checkpoint_latest.pth` (every 10 epochs) when it is re-submitted after a time
  limit. Re-running the same command submits only unfinished stages, and every job skips finished work (plan, grown
  or rejected slots, rendered cases, exported dataset, prepared / preprocessed / trained arms, evaluated arms).
* **Job budget**: launch refuses to submit when queued jobs + new jobs (array tasks counted) exceed `slurm.max_jobs`.
* **Cohort gate (v1)**: report only. `COHORT_REPORT.json` and the job log hold the placement table (slot, category,
  class, phase, host, volume, vessel states, QC result, failed checks) and the cohort comparison with TRAIN. The hard rules
  (no holes, label = image extent, image-level target, ...) are per case: a failing case is not exported. The stage fails
  only if no case passes QC.
* **Fine-tune**: FT_REAL (real PanTS TRAIN cases) and FT_SYN (the same + the exported synthetic cases) use the same recipe
  and seed (`configs/finetune.yaml`): official plans and trainer, initialised from the official checkpoint (sha256
  checked). Default **100 epochs x 250 iterations = 25,000 iterations (flagged: a choice, not derived from data)**, LR
  1e-3, synthetic share of draws 0.25. Evaluation: patient-level AUC, sensitivity at 90 % and 95 % specificity (threshold
  from the NORMAL scores), sensitivity, specificity, FP per normal; overall and per size stratum (tiny < 0.5 ml, small
  0.5-2 ml, large >= 2 ml); 1000-sample bootstrap 95 % CIs; paired bootstrap of FT_SYN - FT_REAL.
* **Site settings**: partition, account, QOS, GPU gres, array concurrency, job budget, time limits per stage, environment
  activation line and roots all come from the site yaml (`configs/site.example.yaml`, commented).

### Expected outputs and cost

COST_TABLE_PLACEHOLDER

## Calibration files

`assets/calib/*.json` are the TRAIN calibration results used by the generator, shipped so that a run needs only PanTS
and the models. `assets/calib/MANIFEST.json` lists each file's sha256 and the command that produced it; preflight checks
the sha256. `bash scripts/launch.sh --site ... --out RUN --calibrate` rebuilds, into `<work_root>/calib_rebuilt/`, every
file whose inputs are available and lists the others. Not reproducible from this repo alone:
`ATTENUATION_CALIB`, `GEOMETRY_TARGETS`, `LESION_TARGETS`, `PSF_TRAIN`, `CUFF_SUMMARY` and `HOST_PHASE` read intermediate
outputs of earlier pipelines (per-lesion `LESION_CALIB` rows, `PRIOR_RAW`, lesion-sign shards, cuff shards, the legacy
host manifest) that are not shipped; `LESION_CALIB` has no generating module in this repo. `EXTENT_TRAIN`, `ENCASE_PRIOR`
and `TRAIN_TARGETS` are produced by multi-step commands (see the manifest) that `--calibrate` does not chain.
`assets/splits/` holds the TEST / NORMAL case-id lists (no paths).

## DiffTumor

The DiffTumor interior uses the third-party DiffTumor model (CC BY-NC-ND 4.0). Its source and weights are not in this
repo. `scripts/difftumor_fetch.py --fetch` downloads the 17 source files used at the pinned commit
(raw.githubusercontent.com), `pancreas_noearly.pt` and `AutoencoderModel.ckpt` (Hugging Face, pinned revision) and the
torchvision VGG16 weights, and verifies each file (`fieldca/render/difftumor_manifest.py`). All four are downloaded as
published; none is built. Our own code is `fieldca/render/difftumor_assets.py` (asset checks, model crop preparation) and
the DiffTumor sampler of the render path (`fieldca/gen/render_c7.py`). Only the render stage with `--interior difftumor`
(profile v1 default) needs these files; preflight checks them only then.

## Stage CLIs

Each stage also runs on its own: `python scripts/generate.py {hosts,plan,grow,render,qc,gate,export,weights} ...`,
`python -m fieldca.train.ft_official {prepare,preprocess,train} ...`, `python -m fieldca.train.infer ...`,
`python scripts/eval_patient.py ...`, `python scripts/eval_compare.py ...` (see each `--help` / docstring).

## Site configuration
Every location is resolved from the site yaml (`--site`, or `$FIELDCA_SITE`, or `configs/site.yaml`): `roots.*`,
`inputs.*` (optional overrides; default locations under `roots.data_root`, calibration under `assets/calib/`),
`python`, `env_activate`, `generator.*`, `slurm.*`. No path, account or host name is stored in the repo, and
`tests/test_no_site_strings.py` checks this against the active site file.

## Requirements
Python 3.10, numpy, scipy, scikit-image, nibabel and PyYAML.

* The render stage also needs PyTorch and the frozen DiffTumor source and weights (`inputs.difftumor_*`, `inputs.torch_home`),
  plus DiffTumor's own dependencies (pytorch_lightning, monai, einops, einops_exts, rotary_embedding_torch, torchvision and
  the others its source imports; preflight imports the DiffTumor modules and names the first missing one). The launcher
  renders on a GPU. `scripts/generate.py render --device cpu` also works (much slower): the DiffTumor source calls `.cuda()`
  unconditionally (`ldm/ddpm/diffusion.py` on the autoencoder, `ldm/ddpm/ddim.py` on the schedule buffers), and our wrapper
  redirects those calls to the requested device without modifying the DiffTumor files (`fieldca.render.difftumor_assets`
  `build_on` / `buffers_on`). Same weights and seeds; the CPU random stream differs from CUDA, so CPU and GPU renders of
  the same case are not identical.
  `docs/ASSETS.md` lists every external file: what it is, where to download it, its sha256 and its licence.
* Fine-tuning and inference need nnunetv2, the official PanTS model folder (`inputs.official_model`) and its fork
  source (`inputs.official_code`).

## Regression (refactor proof)
`bash slurm/regress.sh` runs three checks:

* It re-renders three C6 final95 cases from their legacy grow/render outputs and compares them voxel by voxel.
* It re-runs the C6 QC chain (PSF, extent, vessel fat, ACCEPT T1–T6) on the 95 final cases.
* It recomputes the BASEA_notta contact metrics. The expected values are cw_recall 0.272 and tol 0.480.

## Documents
* `docs/DESIGN.md`: every design decision and its source, plus the C6 errors and their C7 fixes.
* `docs/PROVENANCE.md`: package file → legacy source and sha.
* `docs/HOSTS.md`: official metadata, split, host rule and ids.
* `docs/OMITTED.md`: what is not in the repo and why.
* `docs/ASSETS.md`: external weights and code (download source, pin, licence).
