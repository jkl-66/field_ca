# Left out of the repository, and why

The repo holds code and documentation only. Everything below exists in the legacy experiment tree and stays there
untouched (nothing was moved or deleted).

## Data and large files (never committed; `.gitignore`)
| item | why |
|---|---|
| CT / label NIfTI, `difftumor_candidate.npz`, `narrowed.npz`, `*.b2nd` caches | patient-derived data, GB-scale |
| model weights (`*.pth`, `*.pt`, `*.ckpt`): DiffTumor AE / diffusion / VGG, nnU-Net checkpoints, official PanTS model | licensed third-party assets, GB-scale; located through `configs/site.yaml` and verified by sha256 |
| PNG panels, QA images | derived views of patient data |
| large JSON outputs (LESION_CALIB, PRIOR_RAW, CUFF_TRAIN shards, ACCEPT/QA/EVAL results, MANIFEST.*) | outputs, reproducible with the code; referenced as `inputs.*` |
| `configs/site.yaml` | site paths, account names |

## Code not ported
| legacy code | why |
|---|---|
| `synth_v4` duct-obstruction generator (duct tube, duct render, v4 duct quotas) | not used by the C6 (synth_v8) run; its field-duct design is a separate open line of work. `fieldca.place.grow` raises an error for duct slots instead of silently running half of it |
| v3 QUOTA table, `compose_v3`, `calibrate`, `recompose_cases` of synth_v4/v5 | superseded by compose_v4 / the edge model in C6; never executed for C6 cases |
| `synth_v5` generator script (tiny / bright categories) | its calibration (`V5_CAL.json`) is an input; the categories are re-implemented as attenuation classes of the C7 generator (`fieldca.gen`) |
| `interface_viz` panels and meshes | visualisation only; `metrics()` / `contact_wall()` are ported (`fieldca.metrics.interface`) |
| `qa_v8.py`, `qa_extent_v8.py`, `synth_v8_psf.py`, PSF / edge calibration sweeps (`psf_cal.sh`, `edge_cal*.sh`, `fix_psf/`) | one-off calibration and inspection runs whose results are fixed in the C6 edge parameters (2.1 / -1.6 / 0.6 / +0.5) and `PSF_FIT_TRAIN.json`; the measuring operator itself is ported (`fieldca.calib.psf_fit`, `fieldca.qc.psf_measure`) |
| `scanner_noise_restore.py` | not called by synth_v8 (compose keeps the host high-pass) |
| `final_ca/legacy_reference` archive other than the pinned engine | only `field_ca_v3.py`, `support_categorical_v1.py` and the two calibration JSONs are used (sha256 pinned) |
| THICK_SIM, miss review, lung field generator, report/page builders | analyses, not part of the generator / fine-tune path |
| `finetune_sources_v3` (PanVasc 8-class fine-tune framework) | superseded by fine-tuning the official 28-class PanTS model (`fieldca.train.ft_official`); the 8-class recipe is kept under `fieldca/train/legacy/` for the regression of past arms only |
| `official_eval.py` comparison report (OFF vs BASEA / C6 / S7a / REF) | experiment-specific comparison; its per-model metric code is in `scripts/eval_contact.py` (`--labels28`) and `scripts/eval_patient.py` |
