# DESIGN: every parameter and its source

This file is the design record of the C7 generator (`fieldca/gen`), its TRAIN calibration (`fieldca/calib`) and the
fine-tuning code (`fieldca/train`). The rule is "nothing without a prior". Every parameter is one of:

| Source tag | Meaning |
|---|---|
| **TRAIN** | measured on the official PanTS TRAIN split (PanTS_00000001-00009000) with the operator named in the row |
| **PHYS** | physics or anatomy (named) |
| **LIT** | literature or the official model / dataset definition |
| **C6** | inherited from the C6 generator (synth_v8 + edge model), whose own source is given; kept byte-compatible (regression) |
| **CHOICE** | a design choice without a measured prior. Every CHOICE row is also in "Flagged items" at the end |

TEST cases (9001-9901) are never read by any calibration (`pants_metadata.is_test`). The numbers below are from the
calibration run of 2026-12-03 on this site (`ATTENUATION_CALIB.txt`, `GEOMETRY_TARGETS_v2.txt` in the work root);
re-running `slurm/calibrate.sh` regenerates them.

## 1. C6 errors: where each comes from in the code, and the C7 fix

The C6 cohort descriptors are those of `fieldca.calib.cuff_summary` (cohort SYN_C6 vs TRAIN, same code on both).

| # | C6 error (C6 vs TRAIN) | Origin in the C6 code | C7 fix (code) | C7 target (TRAIN) |
|---|---|---|---|---|
| E1 | contact prevalence 100 % vs ~53-63 % | `fieldca/place/params.py` `QUOTA_V8` contains only `kind='touch'` categories (CA/SMA/vein x abut/encase); `plan.make_plan` therefore never plans a non-contact lesion, and `grow.accept` requires the target vessel to touch | `configs/categories_*.yaml` adds `none_*` geometries (legacy `kind 'small'`: seed >= r + 1.5 mm from every vessel, accept rejects any touch); `gen.plan_c7` + compensating weights restore the TRAIN share | any contact (E_max tau 2 mm > 0) 553/872 = 0.634 [0.602, 0.665] (GEOMETRY_TARGETS any_contact); shell-contact share 460/868 (CUFF_SUMMARY) |
| E2 | attached cuff >= 5 mm 33 % vs 6 % | (a) `QUOTA_V8` draws every volume log-uniform in 5-35 ml (`vr=(5, 35)`), far above the TRAIN contact-cell medians (abut_SMA 4.8 ml, abut_veins 5.6 ml); a large mass that must touch a vessel (seed 0.8-1.3 r_eq from it, `grow.seed_candidates`) has room to extend along it. (b) `grow.accept` has no cuff descriptor at all | (a) size drawn from the TRAIN volume quantiles of the geometry cell (`plan_c7`, GEOMETRY_TARGETS size); (b) `gen.grow_c7.cuff_gate` runs `calib.cuff_analysis.analyse` (the TRAIN code) on the written label and rejects attached cuff >= 5 mm unless the slot drew the TRAIN per-vessel rate (`allow_att_cuff`) | att >= 5 mm: CA 0.050, SMA 0.017, veins 0.050 |
| E3 | SMA detached cuffs 67 % vs 8.6 % | arterial slots get relaxed shape gates (`MIN_SPH_ARTERY_ENCASE 0.40`, `MAX_OUTSIDE_ARTERY_ENCASE 0.35`, `MAX_FAT_FRAC_ARTERY_ENCASE 0.25`): the mass may wrap the SMA inside its fat sheath, and the thin sleeve separated from the main mass is a detached cuff. Nothing measured it | same `cuff_gate`: detached cuff >= 5 mm rejected unless `allow_det_cuff` (TRAIN rate) | det >= 5 mm: CA 0.020, SMA 0.086, veins 0.028 |
| E4 | vein contact length 31 vs 11 mm | the 5-35 ml volumes of E2 plus `VEIN_ABUT_SEED (0.9, 1.3)` and 30 vein-encase slots; `accept` has no contact-length limit | `cuff_gate`: target-vessel `contact_len` (same code) <= TRAIN q90 of that vessel (`max_contact_len_mm`); TRAIN cell volumes | contact_len median: CA 12.4, SMA 9.1, veins 11.4 mm |
| E5 | SMA shell too dark (shell c 0.41 vs 0.01) | `fieldca/render/edge.py` `compose_edge`: lesion occupancy o is a function of the distance to the lesion mask only, so lesion voxels on a vessel wall are treated as lesion edge voxels and keep 10-30 % of the host value there (perivascular fat) | `gen.render_c7.compose_c7`: inside-distance measured to the boundary of lesion U vessel (the vessel wall is not a lesion boundary), vessels byte-identical, vessel blur into the lesion restored with the host's own PSF (aorta-fat fit) | shell c: CA -0.30, SMA 0.01, veins -0.05 (CUFF_SUMMARY TRAIN) |
| E6 | CA r_contact/r_far 0.87 vs 1.04 | `fieldca/place/grow.py` `narrow_vessel`: per contact run one draw u from the per-STATION ratio quantiles of ENCASE_PRIOR and `r_ = min(interp(u), 1.0)`: ratios > 1 are clipped (one-sided bias), and the per-station distribution is much wider than the per-pair medians | narrowing only for a grade whose TRAIN per-PAIR median CI lies below 1 with >= 10 pairs (`geometry_targets.MIN_PAIRS`); none qualifies (section 6), so host vessel geometry is kept unchanged; r_contact/r_far stays a gate descriptor per vessel x grade (`qc_c7.cohort_gate`) | see section 6 |
| E7 | no iso / hyper / cyst lesions; contrast-phase hosts only | `params.TIERS = [(10, 25), (25, 60)]` (hypo only, no iso tier); `plan.make_plan` keeps hosts with aorta >= `MIN_AORTA 100` HU (contrast phases only) | attenuation classes per phase from TRAIN (section 4); phase-first plan (section 5) | section 4 |

## 2. Data, split, hosts

| Parameter | Value | Source | Code |
|---|---|---|---|
| metadata | official PanTS `metadata.xlsx` (9901 rows), columns case id, `tumor?`, `ct phase` | LIT (dataset release) | `io.pants_metadata.load` (stdlib xlsx reader) |
| TRAIN / TEST split | TRAIN PanTS_00000001-00009000, TEST 00009001-00009901 | LIT (official split) | `pants_metadata.is_test` |
| host rule | TRAIN, `tumor? == 0`, labelled (`combined_labels.nii.gz` present), no voxel of label 28, gland 17-20 + aorta 3 + CA 5 + SMA 26 + veins 27 present, CT/label same grid | CHOICE of minimum anatomy needed by the contact categories (every category needs these structures) | `gen.hosts.describe` |
| host fat rule | pancreas fat fraction (< -20 HU) <= 0.15 | C6 (`MAX_HOST_FAT`, m2 test: 'fat' was 86 % of failed attempts) | `plan_c7`, `grow_c7` |
| case id | `SYN_<category>-<subcategory>_<PanTS id>_<k>` | user instruction | `gen.layout` |
| host cap | a host is first choice for at most ceil(2 N / N_hosts) slots | CHOICE (balance; flagged) | `plan_c7` (`host_cap_factor`) |
| labels | official 28-class map of the host with lesion = 28; region conversion round trip with the official `dataset.json` (pancreas region = 17,18,19,20,21,28) | LIT (official model) | `gen.labels28.round_trip`, `check_edit` |
| label edits | lesion may replace 0, gland 17-20, duct 21; vessels 5/26/27 only through the explicit occlusion edit | C6 rule + LIT (annotation protocol: lumen excluded from tumour) | `labels28.EDITABLE_FROM`, `grow_c7` asserts |

Counts (full metadata): TRAIN tumour-free 8074, of which labelled with CT 903 (the rest image-only: not used, no label is
invented).

## 3. Phase

Rule: every calibration is conditioned on the host phase; nothing from one phase is applied to another.

| Parameter | Value | Source | Code |
|---|---|---|---|
| phase | metadata `ct phase` (Non-contrast / Arterial / Venous / Delay) | LIT (official metadata) | `pants_metadata.load` |
| Delay | pooled with Venous when < 10 TRAIN lesions (both post-arterial; 2 TRAIN tumour cases) | CHOICE (flagged) | `attenuation.main` (`delay_pooled_with_venous`), `plan_c7`, `render_c7`, `qc_c7` |
| HU check | flag when metadata Non-contrast and aorta median >= 100 HU, or contrast phase and aorta < 100 HU | C6 (`MIN_AORTA 100`, legacy host_phase rule); PHYS (unenhanced blood 40-60 HU) | `pants_metadata.hu_phase_flag` |
| flagged cases | excluded from calibration and from the host pool (status `PHASE_HU_DISAGREES`), counted | CHOICE (flagged: the alternative, relabelling by HU, was not done because the metadata is the declared source) | `hosts.describe`, `attenuation.main` |

Disagreement found (this is a data finding, not a code choice):

| Set | metadata phase | agree | disagree | note |
|---|---|---|---|---|
| TRAIN tumour cases (LESION_CALIB aorta_HU) | Non-contrast | 178 | 108 | disagreeing NC cases have aorta 100-360 HU: clearly enhanced |
| | Arterial | 154 | 38 | aorta < 100 HU |
| | Venous | 345 | 46 | aorta < 100 HU |
| | Delay | 2 | 0 | |
| all labelled TRAIN healthy hosts (HOSTS.json, 787 with all structures and one grid) | Non-contrast | 318 | 221 | in the first 80 hosts: agreeing NC 24-47 HU, disagreeing NC 98(*)-360 HU, an empty gap 47-98 |
| | Arterial | 130 | 34 | 7 of the 34 have aorta 50-100 HU |
| | Venous | 69 | 15 | 10 of the 15 have aorta 50-100 HU |

(*) one NC host at 98 HU passes the 100 HU threshold and is probably enhanced; the threshold is legacy (flagged).
About half of the metadata "Non-contrast" label is contradicted by the aorta HU. 192 of 871 TRAIN tumour cases with a
phase are excluded by this rule.

What is phase-conditioned (all in the host's phase; a cell with < 10 TRAIN lesions is not generated):

| Quantity | Phase-conditioned how | Code |
|---|---|---|
| iso cut (class definition) | 95th pct of null abs(delta) per phase x size bin | `attenuation.main` `iso_cut` |
| class shares | p(class \| phase, grade, size) | `plan_c7.class_shares` |
| intrinsic delta / cyst core HU | TRAIN class x phase blur-free core statistics (lesion_targets, n >= 10) | `plan_c7` |
| iso visibility signs | lesion vs null of the same phase; case-level signs vs healthy of the same phase | `attenuation` `signs_vs_null`, `case_signs_vs_healthy` |
| shape | sphericity q5 per class x grade, phases POOLED (geometric) | `grow_c7.accept_limits` |
| edge | NOT phase- or class-conditioned: one edge model (annotation + scanner property); class x phase fits are descriptors | `render_c7.render_settings` |
| texture | sd_ratio class x phase median (else C6 0.74 with flag) | `render_c7.render_settings` |
| PSF | host's own aorta-fat fit; fallback TRAIN healthy median of the same phase | `render_c7.host_psf` |
| QC ranges | class x host-phase 5-95 % ranges; host phase == slot phase is a hard check | `qc_c7.case_qc` |
| quotas | each geometry quota split by the TRAIN tumour-lesion phase mix of that grade | `plan_c7.phase_shares` |
| meta.json | `phase`, `host_phase` (metadata), `attenuation_class` | `layout.export` |

Not phase-conditioned (stated): the cuff / contact geometry gate (`cohort_gate`) compares with the TRAIN cohort over all
phases. Its descriptors are geometric (mm, ratios) or normalised contrast (shell c = (shell - core)/(fat - core)); the
synthetic phase mix follows the TRAIN mix by construction, so the cohorts are comparable.

Phase mixes (the coordinator asked for both; quotas follow the first):


| Phase | TRAIN tumour cases | TRAIN lesions | healthy null cases |
|---|---|---|---|
| Non-contrast | 178 | 268 | 346 |
| Arterial | 154 | 196 | 146 |
| Venous | 347 | 409 | 72 |
| Delay | 0 (2 cases pooled into Venous) | 0 | 0 |

HU check exclusions: 252 TRAIN lesions (192 cases), 293 null cases excluded, 2 null cases unchecked (no aorta value).


Healthy-host mix on this site: labelled TRAIN healthy cases NC 603 / Art 207 / Ven 93; with all structures, before the
HU check NC 539 / Art 164 / Ven 84; ELIGIBLE after the HU check NC 318 / Art 130 / Ven 69; after the pancreas-fat rule
(<= 0.15 voxels < -20 HU) NC 172 / Art 123 / Ven 62. The fat rule removes far more NC hosts (46 %) than contrast hosts
(5-10 %): the -20 HU threshold is not phase-specific (flagged). The tumour mix (NC 178 / Art 154 / Ven 347 cases) is far more contrast-weighted than the healthy-host mix,
and after the HU check the Venous healthy pool is small (72 of the null cases), so Venous slots compete for few hosts:
the host cap and `unfillable` list make this visible in PLAN.json.

## 4. Attenuation classes (TRAIN, per phase)

| Parameter | Value | Source | Code |
|---|---|---|---|
| delta | ring median - lesion median HU; ring = pancreas 1-5 mm outside the lesion (>= 10 voxels) | TRAIN operator (GEN_V5 LESION_CALIB; re-implemented in `lesion_signs.lesion_ops`, checked equal: `delta_operator_mismatch`) | `calib.lesion_signs` |
| null | 3 pseudo-lesions per tumour-free official-TRAIN case: a ball whose volume is an inverse-CDF draw (q5-q95) from the TRAIN lesion volumes, inside the gland; same operator | TRAIN | `lesion_signs` mode `null` |
| iso cut c(phase, size) | 95th percentile of \|delta\| of the null in that phase and size bin; a bin with < 30 null pseudo-lesions uses the phase-pooled cut | TRAIN null; the 95th percentile is CHOICE (flagged) | `attenuation.main` |
| size bins | tiny < 0.5 ml, small 0.5-2 ml, large >= 2 ml | CHOICE consistent with the quota bins (flagged) | `attenuation.SIZE_BINS` |
| cyst | frac_lt20 >= 0.5 (most voxels at fluid density) checked before delta | PHYS (water 0 HU; 20 HU upper bound of simple fluid, legacy); the 0.5 majority is CHOICE (flagged) | `attenuation.FLUID_FRAC` |
| hypo / iso / hyper | delta > c / \|delta\| <= c / delta < -c | TRAIN cut | `attenuation.main.classify` |
| min cell | a class x phase with < 10 TRAIN lesions is not generated in that phase; shares pool only within the phase (grade+size -> grade -> phase) | CHOICE (flagged) | `attenuation.MIN_CELL`, `plan_c7.class_shares` |

Iso cut c (HU) per phase x size bin (95th pct of the same-phase null abs(delta); n null):

| Phase | pooled | tiny | small | large |
|---|---|---|---|---|
| Non-contrast | 13.0 (n 1034) | 17.0 (n 194, bin) | 13.0 (n 355, bin) | 10.0 (n 485, bin) |
| Arterial | 15.0 (n 425) | 18.8 (n 82, bin) | 15.2 (n 138, bin) | 13.0 (n 205, bin) |
| Venous | 16.0 (n 213) | 23.8 (n 44, bin) | 15.5 (n 56, bin) | 13.0 (n 113, bin) |

TRAIN lesions per phase x class (n), with delta median, edge fit and texture of the cell:

| Phase | Class | n | n cases | delta median (HU) | HU median | ml median | sphericity median | edge sigma / x0 (n fit) | sd_ratio | grain_ratio |
|---|---|---|---|---|---|---|---|---|---|---|
| Non-contrast | hypo | 16 | 10 | 16.5 | 25.5 | 1.54 | 0.72 | 1.73 / -1.64 (9) | 0.90 | 0.98 |
| Non-contrast | iso | 133 | 94 | 3.0 | 34.0 | 1.16 | 0.67 | 1.51 / -2.39 (10) | 0.91 | 0.97 |
| Non-contrast | hyper | 13 | 5 | -31.0 | 56.0 | 0.01 | 0.87 | 1.56 / -1.37 (2) | 0.82 | 0.94 |
| Non-contrast | cyst | 103 | 67 | 6.0 | 12.0 | 0.47 | 0.74 | 1.46 / -1.39 (7) | 0.87 | 0.96 |
| Arterial | hypo | 59 | 48 | 26.0 | 51.0 | 5.02 | 0.73 | 2.42 / -1.63 (36) | 0.76 | 0.96 |
| Arterial | iso | 104 | 81 | 2.0 | 59.5 | 3.68 | 0.73 | 1.63 / -2.31 (9) | 0.71 | 0.93 |
| Arterial | hyper | 12 | 10 | -22.5 | 61.0 | 3.95 | 0.72 | 1.39 / 0.28 (5) | 0.53 | 0.93 |
| Arterial | cyst | 9 | 7 | 48.0 | 12.0 | 6.09 | 0.81 | 1.15 / -0.86 (6) | 0.66 | 0.88 |
| Venous | hypo | 127 | 113 | 30.0 | 61.0 | 4.88 | 0.76 | 1.54 / -1.20 (99) | 0.67 | 0.94 |
| Venous | iso | 197 | 172 | 3.0 | 76.0 | 4.30 | 0.74 | 2.29 / -2.20 (23) | 0.65 | 0.95 |
| Venous | hyper | 41 | 39 | -23.0 | 91.0 | 5.06 | 0.75 | 1.54 / -0.53 (21) | 0.60 | 0.94 |
| Venous | cyst | 16 | 14 | 24.0 | 14.0 | 12.20 | 0.78 | 1.14 / -0.15 (7) | 0.44 | 0.86 |

Counts phase x class x size (tiny/small/large) x grade (none/abut/encase/no grade):

| Phase | Class | tiny | small | large |
|---|---|---|---|---|
| Non-contrast | hypo | 1/4/0/0 | 2/2/0/0 | 2/5/0/0 |
| Non-contrast | iso | 25/19/1/0 | 18/13/0/0 | 19/31/7/0 |
| Non-contrast | hyper | 4/6/0/0 | 0/0/0/0 | 0/3/0/0 |
| Non-contrast | cyst | 24/27/2/0 | 14/9/0/0 | 5/22/0/0 |
| Non-contrast | unclassified | 1/0/0/0 | 1/0/0/0 | 0/1/0/0 |
| Arterial | hypo | 4/2/0/0 | 4/10/0/0 | 4/24/11/0 |
| Arterial | iso | 7/7/4/0 | 9/11/1/0 | 8/40/17/0 |
| Arterial | hyper | 0/1/0/0 | 0/0/0/0 | 4/5/2/0 |
| Arterial | cyst | 0/2/1/0 | 1/0/0/0 | 0/5/0/0 |
| Arterial | unclassified | 2/2/0/0 | 2/2/0/0 | 2/2/0/0 |
| Venous | hypo | 3/0/2/0 | 13/12/1/0 | 27/65/4/0 |
| Venous | iso | 10/5/1/0 | 25/16/1/0 | 29/101/9/0 |
| Venous | hyper | 0/1/0/0 | 4/4/0/0 | 10/22/0/0 |
| Venous | cyst | 0/0/0/0 | 0/1/0/0 | 7/7/1/0 |
| Venous | unclassified | 3/6/0/0 | 6/5/1/0 | 5/2/0/0 |

Visibility signs per class (lesion minus same-phase null; median difference [95% CI]; shown = CI excludes 0):

| Phase | Class | sign | diff [CI] | n lesion / null | shown |
|---|---|---|---|---|---|
| Non-contrast | iso | grain_ratio | -0.026 [-0.040, -0.009] | 133 / 1034 | True |
| Non-contrast | iso | sd_ratio | -0.016 [-0.057, 0.010] | 133 / 1034 | False |
| Non-contrast | iso | edge_grad | -0.065 [-0.111, -0.033] | 133 / 1034 | True |
| Non-contrast | iso | bulge | -0.249 [-0.373, 0.040] | 133 / 1026 | False |
| Non-contrast | iso | duct_near_mm | 0.000 [0.000, 0.000] | 133 / 1034 | False |
| Non-contrast | iso | case duct_max_mm | 0.04 [-1.56, 1.02] | 94 / 346 | False |
| Non-contrast | iso | case gland_ml | -0.78 [-10.76, 7.12] | 94 / 346 | False |
| Non-contrast | iso | case tail_p90_mm | -0.91 [-1.37, -0.10] | 90 / 333 | True |
| Non-contrast | hypo | grain_ratio | -0.013 [-0.056, 0.016] | 16 / 1034 | False |
| Non-contrast | hypo | sd_ratio | -0.024 [-0.109, 0.115] | 16 / 1034 | False |
| Non-contrast | hypo | edge_grad | 0.039 [-0.069, 0.316] | 16 / 1034 | False |
| Non-contrast | hypo | bulge | 0.089 [-1.117, 0.327] | 16 / 1026 | False |
| Non-contrast | hypo | duct_near_mm | 0.000 [0.000, 0.000] | 16 / 1034 | False |
| Non-contrast | hypo | case duct_max_mm | -0.26 [-1.68, 1.56] | 10 / 346 | False |
| Non-contrast | hypo | case gland_ml | 6.48 [-11.40, 15.46] | 10 / 346 | False |
| Non-contrast | hypo | case tail_p90_mm | -0.32 [-1.12, 1.59] | 10 / 333 | False |
| Non-contrast | hyper | grain_ratio | -0.051 [-0.163, -0.031] | 13 / 1034 | True |
| Non-contrast | hyper | sd_ratio | -0.106 [-0.297, 0.016] | 13 / 1034 | False |
| Non-contrast | hyper | edge_grad | -0.066 [-0.158, 0.139] | 13 / 1034 | False |
| Non-contrast | hyper | bulge | -1.170 [-1.240, -0.291] | 12 / 1026 | True |
| Non-contrast | hyper | duct_near_mm | 0.000 [0.000, 1.484] | 13 / 1034 | False |
| Non-contrast | hyper | case duct_max_mm | 0.43 [-1.68, 7.48] | 5 / 346 | False |
| Non-contrast | hyper | case gland_ml | -22.47 [-52.29, 41.66] | 5 / 346 | False |
| Non-contrast | hyper | case tail_p90_mm | -2.49 [-3.35, 8.34] | 5 / 333 | False |
| Arterial | iso | grain_ratio | -0.038 [-0.066, -0.006] | 104 / 422 | True |
| Arterial | iso | sd_ratio | -0.048 [-0.097, 0.028] | 104 / 422 | False |
| Arterial | iso | edge_grad | -0.186 [-0.249, -0.116] | 104 / 422 | True |
| Arterial | iso | bulge | 0.050 [-0.095, 0.343] | 103 / 418 | False |
| Arterial | iso | duct_near_mm | 0.662 [0.070, 1.200] | 104 / 425 | True |
| Arterial | iso | case duct_max_mm | 0.67 [-0.10, 1.01] | 81 / 146 | False |
| Arterial | iso | case gland_ml | -3.14 [-14.53, 8.70] | 81 / 146 | False |
| Arterial | iso | case tail_p90_mm | -1.06 [-2.07, -0.31] | 80 / 133 | True |
| Arterial | hypo | grain_ratio | -0.011 [-0.044, 0.041] | 59 / 422 | False |
| Arterial | hypo | sd_ratio | 0.004 [-0.096, 0.127] | 59 / 422 | False |
| Arterial | hypo | edge_grad | -0.094 [-0.197, 0.022] | 59 / 422 | False |
| Arterial | hypo | bulge | 0.352 [-0.056, 0.716] | 59 / 418 | False |
| Arterial | hypo | duct_near_mm | 0.491 [0.031, 1.172] | 59 / 425 | True |
| Arterial | hypo | case duct_max_mm | 0.67 [-0.05, 1.20] | 48 / 146 | False |
| Arterial | hypo | case gland_ml | 2.46 [-10.19, 16.70] | 48 / 146 | False |
| Arterial | hypo | case tail_p90_mm | -1.15 [-2.18, -0.16] | 47 / 133 | True |
| Arterial | hyper | grain_ratio | -0.038 [-0.112, 0.009] | 12 / 422 | False |
| Arterial | hyper | sd_ratio | -0.224 [-0.352, -0.068] | 12 / 422 | True |
| Arterial | hyper | edge_grad | -0.242 [-0.412, -0.003] | 12 / 422 | True |
| Arterial | hyper | bulge | 0.623 [-0.210, 0.962] | 12 / 418 | False |
| Arterial | hyper | duct_near_mm | -0.192 [-2.969, 3.500] | 12 / 425 | False |
| Arterial | hyper | case duct_max_mm | 0.97 [-2.11, 4.65] | 10 / 146 | False |
| Arterial | hyper | case gland_ml | -21.03 [-32.43, 21.85] | 10 / 146 | False |
| Arterial | hyper | case tail_p90_mm | -1.31 [-3.26, 0.47] | 10 / 133 | False |
| Venous | iso | grain_ratio | -0.030 [-0.053, -0.012] | 195 / 213 | True |
| Venous | iso | sd_ratio | -0.141 [-0.174, -0.087] | 195 / 213 | True |
| Venous | iso | edge_grad | -0.182 [-0.262, -0.093] | 195 / 213 | True |
| Venous | iso | bulge | 0.263 [0.109, 0.384] | 196 / 213 | True |
| Venous | iso | duct_near_mm | 0.997 [0.430, 1.924] | 197 / 213 | True |
| Venous | iso | case duct_max_mm | 1.44 [0.91, 2.06] | 172 / 72 | True |
| Venous | iso | case gland_ml | -0.61 [-12.47, 16.11] | 172 / 72 | False |
| Venous | iso | case tail_p90_mm | -0.37 [-0.83, 0.35] | 170 / 68 | False |
| Venous | hypo | grain_ratio | -0.043 [-0.071, -0.026] | 126 / 213 | True |
| Venous | hypo | sd_ratio | -0.113 [-0.167, -0.060] | 126 / 213 | True |
| Venous | hypo | edge_grad | -0.027 [-0.111, 0.082] | 126 / 213 | False |
| Venous | hypo | bulge | 0.430 [0.295, 0.615] | 126 / 213 | True |
| Venous | hypo | duct_near_mm | 1.190 [0.734, 2.051] | 127 / 213 | True |
| Venous | hypo | case duct_max_mm | 1.37 [1.01, 2.00] | 113 / 72 | True |
| Venous | hypo | case gland_ml | 8.35 [-5.76, 27.48] | 113 / 72 | False |
| Venous | hypo | case tail_p90_mm | 0.18 [-0.44, 1.05] | 113 / 68 | False |
| Venous | hyper | grain_ratio | -0.041 [-0.067, -0.019] | 40 / 213 | True |
| Venous | hyper | sd_ratio | -0.184 [-0.242, -0.125] | 40 / 213 | True |
| Venous | hyper | edge_grad | -0.070 [-0.246, 0.117] | 40 / 213 | False |
| Venous | hyper | bulge | 0.540 [0.237, 0.759] | 41 / 213 | True |
| Venous | hyper | duct_near_mm | 0.634 [-0.065, 4.040] | 41 / 213 | False |
| Venous | hyper | case duct_max_mm | 2.26 [0.05, 4.23] | 39 / 72 | True |
| Venous | hyper | case gland_ml | -10.11 [-29.08, 14.24] | 39 / 72 | False |
| Venous | hyper | case tail_p90_mm | -1.15 [-2.55, -0.04] | 38 / 68 | True |

Cells with < 10 TRAIN lesions:

| Phase | Class | Size | Grade | n | rule |
|---|---|---|---|---|---|
| Arterial | cyst | (all phases) | all | 9 | class not generated in this phase |
| (all phases) | hypo | tiny | none | 8 | report only (class x size x grade over all phases; the generator pools within the phase: grade+size -> grade -> phase) |
| (all phases) | hypo | tiny | abut | 6 | report only (class x size x grade over all phases; the generator pools within the phase: grade+size -> grade -> phase) |
| (all phases) | hypo | tiny | encase | 2 | report only (class x size x grade over all phases; the generator pools within the phase: grade+size -> grade -> phase) |
| (all phases) | hypo | small | encase | 1 | report only (class x size x grade over all phases; the generator pools within the phase: grade+size -> grade -> phase) |
| (all phases) | iso | tiny | encase | 6 | report only (class x size x grade over all phases; the generator pools within the phase: grade+size -> grade -> phase) |
| (all phases) | iso | small | encase | 2 | report only (class x size x grade over all phases; the generator pools within the phase: grade+size -> grade -> phase) |
| (all phases) | hyper | tiny | none | 4 | report only (class x size x grade over all phases; the generator pools within the phase: grade+size -> grade -> phase) |
| (all phases) | hyper | tiny | abut | 8 | report only (class x size x grade over all phases; the generator pools within the phase: grade+size -> grade -> phase) |
| (all phases) | hyper | tiny | encase | 0 | report only (class x size x grade over all phases; the generator pools within the phase: grade+size -> grade -> phase) |
| (all phases) | hyper | small | none | 4 | report only (class x size x grade over all phases; the generator pools within the phase: grade+size -> grade -> phase) |
| (all phases) | hyper | small | abut | 4 | report only (class x size x grade over all phases; the generator pools within the phase: grade+size -> grade -> phase) |
| (all phases) | hyper | small | encase | 0 | report only (class x size x grade over all phases; the generator pools within the phase: grade+size -> grade -> phase) |
| (all phases) | hyper | large | encase | 2 | report only (class x size x grade over all phases; the generator pools within the phase: grade+size -> grade -> phase) |
| (all phases) | cyst | tiny | encase | 3 | report only (class x size x grade over all phases; the generator pools within the phase: grade+size -> grade -> phase) |
| (all phases) | cyst | small | encase | 0 | report only (class x size x grade over all phases; the generator pools within the phase: grade+size -> grade -> phase) |
| (all phases) | cyst | large | encase | 1 | report only (class x size x grade over all phases; the generator pools within the phase: grade+size -> grade -> phase) |

Aorta-fat PSF sigma (mm) per phase, median (n): Non-contrast lesion cases 0.62 (119) / healthy 0.62 (187), Arterial lesion cases 1.16 (31) / healthy 1.28 (23), Venous lesion cases 1.17 (72) / healthy 1.37 (19)

Reading the TRAIN table (findings, with the decision each one implies):

* **Non-contrast is mostly iso and cyst** (iso 133, cyst 103, hypo 16, hyper 13 of 268 lesions): as expected without
  contrast. NC hypo and hyper pass the 10-lesion rule only barely.
* **NC hyper is suspicious** (flagged): 13 lesions from only 5 cases, median volume 0.01 ml. These look like small
  dense components (calcification or partial-volume fragments), not hyperattenuating tumours. With the current rule
  (>= 10 lesions) the 2k plan would generate 33 NC hyper lesions from this cell. A minimum of 10 *cases* per cell
  would exclude it (and Arterial hyper, 12 lesions / 10 cases, would pass). Not changed: this is a design decision
  for the user.
* **Arterial cyst** has 9 lesions: not generated in Arterial.
* **NC cyst is suspicious** (flagged, decision needed): 103 NC lesions pass frac_lt20 >= 0.5, with ring median only
  about 18 HU (delta 6, lesion 12 HU). frac_lt20 counts every voxel below 20 HU, including fat and noise; without
  contrast an unenhanced solid lesion (about 25-35 HU) with fat or noise can pass it. The rule was built for contrast
  phases. In the 2k split this cell yields 256 of the 664 NC slots. Options (not chosen here): require the lesion
  median in the water range as well, or a per-phase fluid rule from TRAIN; or report NC 'cyst' as 'low-density'.
* **Edge fits** need contrast: NC hypo has 9 usable fits (< 10), so NC hypo falls back to the C6 edge (flag
  `edge_C6_fallback_no_phase_fit`); NC iso has exactly 10.
* **Aorta-fat PSF depends on phase** (NC 0.62 mm vs Art 1.28 / Ven 1.37 mm healthy): the psf_fit sigma is not a pure
  scanner PSF; it is therefore always taken from the host (or the same-phase median), never across phases.
* **Iso visibility signs that TRAIN shows** (same-phase null): lower grain_ratio and edge_grad in every phase; in
  Venous also lower sd_ratio, higher bulge, a dilated duct near the lesion (+1.0 mm) and a wider main duct per case
  (+1.4 mm [0.9, 2.1]); thinner tail in NC and Arterial. The render reproduces texture (sd_ratio through the class x
  phase target; grain_ratio checked against the class x phase range); bulge is a property of the grown mask and is
  checked against the class x phase range (reported, not enforced); **duct dilation is not generated**
  (the duct-obstruction model is not in this repo, see docs/OMITTED.md). This is a known gap for Venous iso / hypo
  lesions, flagged.
* The null-based iso cut grows as lesions get smaller (tiny 17-24 HU vs large 10-13 HU): small pseudo-lesions have
  noisier medians, so a tiny lesion needs more contrast to count as non-iso.

### Iso lesions: visibility and extent

* An iso lesion is by definition not separable by mean HU (|delta| <= the parenchymal spread of the same phase). Its
  visibility signs are measured, not assumed: lesion minus same-phase null for grain_ratio, sd_ratio, edge_grad,
  bulge, duct_near_mm, and case-level duct_max_mm, gland_ml, tail_p90_mm vs same-phase healthy cases (bootstrap CI of
  the median difference; "shown" when the CI excludes 0). Table above.
* Updated 2026-12-03 (repo measurements, all TRAIN iso; the lead's quick estimates are not used as targets):
  * **Image level (class target).** The render solves for an image-level target drawn from the TRAIN class operator
    (section 7, "Image-level target"); the old route (DiffTumor texture + edge model with an intrinsic delta) did not
    reproduce the TRAIN iso image distribution.
  * **Boundary step and rim** (`fieldca.calib.boundary_rim`, 355 iso lesions >= 0.5 ml, `boundary_rim/train_v3`). Same-scan
    placebo = the lesion mask shifted in pancreas (10 / 15 / 20 mm and extent + 10 / 15 / 20 mm, 6 axis directions,
    >= 50 % in gland, >= 5 mm from any lesion); acceptance 0.03 of candidates (rejections: gland < 50 % 6289, near a
    lesion 5676, outside crop 397), 125 lesions have >= 1 placebo. Median [bootstrap 95 % CI], HU:

    | phase | n | step real | step paired vs placebo | img_delta paired | inner rim at parenchyma, real | paired | excess over blur |
    |---|---|---|---|---|---|---|---|
    | NC | 88 (30 paired) | -3.5 [-4.0, -2.0] | **-3.2 [-6.2, -2.0]** | **5.0 [3.5, 9.0]** | 1.0 [0.0, 2.5] | 1.6 [-3.8, 3.8] | 0.0 [-0.9, 1.0] |
    | Art | 86 (25) | -3.0 [-4.0, -1.0] | 1.0 [-4.2, 3.0] | 0.5 [-2.0, 4.5] | 0.0 [-1.0, 1.0] | -0.5 [-5.0, 2.0] | -0.4 [-2.0, 0.2] |
    | Ven | 181 (70) | 0.0 [-2.0, 0.0] | -1.0 [-3.0, 0.0] | **3.2 [0.5, 5.8]** | 0.0 [-1.0, 0.8] | 0.8 [-1.2, 2.5] | 0.5 [-0.7, 1.6] |

    step = inside (depth 1.5-3 mm) - outside (1.5-3 mm). The step is placebo-significant in NC only; the class operator
    (pancreas ring 1-5 mm minus whole label) in NC and Venous. Transition: the median profile (all phases) is flat
    inside the label (-3 to -5 HU from -4 to -0.5 mm), then -3 / -2 / -1 / 0 HU in the outside bins starting at 0.5 /
    1.0 / 1.5 / 2.0 mm, so the step completes within about 2 mm outside the label boundary. Inner rim: the innermost
    voxel layer facing parenchyma shows no rim against placebo and none beyond the blur of the step (excess about 0
    in every phase). The darker all-layer rim (Art -4.0 [-5.2, -2.0]) comes from layer voxels facing fat / duct / vessel
    (inner_rim_nonpan: NC -3.5, Art -14.0, Ven -8.0), i.e. partial volume of the neighbour, not a lesion rim.
    Decision: no rim term is added (the lead's condition b is not met).
  * **Secondary signs** (`fieldca.calib.iso_signs`, `iso_signs/ISO_SIGNS_TRAIN.json`): each of the 434 TRAIN iso
    lesions vs the 5 nearest-volume pseudo-lesions of the same phase (the iso-cut null: 1672 balls in healthy TRAIN
    pancreas), median paired difference [95 % CI]; shown = CI excludes 0. Component numbering checked: 0 delta mismatches
    vs lesion_calib.

    | sign (operator) | NC (n 133) | Art (n 104) | Ven (n 197) |
    |---|---|---|---|
    | sd_core / sd_par (interior homogenisation) | -0.06 [-0.15, 0.02] | **-0.08 [-0.14, -0.03]** | **-0.16 [-0.19, -0.10]** |
    | ACF FWHM mm (interior grain size) | 0.10 [-0.69, 0.58] | **+1.64 [1.01, 2.26]** | **+0.35 [0.06, 0.70]** |
    | edge_grad (boundary gradient / ring gradient) | **-0.07 [-0.10, -0.05]** | **-0.26 [-0.34, -0.17]** | **-0.26 [-0.30, -0.22]** |
    | bulge (gland EDT max over lesion / far p90) | **-0.22 [-0.32, -0.13]** (iso bulges less) | -0.04 [-0.24, 0.05] | 0.10 [-0.01, 0.20] |
    | duct calibre upstream (tail side 5-40 mm) mm | 0 [0, 0] | 0 [0, 1.98] | **+2.66 [1.87, 3.54]** |
    | duct upstream - downstream mm (cut-off) | 0 [0, 0] | 1.17 [0, 2.0] | **+2.98 [1.59, 4.38]** |
    | gland thickness ratio upstream / downstream (atrophy) | 0.05 [-0.04, 0.13] | -0.02 [-0.11, 0.07] | -0.01 [-0.08, 0.03] |
    | vessel contact share (CA / SMA / veins) iso vs null | 0.42 vs 0.39 | 0.66 vs 0.58 | 0.61 vs 0.62 |

    TRAIN-shown iso signs: interior homogenisation and coarser grain (Art, Ven), a softer boundary gradient (all
    phases), upstream duct dilatation with cut-off (Ven). Not shown: focal bulge (NC iso bulges less than the null),
    upstream atrophy, vessel contact. The unpaired table of section 4 ("bulge higher in Ven, +0.263") is superseded on
    bulge by this same-size paired comparison (+0.10 [-0.01, 0.20]).
  * **What the generator produces** (pilot `c7/pilot_v3p_img_field`, field interior, same operators; 6 iso lesions,
    so only placements in the TRAIN iso distribution, PIT): interior core/par S0006 Ven 1.00 (PIT 0.88; null-like),
    NC 1.04 / 1.10 (NC sign not shown); ACF 3.57 Ven (PIT 0.26), 2.47 / 2.70 NC (PIT 0.18 / 0.21); edge_grad Ven 1.30 /
    0.89 / 1.29 (PIT 0.83 / 0.31 / 0.82; two of three null-like), NC 1.22 / 1.00 / 1.14; duct up - down Ven: S0008 +4.6
    mm (PIT 0.67), S0006 / S0007 not measurable (no gland 5-40 mm on one side); bulge (not a TRAIN sign) Ven PIT 0.63-0.85,
    NC 0.69-0.87 (the synthetic masks bulge more than real iso). Step at the parenchyma interface lies within TRAIN
    q5-q95 (pan rim -4 to +3 HU; TRAIN NC q5-q95 -6..10.6, Ven -9..11.5); the fat / vessel-facing layer is darker than
    real: synthetic -15 to -41 HU vs TRAIN median NC -3.5, Ven -8.0 (q25 NC -10, Ven -24.2; S0006 -41 near the Ven q5
    -42.3). This fat-side layer, not a parenchymal rim, is the synthetic contour (item 44).
  * **Texture source.** The default interior stays DiffTumor (`generate.py render --interior difftumor`); field is an
    option (`--interior field`). The field arm is not inside the TRAIN CI (core/par 0.97-1.10 vs TRAIN iso Ven 0.78 [0.75, 0.81], NC 0.93 [0.88, 0.96]; ACF 2.5-3.6 mm vs Ven
    4.49 [4.06, 4.76], NC 3.61 [3.25, 3.90]), and the DiffTumor arm adds intrinsic variance TRAIN does not have (sd_intr
    10.4 / 19.0 vs TRAIN 0 [0, 0]). Neither arm is inside the TRAIN CI; the default is NOT switched (section 8 realism
    diagnosis, P5).
* Extent rule (label = image extent): for iso the image cannot show the extent by mean HU (the extent2 HU profile is
  skipped below 8 HU and, above it, measures host heterogeneity). The extent is checked on the render's own intensity
  field, the occupancy o binned by signed distance to the label like extent2, against the same TRAIN rule as visible
  lesions (section 8, "Extent"); the image profiles (host-subtracted fill, texture difference) are reported.

### Hyper lesions

* Intrinsic delta and sd_ratio from hyper x phase TRAIN cells; only Venous has >= 10 blur-free hyper cores (27), so
  hyper is generated only on Venous hosts. Edge: the single model. Minimum sphericity = hyper x grade q5 with phases
  pooled (`grow_c7.accept_limits`).

## 5. Quotas and weights

| Parameter | Value | Source | Code |
|---|---|---|---|
| geometry quotas | none_tiny 400, none_small 200, none_large 300 (A 900); abut CA 150, SMA 150, veins 350 (B 650); encase CA 120, SMA 80, veins 150 (C 350) | CHOICE (agreed enrichment; flagged); compensated by weights | `configs/categories_2k.yaml` |
| phase split | per geometry: TRAIN tumour-lesion phase mix of that grade (none: grade + size bin) with >= 10 lesions, else the grade over all sizes, else all lesions; largest remainder | TRAIN | `plan_c7.phase_shares`, `allocate` |
| class split | per (geometry, phase): p(class \| phase, grade, size) from TRAIN, classes with < 10 TRAIN lesions in the phase excluded; largest remainder | TRAIN | `plan_c7.class_shares` |
| hosts | only hosts of the slot's metadata phase (Delay hosts in the Venous pool); no substitution from another phase; slots without hosts listed as `unfillable` | rule | `plan_c7.make_plan` |
| sampling weight | w = p_TRAIN(phase, grade, class) / p_SYN(phase, grade, class); none_tiny x 3 | TRAIN; tiny x 3 is CHOICE (flagged) | `plan_c7` |
| size, touch | inverse-CDF draw (q5-q95) from TRAIN volume quantiles of the geometry cell | TRAIN (GEOMETRY_TARGETS size) | `plan_c7.qdraw` |
| size, none | TRAIN 'none' quantiles restricted to the bin; tiny 0.05-0.5 ml log-uniform | TRAIN; the tiny extension below the TRAIN range is CHOICE (flagged; GEN_V5: test tiny lesions outnumber TRAIN ones) | `plan_c7` |
| encase_SMA size | from encase_CA (TRAIN encase_SMA n = 4 < 10) | TRAIN arterial pool (flagged) | `categories_2k.yaml size_from` |
| volume cap | 60 ml | C6 constraint (DiffTumor 96 mm crop; `MAX_EXTENT_MM 76`), flagged: truncates TRAIN q90 of abut_CA (62 ml) and encase_CA (61 ml) | `plan_c7` |
| region | gland part of the seed from the TRAIN location shares of the largest lesion in the cell (head 19 / body 18 / tail 20) | TRAIN (LESION_CALIB loc) | `plan_c7`, `grow_c7` |
| delta / core HU | q5-q95 inverse-CDF draw from TRAIN class x phase quantiles | TRAIN | `plan_c7` |

The 2k config (A 900 + B 650 + C 350 = 1900 lesions) split by the plan rules with the current calibration
(computed from ATTENUATION_CALIB.json with the plan functions; hosts are not involved in this split). Classes are
hypo / iso / hyper / cyst; the bracket is the pooling level used:

| Geometry | n | phase share level | NC | Art | Ven | NC classes h/i/hy/c | Art classes | Ven classes |
|---|---|---|---|---|---|---|---|---|
| none_tiny | 400 | grade_size | 277 | 56 | 67 | 5/128/21/123 (grade_size) | 20/36/0/0 (grade_size) | 15/52/0/0 (grade_size) |
| none_small | 200 | grade_size | 76 | 31 | 93 | 5/40/0/31 (grade_size) | 10/21/0/0 (grade_size) | 29/55/9/0 (grade_size) |
| none_large | 300 | grade_size | 68 | 42 | 190 | 5/50/0/13 (grade_size) | 11/21/10/0 (grade_size) | 70/76/26/18 (grade_size) |
| abut_CA | 150 | grade | 44 | 33 | 73 | 3/20/3/18 (grade) | 12/19/2/0 (grade) | 24/38/8/3 (grade) |
| abut_SMA | 150 | grade | 44 | 33 | 73 | 3/20/3/18 (grade) | 12/19/2/0 (grade) | 24/38/8/3 (grade) |
| abut_veins | 350 | grade | 102 | 78 | 170 | 8/46/6/42 (grade) | 28/45/5/0 (grade) | 56/89/19/6 (grade) |
| encase_CA | 120 | grade | 18 | 67 | 35 | 0/14/0/4 (grade) | 21/42/4/0 (grade) | 13/20/0/2 (grade) |
| encase_SMA | 80 | grade | 12 | 44 | 24 | 0/10/0/2 (grade) | 14/28/2/0 (grade) | 9/14/0/1 (grade) |
| encase_veins | 150 | grade | 23 | 83 | 44 | 0/18/0/5 (grade) | 26/52/5/0 (grade) | 16/26/0/2 (grade) |

| Phase | hypo | iso | hyper | cyst | total |
|---|---|---|---|---|---|
| Non-contrast | 29 | 346 | 33 | 256 | 664 |
| Arterial | 154 | 283 | 30 | 0 | 467 |
| Venous | 256 | 408 | 70 | 35 | 769 |

weights: n 1900, min 0.413, median 1.600, max 2.590; sum of weights by phase: {'Non-contrast': 944.2, 'Arterial': 478.1, 'Venous': 981.3}

Weight arithmetic: p_TRAIN(phase, grade, class) is the TRAIN lesion share of the cell; p_SYN the share of the cell in
the plan; w = p_TRAIN / p_SYN, x 3 for none_tiny. Cells TRAIN has but the plan does not generate (< 10 lesions in that
phase) carry no synthetic weight; that probability mass is simply absent from the synthetic set.

## 6. Geometry targets and the r_contact / r_far gate

| Parameter | Value | Source | Code |
|---|---|---|---|
| contact grade | E_max at tau 2 mm (angle_sdf): none 0, abut (0, 180], encase > 180 | TRAIN operator (prior_encase / PanVasc angle metrics, tau 2 mm primary) | `geometry_targets.grade`, `place.grow.measure_v8` |
| abut minimum | 30 deg | C6 (`ABUT_MIN_DEG`: a real contact, not a grazing voxel); flagged | `place.grow.accept` |
| geometry cell | deepest grade over CA/SMA/veins, arterial first on ties | LIT (NCCN: arterial involvement decides resectability) | `geometry_targets.geometry_cell` |
| cuff rates | attached / detached >= 5 mm per vessel: CA 0.050 / 0.020, SMA 0.017 / 0.086, veins 0.050 / 0.028 | TRAIN (CUFF_SUMMARY, `cuff_analysis`) | `plan_c7`, `grow_c7.cuff_gate` |
| contact length max | TRAIN q90 of the vessel's contact_len | TRAIN | `plan_c7`, `cuff_gate` |
| branch end | encase slots occlude the target branch end inside the tumour envelope (3 mm closing) at the TRAIN rate: CA 21/25, SMA 5/8, veins 35/43 | TRAIN (PRIOR_RAW `ends_in_tumour`); the 3 mm closing is CHOICE (flagged) | `grow_c7.occlusion` |
| narrowing | applied per grade only when the TRAIN per-pair median ratio CI lies below 1 with >= 10 pairs | TRAIN; the >= 10 pairs rule is CHOICE (flagged) | `geometry_targets.MIN_PAIRS` |

TRAIN per-pair median calibre ratio (station radius / median non-contact radius of the same vessel) per grade:

| Vessel | 1-90 deg | 91-180 deg | > 180 deg | applied |
|---|---|---|---|---|
| CA | 1.060 [1.020, 1.103] n 131 | 0.964 [0.908, 1.059] n 73 | 0.937 [0.654, 1.248] n 14 | none |
| SMA | 1.024 [1.006, 1.055] n 77 | 1.113 [0.933, 1.205] n 19 | 0.803 [0.766, 0.822] n 3 | none (> 180: 3 pairs < 10) |
| veins | 1.027 [1.021, 1.039] n 490 | 1.015 [0.977, 1.051] n 146 | 0.808 [0.653, 1.106] n 10 | none |

So narrowing is off, and that is acceptable only as "keep host vessel geometry unchanged": nothing is dilated or
narrowed. r_contact / r_far remains a gate descriptor per vessel x grade (`qc_c7.cohort_gate`, the synthetic grade is
E_max tau 2 mm of the synthetic mask with the same angle_sdf operator; PASS = synthetic pair-median CI overlaps TRAIN).

TRAIN r_contact / r_far (`cuff_analysis`: median equal-area radius over contact stations / over stations > 20 mm from
the tumour), per vessel x grade (GEOMETRY_TARGETS_v2 `r_contact_over_far_by_grade`):

| Vessel | abut | encase | any contact | r_contact / r_far (mm), any |
|---|---|---|---|---|
| CA | 0.975 [0.756, 1.102] n 74 | 1.382 [1.05, 1.52] n 25 | 1.039 [0.918, 1.198] n 100 | 2.17 / 2.30 |
| SMA | 1.078 [0.973, 1.341] n 40 | 1.316 [1.095, 1.369] n 7 | 1.095 [0.986, 1.326] n 47 | 3.24 / 2.71 |
| veins | 1.533 [1.431, 1.609] n 382 | 1.088 [0.895, 1.173] n 43 | 1.442 [1.348, 1.536] n 434 | 5.45 / 3.78 |

Veins, by gland part of the largest lesion:

| Location | n | r_c / r_f | r_contact mm | r_far mm |
|---|---|---|---|---|
| head | 331 | 1.544 [1.448, 1.649] | 5.76 | 3.73 |
| body | 41 | 1.217 [0.945, 1.485] | 4.43 | 3.92 |
| tail | 35 | 1.043 [0.876, 1.233] | 3.58 | 3.20 |

**Is the veins 1.44 an artefact?** The evidence says it is anatomy measured by a ratio, not tumour dilation:

1. It comes from head lesions (331 of 434 pairs). Head lesions touch the SMV-portal confluence (wide: r_contact
   5.8 mm), while the "far" stations (> 20 mm from the tumour) lie on the narrower SMV branches / splenic vein
   (3.7 mm). Body (1.22, CI includes 1) and tail (1.04) lesions, which touch the splenic vein along its length, do
   not show it.
2. Encased veins have 1.09 [0.90, 1.17], lower than abutted veins 1.53: when a tumour wraps a vein it narrows it,
   it does not dilate it.
3. C6 left the host veins unchanged apart from the clipped narrowing and gave 1.37 [1.22, 1.50] (CUFF_SUMMARY
   SYN_C6): host anatomy alone reproduces most of the ratio when the contact sits at the confluence.

So the 1.44 target can be met without inventing dilation **if** the vein-contact slots sit where TRAIN vein contacts
sit (head share from the TRAIN location table, which the plan uses). The same reasoning explains CA encase 1.38 and
SMA encase 1.32: encasement occurs near the trunk origin (wide), far stations are branches. Whether the synthetic
cohort meets each vessel x grade CI is decided by the gate on the Discovery run; the smoke run is too small to test it.

## 7. Render

| Parameter | Value | Source | Code |
|---|---|---|---|
| texture | frozen DiffTumor sampler, identical seed, crop and weights as C6 | C6 (regression: 3 cases voxel-identical) | `render_c7.DiffTumorSampler` |
| texture, cyst | lambda 0 (no DiffTumor deviation) | PHYS (simple fluid is homogeneous) | `render_settings` |
| sd_ratio | class x phase TRAIN median (n >= 10), else C6 0.74 (flag `sd_ratio_C6_fallback`) | TRAIN / C6 | `render_settings` |
| edge, pancreas side | ONE model for every class and phase: sigma 2.1 / x0 -1.6 mm (C6 edge) | TRAIN erf fit of the visible-lesion cohort (PSF_FIT_TRAIN_v2 tumour\|pancreas: sigma 1.77 / x0 -1.47 mm, n 92 fits of the 126-case real_dark_5_35ml set whose 116 profiles are the extent reference) + C6 apparent-minus-measured offset (+0.33 / -0.13 mm; C6 acceptance T1-T6 against that same reference). Decision 2026-12-04: label-to-image offset + PSF is a property of annotation and scanner, not of attenuation; the iso-only fit (NC n 10, x0 -2.39 mm, low SNR) is a descriptor only (`settings.edge_fit_descriptor`) | `render_settings` |
| edge, fat side | v3: 1.8 / -0.4 mm (C6: 0.6 / +0.5) | v3 visual QC: the C6 value was a fix_edge grid CHOICE, not TRAIN, and 0.6 mm is below the scanner PSF (TRAIN aorta\|fat sigma 1.16 mm, n 14), which renders the label's voxel staircase. Calibrated (`fieldca.calib.fat_edge_cal`) so that the rendered tumour\|fat edge, measured with the TRAIN operator (psf_fit.edge, in-plane), matches REAL TRAIN tumour\|fat (section 8 "Visual QC fixes"); not phase-conditioned (flagged) | `render_c7.V3_EDGES` |
| vessel interface | o from lesion U vessel; vessels byte-identical; vessel spill = Gaussian(sigma_psf) of the vessel indicator | PHYS (one scanner PSF blurs every edge); fixes E5 | `compose_c7` |
| sigma_psf | host's own aorta-fat psf_fit (rms < 0.2), else TRAIN healthy median of the host phase | TRAIN / PHYS | `render_c7.host_psf` |
| intrinsic value (forward model) | lesion field median over the label = intrinsic target (cyst: core HU; else ring HU - delta_intr), clamped to the TRAIN class x phase blur-free core HU q5-q95; the edge model and vessel PSF then set the image. No contrast is solved for an image target. | TRAIN (lesion_targets) + PHYS; decision 2026-12-04 | `compose_c7`, record `calibration.intrinsic_*` |
| everything else | in-painting of fat / bright / lumen voxels, grain, fat_core refill | C6 (`render.edge.compose_edge`) | `compose_c7` |

### Forward model for the lesion value (decision 2026-12-04)

* C6 / C7-v1 solved the contrast so that the image median of a core region hit the TRAIN image target. A tiny lesion
  never reaches full occupancy in its core (blur), so the solver drove its intrinsic value far past the target: smoke v2
  tiny Venous cyst (0.11 ml, target 13 HU, host parenchyma 28-103 HU) rendered 11 % of label voxels at -80..-31 HU
  (fat-like) from host parenchyma, core median -21 HU.
* C7 now sets the intrinsic value and lets the blur make the image. Intrinsic values come from TRAIN lesions whose
  core is unaffected by blur (`fieldca.calib.lesion_targets`): depth D at which the measured TRAIN edge (erf sigma
  1.77 / x0 -1.47 mm, n 92) reaches 99 % of the contrast, D = 1.47 + 2.326 x 1.77 = 5.59 mm (the 0.99 level is a
  CHOICE); a lesion qualifies with >= 20 voxels deeper than D (extent2 core floor), i.e. about >= 3 ml (qualifying
  lesions q5 3.2 ml, median 8.8 ml; 399 of 873 TRAIN lesions). Intrinsic delta = render ring HU (pancreas 2-6 mm) -
  core median; cyst: core median HU.

  | class | NC qual / n | Art | Ven | intrinsic delta q5 / q50 / q95 (Ven) | core HU q5-q95 (Ven) |
  |---|---|---|---|---|---|
  | hypo | 6 / 16 (not generated) | 33 / 59 | 76 / 127 | 19.9 / 48.0 / 98.2 | 12.0-86.1 |
  | iso | 39 / 133 | 55 / 104 | 109 / 197 | -14.0 / 6.0 / 33.2 | 39.0-123.6 |
  | hyper | 3 / 13 (not generated) | 7 / 12 (not generated) | 27 / 41 | -104.8 / -23.0 / -9.9 | 56.5-161.9 |
  | cyst | 18 / 103 (core HU q5-q95 -11.9-17.7) | 5 / 9 (not generated) | 14 / 16 | (core HU) 13.0 median | 7.7-20.4 |

  A class x phase with < 10 blur-free cores has no intrinsic prior and is not generated there (plan_c7: share 0 /
  forced slot refused): hypo NC, hyper NC and Arterial, cyst Arterial. In the 2k plan these were 29 hypo NC, 33
  hyper NC and 30 hyper Arterial slots (re-allocation within the phase happens in the plan).
* Clamp: the intrinsic core HU is clamped to the TRAIN class x phase blur-free core HU q5-q95 (no cyst or hypo q5 is
  fat-like: lowest is cyst NC -11.9 HU). The fat-voxel check (<= 0.060) stays.
* QC compares the rendered IMAGE statistic (lesion_calib operator: delta, cyst HU_med) with TRAIN lesions of the same
  class x phase x size bin (q5-q95), gated where that bin has >= 10 lesions, else reported.

### Image-level target (2026-12-03; repo copy field_ca_repo_v3c; partly reverses the decision above)

* Lead report: pilot iso Venous drew intrinsic 14.3 / 25.3 / 25.7 (PIT 1.00 against the TRAIN image delta), iso NC -5.2 /
  4.0 (PIT 0.02). Cause (`scripts/check_draw.py plan`, 1900-slot plan `c7/plan_check_2k`, the 2k category config gives
  1900 slots): not the indexing, sign or size bin. The old draw was the inverse CDF of the TRAIN *intrinsic* (core)
  quantiles and reproduces its own operator (PIT KS p 0.07-0.39 in 7 of 8 class x phase cells; iso NC p 0.019, cyst NC
  0.003, both from the q5-q95 interpolation of a tie-heavy integer-HU table). The PIT the lead computed compares that
  intrinsic draw with the *image* operator (pancreas ring 1-5 mm minus the whole label), whose TRAIN distribution is
  much narrower (iso Ven intrinsic q5-q95 -14..33, image -11..11). Operator mismatch, section 8 realism diagnosis item 2.
* Fix: every slot also draws `image_target` = an empirical TRAIN value of the class operator (delta; cyst HU_med) for the
  same class x phase x size bin (bin when n >= 10, else class x phase over all sizes, the QC gate's cell), restricted
  to the cell's q5-q95 (the QC gate range; drawing outside would be rejected by QC). `compose_c7 image_target` solves
  the contrast (secant, <= 8 iterations) so that the rendered image statistic equals the draw within 1 HU, measured
  with the class operator on the rendered image; the implied intrinsic stays clamped to the TRAIN blur-free core q5-q95
  of the class x phase. QC `image_target_ok` (hard) = reached and not clamped. `--target intrinsic` restores the old
  rule. This reverses the decision "no contrast solved for an image target" for lesions whose solve does not need an
  intrinsic outside the TRAIN core range; the failure mode that motivated it (tiny cyst driven to fat-like HU) is now a
  clamp and a QC failure, not a fat-like render.
* Plan-only verification (no rendering), randomized PIT of each slot's image target against its own TRAIN cell,
  rescaled by the exact mass the draw keeps ((PIT - P(v < q5)) / (P(v <= q95) - P(v < q5)); ties at the integer q5 / q95
  make that mass 0.83-0.95, so the nominal (PIT - 0.05) / 0.9 is not the draw's distribution), KS against U(0, 1):

  | class x phase | slots | KS D | p | | class x phase | slots | KS D | p |
  |---|---|---|---|---|---|---|---|---|
  | cyst NC | 285 | 0.044 | 0.63 | | iso NC | 379 | 0.064 | 0.083 |
  | cyst Ven | 35 | 0.100 | 0.84 | | iso Art | 302 | 0.054 | 0.32 |
  | hyper Ven | 70 | 0.072 | 0.83 | | iso Ven | 408 | 0.035 | 0.70 |
  | hypo Art | 165 | 0.048 | 0.83 | | hypo Ven | 256 | 0.039 | 0.81 |

  The draw covers the central 90 % of the TRAIN cell, not its tails (stated CHOICE: aligned with the QC gate).
* Rendered pilot (`c7/pilot_v3p_img_field`: pilot_v3p_holes masks, image targets redrawn with rng [slot seed, 20261203],
  field interior): every non-cyst lesion reaches its image target within 0.2 HU (iso Ven 4.0 / 4.0 / -4.0, iso NC 0.0 /
  0.0 / 4.0, hypo Art 39.0), re-measured by `realism_diag.py operators` with the lesion_signs operator. The iso values are
  draws from the TRAIN cell (PIT 0.22-0.63), so with 3 lesions per cell their median is not expected to sit in the TRAIN
  IQR (iso NC: 0 / 0 / 4 vs TRAIN large-bin median 3); the 1900-slot PIT is the distribution test.
* Tiny cysts (0.1-0.4 ml) do not reach their image target: the solve clamps at the TRAIN cyst core q5 (NC -11.9 HU,
  Ven 7.7) and the image HU_med stays 19.6-29.5 (NC) / 49.7-72.8 (Ven) because the rendered occupancy inside the label is
  far below 1 (S0000: o median 0.58). Real tiny NC cysts reach HU_med -12.6..18. QC fails them (image_target_ok,
  class_definition_ok). Not loosened; item 42.

### Role of DiffTumor (texture only)

* What it does: the frozen DiffTumor diffusion model (pinned source + weights, docs/ASSETS.md) is conditioned on the
  host CT around the lesion and on the lesion mask, and samples a lesion appearance inside a 96 mm crop. C7 uses it
  exactly as C6 does (same sampler, DDIM 50, seed from the case name).
* What is taken from it: only a deviation pattern. In compose (C6 `compose_edge`, C7 `compose_c7`) the low-passed
  sample minus its own core median is added inside the lesion with weight lambda; the fine grain is the host's own
  (clipped) high-pass, and where host voxels are in-painted (fat, lumen) Gaussian noise with the ring's neighbour
  correlation and Laplacian scale. DiffTumor contributes no fine grain. The lesion's intrinsic value is set by the TRAIN class x phase
  blur-free core statistic (forward model, section 7), and the boundary and image value by the edge model.
* How texture is calibrated to TRAIN: lambda is chosen from the C6 volume-dependent grid (0 for cyst) as the value
  whose core sd_ratio (core SD / ring SD) is closest to the TRAIN class x phase median sd_ratio; `grain_ratio` and
  `sd_ratio` of the result are reported against the class x phase TRAIN q5-q95 range in `qc_c7` (the C6 render gate
  band 0.75-1.30 remains in `qc.render_gate` for C6).
* What it does not decide: the lesion extent. The label is the field-CA mask; the image extent follows from the
  occupancy o of the edge model on that mask, and QC enforces label = image extent against the TRAIN label-to-edge
  profile (section 8, "Extent"). DiffTumor values outside the mask are never used.

### Lesion interior: field option (2026-12-04)

Render option `interior: difftumor | field` (`generate.py render --interior`, `fieldca.gen.interior_field`); the default is
decided by the pilot A/B (same masks). TRAIN interior descriptors (`fieldca.calib.interior`, INTERIOR_TRAIN_v2.json, 399
REAL TRAIN lesions with a blur-free core; median [bootstrap 95 % CI]):

| class (phases pooled) | n | centre - periphery HU | sd_core / sd_par | sd_intr vs parenchyma | sd_intr vs aorta | ACF FWHM lesion / parenchyma / aorta (mm) |
|---|---|---|---|---|---|---|
| hypo | 115 | -2.2 [-4.5, -0.5] | 0.8 [0.8, 0.9] | 0 [0, 0] | 0 [0, 0] | 4.5 / 5.9 / 3.3 |
| iso | 203 | -2.2 [-3.0, -0.5] | 0.8 [0.8, 0.8] | 0 [0, 0] | 0 [0, 5.4] | 4.5 / 5.8 / 3.3 |
| hyper | 37 | -3.0 [-7.0, 0.5] | 0.7 [0.6, 0.7] | 0 [0, 0] | 9.8 [0, 12.2] | 5.1 / 6.3 / 3.1 |
| cyst | 37 | 1.0 [-1.2, 3.8] | 0.7 [0.6, 0.9] | 0 [0, 0] | 0 [0, 0] | 4.0 / 5.6 / 3.2 |

The core is not more heterogeneous than the parenchyma (smoother in contrast phases; NC iso about 0.9-1.0), its low-pass
correlation length lies between the noise floor (aorta lumen, same operator) and the parenchyma, and the centre is 2-4 HU
darker. The field interior therefore homogenises: dev = u (fill - host_lp) + a u, with u the tumour density; DiffTumor's
deviation can only add variance.

| field parameter | value | source | code |
|---|---|---|---|
| u | Fisher-KPP on the label, zero flux across it, explicit Euler, D = 1 mm^2, r0 = 1 | design (lead spec 2026-12-04) | `interior_field.kpp` |
| seed | growth seed recorded by grow v3b in full-grid voxel indices of the host CT (`meta_v2.seed_full`) when it lies in the final mask; else the deepest voxel (older runs) | design | `interior_field.density` |
| stopping | t_end = kappa r_max / (2 sqrt(D r0)) (front speed), no state-dependent stop | design | `interior_field.kpp` |
| kappa, sig_r, ell | chosen kappa 2.0, sig_r 0.0, ell 2 mm (grid kappa 0.5 / 1 / 2, sig_r 0 / 0.5 / 1, ell 2 / 5 mm); score = sum of abs(synthetic - TRAIN) / TRAIN CI half-width over centre-periphery, sd_core / sd_par, ACF FWHM (floors 0.5 HU / 0.02 / 0.2 mm, CHOICE); smoke: 2 scored non-cyst cases (underpowered; rechecked on the pilot) | TRAIN (INTERIOR_TRAIN targets) | `fieldca.calib.field_cal` -> FIELD_CAL.json |
| a | TRAIN centre-minus-periphery, class x phase cell (n >= 10) else class pooled | TRAIN | `interior_field.a_target` |
| lambda | field: grid 0 / 0.25 / 0.5 / 0.75 / 1 for every size, chosen by the TRAIN sd_ratio as before; cyst: u = 1, lambda = 1 (fluid replaces the parenchymal architecture) | TRAIN (sd_ratio) / PHYS | `render_case` |
| random numbers | sha256('field\|' + case name) | design | `interior_field.case_rng` |

DiffTumor weights are CC BY-NC-ND 4.0 (docs/ASSETS.md): a separate reason to prefer the field interior if it is at least as
good in the pilot A/B.

### Stage B decision: texture default (2026-12-04)

Same 13 pilot masks (pilot_v3p_img_field, no regrowth), same compose_c7 and image targets, three arms: DiffTumor
(pilot_v3p_B_dt), field (pilot_v3p_B_field), field + P5 (pilot_v3p_B_p5). Measured with iso_signs.sign_ops (TRAIN operators)
and placed against the stage-A cell (`fieldca.calib.p5_cal place`, PLACE_B.json); 32 (case, descriptor) pairs with a TRAIN
cell of n >= 10 (sd_ratio, core/par, ACF, sd_intr, edge_grad):

| arm | inside TRAIN q5-q95 | inside TRAIN CI of the median |
|---|---|---|
| DiffTumor | 27 / 32 | 6 / 32 |
| field | 28 / 32 | 6 / 32 |
| field + P5 | 25 / 32 | 7 / 32 |

13 slots: weak evidence; the arms are equivalent on placement.

* P5 (`interior_field.p5_grain`, `--interior field_p5 --p5-cal P5_CAL.json`; fit `fieldca.calib.p5_cal fit` on 36 TRAIN
  null pseudo-lesions, 12 per phase, grid beta 0.45-1.5 x ell 0-3 mm, lambda = 1) is REJECTED as a default and kept as an
  off-by-default option: S0013 iso NC core/par 1.50 and sd_intr 43 (both outside q5-q95; visually a smooth blob with an
  artificial contour); S0009 hypo sd_intr 15.6; the TRAIN fit itself misses ACF in several cells (hypo Art 3.02 vs TRAIN
  5.98 mm) and several Arterial cells end at the grid edge (beta 1.5): with the low-pass fully homogenised (lambda = 1) one
  grain amplitude cannot hit core/par and sd_ratio together.
* DEFAULT TEXTURE = field arm without P5 (`generate.py render --interior field` is now the default): placement equal to
  DiffTumor, follows the field-logic rule, and removes the DiffTumor dependency (CC BY-NC-ND weights, GPU) from the default
  path. DiffTumor stays an option (`--interior difftumor`).
* TRAIN label anomaly: the hyper / Venous / tiny lesion (PanTS_00003161 comp 2, 0.03 ml, 69 voxels) is not air: HU q5 / q50 /
  q75 = 197 / 824 / 1000 (median 582 by the lesion_calib operator), shell = pancreas head and vein, so calcification or a
  vessel / contrast fragment labelled as tumour. Excluded from all targets (`targets_table.LABEL_ANOMALIES`); the cell was
  report-only anyway.

## 8. QC and gates

### Stage B2: factorised texture model tested on TRAIN (2026-12-04; `fieldca.calib.b2_texture`, measurement only)

Model: out = N_host + (1 - u) S_host + u T (N scan noise, S lobular structure, u the KPP density, T homogeneous tumour level).
One operator for every region: residual after a 3 mm normalised-convolution trend inside the region, robust SD; ACF FWHM
of the residual after the 1 mm low-pass (in-plane). Regions: lesion core (depth >= 5.59 mm, INTERIOR_TRAIN 'ok'), null
pseudo-lesion core (healthy pancreas ball, ml >= 3, 30 per phase), aorta lumen (>= 3 mm inside, +-20 mm in z), liver (label
from dataset.json, >= 5 mm inside), parenchyma (>= 2 mm inside the gland, >= 10 mm from the object). B2_MEASURE.json,
B2_PHASES.json. Median [bootstrap 95 % CI] n, solid = hypo + iso + hyper:

| phase | lesion core / aorta | lesion core / liver | null core / aorta | parenchyma / aorta |
|---|---|---|---|---|
| Non-contrast | 0.90 [0.87, 0.96] 42 | 1.01 [0.95, 1.07] 42 | 0.93 [0.90, 1.00] 25 | 0.97 [0.95, 0.99] 48 |
| Arterial | 0.75 [0.69, 0.90] 79 | 1.14 [1.10, 1.18] 79 | 0.86 [0.78, 1.07] 24 | 0.97 [0.81, 1.01] 94 |
| Venous | 1.00 [0.96, 1.02] 169 | 1.08 [1.03, 1.11] 168 | 1.05 [0.89, 1.22] 18 | 1.21 [1.16, 1.23] 212 |

* P-A (lesion core SD = scan noise SD) HOLDS in Venous (1.00 vs aorta; parenchyma 1.21 > 1) and approximately in NC
  (lesion 0.90-1.01, parenchyma 0.97 ~ 1). Arterial is UNDECIDED: the two noise references disagree by 50 % (aorta 0.75,
  liver 1.14; the bright arterial aorta is not a clean noise reference). Caveat: a healthy null-ball core after the same
  trend removal is also ~noise (Venous 1.05 [0.89, 1.22]); the parenchymal excess (1.21) is seen only over the large
  gland region, so part of the earlier core/par < 1 is a region-size effect of the operator.
* P-B (one rho distribution across phases) is NOT SUPPORTED with a population NC reference (unpaired; no same-patient
  multi-phase data used), KS p 0.017. NC reference = TRAIN NC null ring median 34 HU (q5-q95
  -3..54, n 1034; population reference, PanTS has one phase per case here). d0 = 3.5 [2.0, 4.5] HU (n 162 NC);
  rho (Venous, n 339, E_panc > 10 HU) 0.90 [0.86, 0.94], q5-q95 0.05..1.53 (> 1 in > 25 %); predicted Arterial delta
  q5 / q25 / q50 / q75 / q95 -33 / -4 / 5 / 16 / 41 HU vs observed -18 / -1 / 9 / 20 / 41 (n 175), KS 0.117, p 0.017.
  Arterial lesions are darker relative to E_panc than Venous rho predicts (lesion enhancement lags the pancreas), and the
  population NC reference adds the spread; rho > 1 in a quarter of lesions is not a perfusion ratio. GMM BIC 1 / 2 / 3
  components 450 / 470 / 427: no clean 2-mode mixture. The single phase-invariant rho (the T-level part) is therefore not
  adopted (not disproven: a paired test needs same-patient phases); the level stays the slot's TRAIN image target.
* P-C (ACF). The conflict was an operator difference: INTERIOR_TRAIN's parenchyma ACF (~6 mm) was taken over the whole
  gland region without trend removal (gland-scale variation and gland / fat edges widen it); iso_signs compared lesion
  and same-shape null balls (paired, correct). Same operator for all regions (low-pass FWHM, mm): Venous lesion 2.95
  [2.85, 3.15], null 3.47 [2.63, 3.85], parenchyma 3.38, aorta 2.64, liver 3.44; Arterial lesion 3.62 [3.35, 3.79],
  null 3.23, parenchyma 3.58, aorta 2.75, liver 3.41; NC lesion 3.06, null 2.95, parenchyma 3.16, aorta 2.89, liver 2.94.
  Venous lesion ACF lies near the noise ACF (between aorta and liver), consistent with the model; Arterial lesion ACF is
  wider than both noise references (not explained by noise + trend).
* Render option `--interior factorized` (`interior_field.wiener_gain` / `factorised_grain`): in-plane Wiener gain of
  the same scan, H(f) = max(P_panc - P_noise, 0) / P_panc from 12 x 12 patch periodograms (aorta lumen >= 3 mm inside
  and pancreas, +-40 mm in z), grain = N + (1 - u) S, low-pass homogenised by u (lambda = 1), level = the slot's image
  target. No spectrum -> RENDER_FAILED (no invented noise): S0005, S0012 (no aorta patch). Pilot masks (no regrowth),
  PLACE_B2.json: factorized 24 / 27 inside TRAIN q5-q95, 7 / 27 inside the CI (11 cases) vs field 28 / 32 and 6 / 32,
  DiffTumor 27 / 32 and 6 / 32, field + P5 25 / 32 and 7 / 32. Visually (B2_ARMS_VS_REAL.png) the factorized arm is close
  to the field arm; NC S0013 keeps the noisy grain (core/par 1.10, sd_intr 17.3; in NC the Wiener gain is small because
  parenchyma ~ noise). Equivalent on placement; default unchanged (field).

### TRAIN targets the generator must hit (stage A, 2026-12-04; `fieldca.calib.targets_table`)

Realism reference = PanTS TRAIN only, model-free operators (user decision 2026-12-04). PanTS TEST is not used for any
target or tuning (at most one report-only check after the code freeze). fold_all detectability is confounded and is not
used for any decision. Every synthetic case is measured with the same repo function as TRAIN.

Cells: class x phase x size bin (tiny < 0.5 ml, small 0.5-2 ml, large >= 2 ml). Each entry: TRAIN median [bootstrap 95 %
CI of the median, 2000 resamples] (q5..q95) n. **r = n < 10: report-only (no gate, no fit).** "-" = not measured for
that cell (core/par and ACF need a core at depth >= 5.59 mm; step and rough_oc need ml >= 0.5; the placebo needs an
accepted same-scan placebo, about 3 % acceptance, item 43).

Operators:

* image delta: pancreas ring (1, 5] mm minus the whole-label median (`lesion_signs`); cyst: HU_med of the label.
* sd_ratio: lesion SD / parenchyma SD (`lesion_signs`). core/par: core SD (depth >= 5.59 mm) / parenchyma SD;
  ACF mm: interior autocorrelation FWHM (`interior_train`).
* edge_grad: boundary-band gradient / ring gradient (`lesion_signs`).
* step real: inside (1.5-3 mm) minus outside (1.5-3 mm) along the boundary profile; step - placebo: real minus the
  same-scan shifted placebo mask, paired per lesion (`boundary_rim`, section "Iso lesions: visibility and extent").
* rough_oc: (in-plane protrusion + notch area under a 3x3 opening / closing) / boundary area, z-interior slices
  (`roughness`, section "Boundary roughness"); per class x phase x size here, class x size in that section.
* extent: one TRAIN cohort only (116 lesions, 5-35 ml, delta >= 10 HU, contrast phase, tumour-pancreas interface):
  outer label ring fill q25 0.198 / q75 0.549, outside-bin q75 thresholds in section "Extent (label = image extent)".
  Applying it to other cells is an unverified transfer (item 23).
* iso signs (homogenisation core/par lower: Art -0.08, Ven -0.16; ACF wider: Art +1.64, Ven +0.35 mm; edge_grad lower
  in every phase; Venous duct upstream calibre +2.66 [1.87, 3.54] mm, cut-off up - down +2.98 [1.59, 4.38] mm): the
  matched-null table in section "Iso lesions: visibility and extent" (`iso_signs`, k = 5 same-phase nulls).

| class / phase / size | n | image delta (cyst HU_med) | sd_ratio | core/par | ACF mm | edge_grad | step real | step - placebo | rough_oc |
|---|---|---|---|---|---|---|---|---|---|
| cyst / Arterial / large | 5 | 14.0 [7.0, 16.0] (7.6..15.8) n5 r | 0.68 [0.47, 0.78] (0.50..0.76) n5 r | 0.75 [0.54, 0.92] (0.57..0.89) n5 r | 3.5 [3.1, 7.3] (3.1..6.7) n5 r | 1.78 [1.34, 2.25] (1.43..2.17) n5 r | -59.0 [-96.0, -35.0] (-95.6..-37.4) n5 r | - | 0.013 [0.006, 0.028] (0.007..0.026) n5 r |
| cyst / Arterial / small | 1 | 12.0 (12.0..12.0) n1 r | 0.65 (0.65..0.65) n1 r | - | - | 1.09 (1.09..1.09) n1 r | -55.0 (-55.0..-55.0) n1 r | - | 0.028 (0.028..0.028) n1 r |
| cyst / Arterial / tiny | 3 | -2.5 (-12.0..16.8) n3 r | 0.65 (0.50..0.80) n2 r | - | - | 1.01 (0.89..1.13) n2 r | - | - | - |
| cyst / Non-contrast / large | 27 | 12.0 [7.0, 16.0] (-10.4..17.7) n27 | 0.91 [0.89, 0.91] (0.60..1.00) n26 | 0.88 [0.77, 0.95] (0.61..1.26) n18 | 3.8 [3.4, 4.8] (2.8..8.3) n12 | 1.02 [0.95, 1.09] (0.84..1.44) n26 | -2.0 [-6.0, 2.0] (-19.0..9.8) n26 | 7.0 [-4.0, 9.0] (-20.1..9.7) n7 r | 0.032 [0.022, 0.044] (0.012..0.196) n27 |
| cyst / Non-contrast / small | 23 | 12.0 [11.0, 13.0] (1.2..18.9) n23 | 0.88 [0.86, 0.93] (0.62..1.03) n21 | - | - | 0.98 [0.95, 1.02] (0.90..1.20) n21 | -4.0 [-8.0, 5.0] (-22.0..12.0) n21 | -2.8 [-9.9, 5.5] (-25.1..18.0) n18 | 0.098 [0.066, 0.144] (0.003..0.219) n23 |
| cyst / Non-contrast / tiny | 53 | 9.5 [8.5, 12.0] (-12.6..18.0) n53 | 0.81 [0.75, 0.87] (0.42..1.01) n52 | - | - | 0.97 [0.92, 1.04] (0.60..1.34) n52 | - | - | - |
| cyst / Venous / large | 15 | 14.0 [13.0, 17.0] (10.8..19.0) n15 | 0.45 [0.34, 0.54] (0.25..0.82) n15 | 0.55 [0.46, 0.64] (0.41..0.80) n14 | 4.8 [3.1, 6.0] (2.9..9.1) n11 | 1.08 [0.95, 1.13] (0.76..1.36) n15 | -18.0 [-38.0, -5.0] (-54.7..3.7) n15 | -39.0 (-45.3..-6.6) n3 r | 0.013 [0.004, 0.017] (0.002..0.294) n15 |
| cyst / Venous / small | 1 | 5.0 (5.0..5.0) n1 r | 0.43 (0.43..0.43) n1 r | - | - | 1.09 (1.09..1.09) n1 r | -34.0 (-34.0..-34.0) n1 r | -24.0 (-24.0..-24.0) n1 r | 0.016 (0.016..0.016) n1 r |
| hyper / Arterial / large | 11 | -25.0 [-26.0, -18.0] (-28.0..-15.2) n11 | 0.55 [0.39, 0.70] (0.30..1.00) n11 | 0.62 [0.41, 0.91] (0.38..0.93) n7 r | 6.4 (4.8..8.3) n4 r | 0.99 [0.83, 1.40] (0.80..1.58) n11 | 20.0 [13.0, 22.0] (6.5..30.0) n11 | 31.5 (26.6..36.5) n2 r | 0.036 [0.014, 0.100] (0.005..0.210) n11 |
| hyper / Arterial / tiny | 1 | -19.0 (-19.0..-19.0) n1 r | 0.43 (0.43..0.43) n1 r | - | - | 1.02 (1.02..1.02) n1 r | - | - | - |
| hyper / Non-contrast / large | 3 | -16.0 (-29.5..-14.2) n3 r | 0.63 (0.49..0.89) n3 r | 0.92 (0.47..1.25) n3 r | 5.1 (3.7..11.8) n3 r | 1.11 (0.97..1.24) n3 r | 11.0 (5.6..20.9) n3 r | - | 0.017 (0.011..0.047) n3 r |
| hyper / Non-contrast / tiny | 10 | -37.0 [-41.0, -21.8] (-50.9..-18.9) n10 | 0.88 [0.72, 0.94] (0.51..0.98) n10 | - | - | 1.01 [0.92, 1.24] (0.84..1.36) n10 | - | - | - |
| hyper / Venous / large | 32 | -22.0 [-30.0, -18.0] (-93.2..-15.0) n32 | 0.60 [0.54, 0.69] (0.38..0.90) n32 | 0.68 [0.57, 0.74] (0.33..1.16) n27 | 4.8 [3.6, 6.7] (3.2..9.8) n21 | 1.14 [1.07, 1.34] (0.82..2.16) n32 | 20.5 [16.0, 29.0] (9.3..77.2) n32 | 19.0 [11.0, 55.8] (5.3..85.0) n10 | 0.009 [0.005, 0.017] (0.000..0.053) n32 |
| hyper / Venous / small | 8 | -21.8 [-38.5, -17.0] (-43.4..-16.4) n8 r | 0.60 [0.52, 0.63] (0.49..0.75) n7 r | - | - | 0.82 [0.76, 1.45] (0.76..1.88) n7 r | 18.0 [13.0, 30.0] (12.3..46.4) n7 r | 21.0 [14.0, 28.0] (15.3..27.5) n5 r | 0.016 [0.012, 0.158] (0.004..0.160) n7 r |
| hyper / Venous / tiny | 1 | -668.0 (-668.0..-668.0) n1 r | 1.25 (1.25..1.25) n1 r | - | - | 7.62 (7.62..7.62) n1 r | - | - | - |
| hypo / Arterial / large | 39 | 25.0 [20.0, 32.0] (14.0..62.1) n39 | 0.86 [0.67, 0.95] (0.20..1.32) n39 | 0.94 [0.88, 1.00] (0.58..1.26) n33 | 6.0 [4.1, 7.0] (3.0..11.8) n28 | 1.21 [1.11, 1.31] (0.82..1.64) n39 | -20.0 [-27.0, -17.0] (-53.4..-8.8) n39 | -21.0 [-37.0, -10.0] (-34.6..-11.9) n5 r | 0.026 [0.020, 0.031] (0.008..0.113) n39 |
| hypo / Arterial / small | 14 | 28.3 [22.0, 51.0] (17.3..62.8) n14 | 0.70 [0.60, 0.85] (0.53..0.98) n14 | - | - | 0.96 [0.68, 1.40] (0.58..1.85) n14 | -24.5 [-46.5, -19.0] (-75.8..-9.2) n14 | -20.1 [-25.0, -14.5] (-45.0..-8.3) n8 r | 0.092 [0.072, 0.207] (0.040..0.316) n14 |
| hypo / Arterial / tiny | 6 | 25.0 [23.5, 31.2] (23.3..32.4) n6 r | 0.69 [0.36, 0.95] (0.27..0.96) n6 r | - | - | 0.71 [0.45, 1.18] (0.43..1.25) n6 r | - | - | - |
| hypo / Non-contrast / large | 7 | 15.5 [12.0, 16.0] (11.3..16.7) n7 r | 0.90 [0.86, 1.20] (0.78..1.59) n7 r | 0.88 [0.80, 1.06] (0.78..1.09) n6 r | 2.9 [2.3, 6.6] (2.3..7.2) n6 r | 1.17 [1.13, 1.43] (1.10..1.48) n7 r | -13.0 [-16.0, -4.0] (-16.0..-2.3) n7 r | -6.0 (-6.9..-5.1) n2 r | 0.038 [0.029, 0.092] (0.018..0.125) n7 r |
| hypo / Non-contrast / small | 4 | 15.5 (14.0..23.8) n4 r | 0.91 (0.51..0.96) n4 r | - | - | 1.03 (0.88..1.14) n4 r | -15.0 (-19.7..-12.0) n4 r | -15.0 (-16.8..-11.4) n3 r | 0.046 (0.035..0.119) n4 r |
| hypo / Non-contrast / tiny | 5 | 22.0 [19.0, 26.0] (19.4..26.0) n5 r | 0.82 [0.64, 1.17] (0.65..1.17) n5 r | - | - | 1.45 [0.88, 1.78] (0.88..1.77) n5 r | - | - | - |
| hypo / Venous / large | 96 | 29.5 [26.5, 35.0] (16.0..75.8) n96 | 0.67 [0.62, 0.72] (0.22..1.06) n95 | 0.77 [0.71, 0.82] (0.42..1.36) n76 | 4.5 [4.2, 5.4] (2.8..10.7) n60 | 1.21 [1.15, 1.29] (0.84..1.97) n95 | -23.0 [-30.0, -20.0] (-64.9..-9.0) n95 | -27.5 [-37.0, -18.0] (-59.3..-7.5) n33 | 0.011 [0.010, 0.017] (0.001..0.113) n94 |
| hypo / Venous / small | 26 | 30.5 [22.0, 39.0] (16.2..82.2) n26 | 0.76 [0.64, 0.86] (0.44..1.22) n26 | - | - | 1.18 [0.96, 1.37] (0.78..2.45) n26 | -31.0 [-36.0, -25.0] (-95.6..-11.3) n24 | -29.8 [-46.0, -21.8] (-100.8..-4.3) n19 | 0.067 [0.025, 0.124] (0.015..0.220) n24 |
| hypo / Venous / tiny | 5 | 41.0 [26.5, 48.0] (27.8..47.1) n5 r | 0.54 [0.32, 0.73] (0.35..0.69) n5 r | - | - | 0.75 [0.53, 0.96] (0.55..0.94) n5 r | - | - | - |
| iso / Arterial / large | 65 | 2.0 [0.0, 5.0] (-9.0..12.8) n65 | 0.75 [0.69, 0.80] (0.31..0.99) n65 | 0.81 [0.72, 0.88] (0.44..1.07) n54 | 5.5 [4.9, 6.4] (3.4..9.7) n45 | 1.09 [1.05, 1.16] (0.74..1.77) n65 | -3.0 [-5.0, -1.0] (-12.8..9.0) n65 | 1.5 [-10.0, 3.0] (-11.5..6.6) n9 r | 0.031 [0.025, 0.037] (0.008..0.125) n65 |
| iso / Arterial / small | 21 | 1.0 [0.0, 4.0] (-5.0..13.0) n21 | 0.64 [0.56, 0.85] (0.42..0.89) n21 | - | - | 0.89 [0.71, 1.04] (0.52..1.45) n21 | -1.0 [-4.0, 3.0] (-8.0..9.0) n21 | 0.5 [-6.0, 4.5] (-8.7..18.5) n16 | 0.057 [0.030, 0.117] (0.000..0.596) n18 |
| iso / Arterial / tiny | 18 | 5.5 [-0.7, 12.5] (-9.7..16.6) n18 | 0.68 [0.57, 0.80] (0.12..1.44) n18 | - | - | 0.99 [0.87, 1.13] (0.68..1.46) n18 | - | - | - |
| iso / Non-contrast / large | 57 | 3.0 [1.0, 4.0] (-4.0..9.0) n57 | 0.92 [0.89, 0.95] (0.69..1.11) n57 | 0.93 [0.88, 0.96] (0.61..1.15) n39 | 3.6 [3.3, 3.9] (1.9..7.3) n33 | 1.09 [1.06, 1.13] (0.94..1.35) n57 | -3.0 [-4.0, -2.0] (-8.4..4.0) n57 | -2.0 [-7.0, 0.2] (-8.4..5.6) n10 | 0.043 [0.037, 0.068] (0.013..0.249) n57 |
| iso / Non-contrast / small | 31 | 4.0 [3.0, 5.0] (-4.0..8.0) n31 | 0.93 [0.87, 0.99] (0.53..1.07) n31 | - | - | 1.01 [0.97, 1.05] (0.78..1.14) n31 | -4.0 [-6.0, 0.0] (-18.5..5.5) n31 | -4.2 [-9.2, -2.5] (-24.6..10.9) n20 | 0.106 [0.061, 0.183] (0.039..0.417) n31 |
| iso / Non-contrast / tiny | 45 | 1.5 [0.0, 5.5] (-11.9..11.8) n45 | 0.85 [0.82, 0.93] (0.38..1.07) n45 | - | - | 0.96 [0.92, 1.02] (0.74..1.33) n45 | - | - | - |
| iso / Venous / large | 139 | 3.0 [1.0, 4.0] (-11.1..11.0) n139 | 0.69 [0.62, 0.72] (0.20..1.00) n139 | 0.78 [0.75, 0.81] (0.41..1.08) n109 | 4.5 [4.1, 4.8] (2.7..9.4) n82 | 1.07 [1.01, 1.11] (0.67..1.77) n139 | 0.0 [-2.0, 1.0] (-10.0..16.2) n138 | -1.0 [-3.5, 3.0] (-12.5..14.9) n42 | 0.018 [0.014, 0.023] (0.000..0.139) n139 |
| iso / Venous / small | 42 | 3.0 [0.0, 5.5] (-5.0..14.0) n42 | 0.59 [0.55, 0.67] (0.37..0.92) n40 | - | - | 0.87 [0.79, 0.98] (0.64..1.32) n40 | -0.5 [-4.0, 2.0] (-13.5..6.0) n40 | -1.0 [-4.0, 0.4] (-15.6..11.8) n26 | 0.079 [0.045, 0.103] (0.000..0.276) n37 |
| iso / Venous / tiny | 16 | 9.2 [-0.5, 13.0] (-11.8..19.0) n16 | 0.64 [0.48, 0.76] (0.27..1.89) n16 | - | - | 0.82 [0.77, 1.12] (0.64..1.68) n16 | - | - | - |

Notes: hyper / Venous / tiny (n 1, image -668 HU, edge_grad 7.6) is a TRAIN label anomaly (calcification or vessel / contrast
fragment, section "Stage B decision"); excluded from targets from the next regeneration of this table. Cells with no row (e.g. hyper / Arterial / small) have no TRAIN lesion.


| Check | Threshold | Source | Code |
|---|---|---|---|
| intrinsic | abs(achieved intrinsic median - target) <= 1 HU (construction check of the forward model) | design | `qc_c7` |
| image vs size-matched TRAIN | image delta (cyst: HU_med), lesion_calib operator, inside TRAIN class x phase x SIZE BIN q5-q95; gated where that bin has >= 10 TRAIN lesions, else reported | TRAIN (lesion_targets.image_by_size) | `qc_c7` `image_vs_train_size` |
| fat-like voxels in label | <= 0.060 | C6 (real TRAIN q95 0.060, regression T6) | `qc_c7` |
| extent inside | outer-ring fill >= 0.198 | TRAIN q25 (EXTENT_TARGETS, n 116) | `qc_c7.extent_verdict` |
| extent outside | fill per bin 0-3 mm outside <= TRAIN q75 of that bin (+0.75 0.460, +1.25 0.314, +1.75 0.217, +2.25 0.122, +2.75 0.069 mm) | TRAIN q75 (EXTENT_TARGETS) | `qc_c7.extent_verdict` |
| extent beyond (cohort) | abs(mean fill over the run's cases) <= 0.02 for bins > 3 mm | C6 acceptance T5, as C6 defined it (cohort mean) | `qc_c7.cohort_t5` -> RUN/QC_COHORT_T5.json |
| class definition | delta inside the class of the host phase / size bin; cyst frac_lt20 >= 0.5; gated where the TRAIN class x phase x size bin has >= 10 lesions (the class operators are image operators: a blurred small lesion is judged only where TRAIN shows lesions of that size), else reported | TRAIN | `qc_c7` |
| class descriptors | grain_ratio, sd_ratio, edge_grad, bulge inside TRAIN class x host-phase q5-q95 | TRAIN | `qc_c7` (reported, not hard) |
| phase | host metadata phase (Delay -> Venous) == slot phase | rule | `qc_c7` (hard) |
| labels | 28-class round trip with the official dataset.json; edit rules | LIT | `labels28` |
| mask accept | `accept_c7`: fat fraction (< -20 HU) <= TRAIN q95 per grade (none 0.302 / abut 0.285 / encase 0.165); sphericity >= TRAIN q5 per class x grade, phases pooled (hypo 0.501 / 0.478 / 0.432; iso 0.504 / 0.563 / 0.491; hyper 0.630 / 0.688 / encase from the grade 0.486; cyst 0.615 / 0.589 / encase 0.486); host ring median >= TRAIN q5 of the phase (NC 0.0, Art 28.3, Ven 37.7 HU); abutment emax >= TRAIN abut q5 of the vessel (CA 16, SMA 8, veins 12 deg; prior_encase operator, the generator measures with measure_v8 tau 2: operator transfer flagged); outside-gland fraction: NO limit (no TRAIN operator: the pre-lesion gland is not observable in a real scan; measured and recorded); extent <= 76 mm only as the hard DiffTumor crop (TRAIN share above it: abut_CA 9.8 %, encase_CA 16.7 %, encase_SMA 16.7 % (n 6), encase_veins 5.6 %, abut_veins 0.3 %, none 0.3 %, abut_SMA 0); step cap 900 and the grade rules (encase > 180, abut <= 180, non-target not encased) as C6 | TRAIN (lesion_targets.accept, same operators on real TRAIN lesions); decision 2026-12-04 | `grow_c7.accept_c7` |
| region | drawn from TRAIN location shares; when a host has no valid seed in the drawn region it is redrawn from the TRAIN shares restricted to that host's seed-feasible regions; logged (`region_redraws`, rate in the smoke report) | TRAIN + rule; decision 2026-12-04 | `grow_c7` |
| grow time cap | 3600 s per slot, reject reason `time_cap` | CHOICE (operational: longest accepted grow in smoke v2 2521 s; v1 rejections ran 1.5-1.7 h) | `grow_c7.GROW_TIME_CAP_S` |
| FOV margin (v3) | lesion bbox >= max(5 mm, 2 slices) per axis from every volume face: seeds filtered (margin + r_eq), accepted mask checked after every label edit, QC hard check | PHYS (section "Visual QC fixes") | `fov_duct`, `grow_c7`, `qc_c7` |
| enclosed duct (v3) | duct (21) voxels enclosed by the lesion become lesion (absorbed in grow); QC hard: none left; duct inside the 3 mm closing envelope reported | TRAIN (enclosed 0.2 %, envelope 7.1 %) | `fov_duct`, `grow_c7`, `qc_c7` |
| no holes (USER RULE 2026-12-03) | hard: 3D holes of the tumour label = 0; per-axial-slice 2D holes only protected vessel (3, 5, 22, 26, 27); one 26-connected tumour component; counts recorded per case (`holes`, `absorbed_vox`) | USER RULE (TRAIN rate reported as descriptor only) | `fov_duct.hole_stats` / `label_ok`, `qc_c7` `no_holes_ok` |
| cuff gate | section 1 E2-E4 | TRAIN | `grow_c7.cuff_gate` |
| cohort gate | per vessel: cuff rates, contact_len, shell c, r_contact/r_far (+ per grade) CI overlap with TRAIN; weighted contact share | TRAIN | `qc_c7.cohort_gate` |

### Extent (label = image extent), per case

The C7 smoke r2 failed every rendered case on two invented checks: o_min_in_mask >= 0.5 and max_changed_dist_mm <=
1 mm + 3 sigma_fat. Neither had a TRAIN measurement behind it, and the first contradicts TRAIN:

* TRAIN reference (`fieldca.calib.extent_targets` on QA_EXTENT2.json, the C6 acceptance run; operator
  `fieldca.qc.extent2`: REAL TRAIN lesions 5-35 ml, delta >= 10 HU, contrast phase, tumour-pancreas interface only,
  n = 116 with a profile). Fill = fraction of the lesion's own contrast present at a signed distance from the label
  surface (0 = parenchyma, 1 = core):

  | | q5 | q25 | q50 | q75 | q95 |
  |---|---|---|---|---|---|
  | outer label ring (sd -1..0 mm) | -0.016 | 0.198 | 0.335 | 0.549 | 0.857 |

  | bin centre outside the label (mm) | +0.75 | +1.25 | +1.75 | +2.25 | +2.75 | +3.25 | +3.75 |
  |---|---|---|---|---|---|---|---|
  | TRAIN median fill | 0.231 | 0.129 | 0.052 | 0.033 | 0.000 | -0.024 | -0.041 |
  | TRAIN q75 fill (threshold) | 0.460 | 0.314 | 0.217 | 0.122 | 0.069 | (T5: 0.02) | (T5: 0.02) |

  (The 0-0.5 mm bin is empty: no voxel centre lies closer than one voxel spacing to the label surface.)
* Real labels therefore end where about a third of the lesion contrast is left (median 0.335): annotators draw the
  label at the visible edge, and the scanner blur spreads the edge over both sides. A rule o >= 0.5 at every label
  voxel demands more than 75 % of real TRAIN labels show; it was stricter than TRAIN and is no longer a check.
  max_changed_dist_mm counts any changed voxel regardless of amplitude, so a 1 HU tail of the blur fails it; it is
  also no longer a check. Both stay in the QC record.
* The generator's edge model was already calibrated to this TRAIN relation (C6: x0 -1.47 mm, sigma 1.77 mm from TRAIN
  edge fits; o at the outer label voxel about 0.27-0.35 by construction), so the failure was in the QC, not in the
  generator. Smoke r2 S0002 (hypo, Venous) measured with the same operator: outer ring 0.379 (TRAIN median 0.335),
  outside 0.172 / 0.103 / 0.069 / 0.034 / 0.000 at +0.75..+2.75 mm, all <= the TRAIN q75 row.
* Rule (all classes): inside = outer-ring fill >= TRAIN q25 (the lesion fills its label at least as well as three
  quarters of real labels); outside = every bin 0-3 mm <= TRAIN q75 of that bin (no tissue ring beyond what three
  quarters of real labels show, i.e. label offset + blur). Stricter than TRAIN by construction (a quarter of real labels
  would fail each side); q25 / q75 is a CHOICE (flagged). Outer ring vs TRAIN q95 (a sharper edge than 95 % of real
  labels) is reported, not gated: a sharp edge does not break label = extent.
* Beyond 3 mm: C6 T5 (abs(mean fill) <= 0.02) stays a cohort criterion over each run, exactly as C6 defined it. It is
  not applied per case: the TRAIN hypo x Arterial edge fit (sigma 2.42 mm, n 36) itself leaves 3.4 % of the contrast
  at +3.25 mm, so a per-case 0.02 would be stricter than the TRAIN-measured blur of that phase (smoke v2 abut_SMA
  hypo Arterial: o 0.031 / 0.024 at +3.25 / +3.75 mm, which is that TRAIN edge). The TRAIN reference bins at 2-4 mm
  cannot serve per case either: extent2 normalises every real profile to the 2-4 mm parenchyma, so real fill there
  is ~0 by construction.
* Outer ring definition: extent2 uses sd in (-1, 0] mm, which is the outermost voxel layer for in-plane spacing < 1 mm
  (all reference cases: the ring needs >= 30 voxels) but is empty at spacing >= 1 mm (first inside voxel at sd = -1.0).
  C7 uses the outermost layer directly (inside voxels within 1.01 x the in-plane spacing of the outside, the C6
  edge_band rule; `render_c7.outer_depth`), identical for < 1 mm spacing. Smoke v2 found two 1 mm hosts that the
  (-1, 0] rule had routed to "no pancreas interface" with an empty ring.
* Profile source per case (`qc_c7.image_extent`), one gating profile, the others reported (`extent.report_only`):
  * `image_fill`: host-subtracted fill on the final image, (host - final) / (host - final in the core), extent2 voxel
    selection and core / ring definitions; sign-agnostic (hyper lesions are measured too, extent2 skips them). Used for
    hypo, hyper and cyst lesions with a pancreas interface and a core difference >= 8 HU (extent2's contrast floor).
  * `model_o`: the render's own intensity field, the occupancy o of the edge model (`render_c7.occupancy_profile`;
    image = host low-pass + o (lesion - host low-pass) + grain, so o is the fraction of the intended lesion contrast;
    it already contains the blur). Used for every iso lesion and for lesions without a pancreas interface (tiny).
    Why iso never uses the image: its contrast lies within the parenchymal spread, so host - final measures host
    heterogeneity, not the lesion. Smoke r2 S0001 (iso, Venous): calibrated delta 0.26 HU, yet host - final in the
    core was 10 HU (the host is 10 HU brighter at the lesion core than in the 2-6 mm ring that sets the target); its
    image "fill" at the label ring was 0.0 while o was 0.27. Why o is not re-normalised by its core value: for the
    5-35 ml TRAIN lesions o is ~1 in the core, so o equals extent2's core-normalised fill; a tiny lesion never reaches
    full contrast in its core (blur), and dividing by that core value inflates the outside tail (smoke r2 S0000, a
    0.11 ml cyst on the C6 edge: o(+3.25 mm) 0.010 absolute, 0.022-0.034 core-normalised) without any change to
    where the label sits on the edge.
  * `texture_diff` (report): median |final - host| per bin / core.
* Transfer, flagged: the reference is measured on visible (delta >= 10 HU), 5-35 ml lesions in contrast phases at the
  pancreas interface. It is applied unchanged to iso, cyst, hyper, Non-contrast and tiny lesions, and, for lesions
  without a pancreas interface, to every non-vessel interface (fat-side edge is sharper: C6 fat edge sigma 0.6 mm).
  No TRAIN measurement of the label-to-edge relation exists for iso lesions (the edge cannot be seen), so the visible
  lesions' relation is the prior.

### Visual QC fixes (v3, 2026-12-04)

Lead's visual QC of smoke_v2r / smoke_v2_smar (panels: `scripts/visqc.py`). TRAIN measurements: `fieldca.calib.visqc_targets`
(VISQC_TARGETS.json; the 873 LESION_TARGETS lesions and the 517 eligible hosts).

| item | finding | fix | justification |
|---|---|---|---|
| FOV truncation | S0000 spans z 0-5 of 136; S0006 4 mm from the top face | lesion bbox >= max(5 mm, 2 slices) per axis from every face: seed filter (margin + r_eq) in grow, accepted mask after every edit, QC hard check `fov_margin_ok` | PHYS: render and QC read the image outside the label (edge model reaches 1 % at 3.3 mm outside, extent QC to +4 mm, render ring 2-6 mm); a lesion cut by the face is truncated, not small; 2 slices = one whole slice beyond the partial-volume slice when slices are > 2.5 mm. Pool: the gland touches a z face in 115 / 517 eligible hosts (22.2 % [18.6, 25.9]); gland < 5 mm from a z face in 127. REAL TRAIN lesions within the margin: 40 / 873 (4.6 %), not reproduced (truncated real labels) |
| duct inside the tumour | S0006: 108 voxels of 21 enclosed as a 3D hole; the image keeps the lumen | enclosed duct voxels become lesion (`absorb_duct`) and are rendered as lesion; QC hard `duct_inside_ok` | TRAIN: enclosed duct in 2 / 873 lesions (0.2 % [0.0, 0.6]; hypo 0 / 202, iso 2 / 434, hyper 0 / 66, cyst 0 / 128) -> rare -> the duct ends at the lesion boundary (v4 obstruction logic). Duct inside the 3 mm closing envelope but not enclosed: 62 / 873 (7.1 % [5.4, 8.8]) -> kept and reported (`duct_envelope_vox`) |
| absolute paths in exports | meta.json `staging_case` held the staging path | export writes `<run>/cases/<case>`; every exported JSON passes `layout.no_abs_paths` (raises on POSIX / drive / UNC absolute paths) | rule: exports carry host IDs only |
| fat-side edge | hard voxel staircase where the lesion replaced fat; render fat edge 0.6 / +0.5 mm | V3_EDGES fat 1.8 / -0.4 mm | the C6 values were a fix_edge grid CHOICE. TRAIN tumour\|fat (psf_fit.edge, rms < 0.2): 3D sigma 1.39, x0 -0.11, width 10-90 3.56 [3.21, 3.97] mm (n 96); in-plane sigma 1.42, x0 -0.05 [-0.30, 0.19], width 3.64 [3.38, 4.05] (n 93). PHYS floor: sigma_f >= scanner PSF (TRAIN aorta\|fat 1.16 mm, n 14). Grid (`fat_edge_cal`, smoke masks, synthetic n 3): as rendered width 3.95 / x0 0.34; chosen 1.8 / -0.4: width 4.40 / x0 0.03. The measured synthetic width barely moves with sigma_f below 1.4 mm because the fat weight wf (1.5 mm smoothing) blends the pancreas-side sigma 2.1 into most fat-interface voxels; at sigma_f >= floor the width stays 0.3-0.4 mm above the TRAIN CI (flagged, rechecked on the pilot) |
| iso realism | S0002 iso Venous 3.4 ml 101 HU vs host 103 HU, invisible | model-response realism test `scripts/realism.py` (official PanTS weights, detection and lesion Dice, synthetic vs class x phase x size-matched REAL TRAIN lesions, bootstrap CIs; reported, never tuned on) and the field interior option (homogenisation) | the official model may have been trained on these TRAIN cases and hosts (real arm biased upward) |

### Tiny cysts withheld (stage C, 2026-12-04; `params.TINY_CYST_MIN_ML`, `plan_c7`)

Cyst slots drawn below 0.5 ml (the TRAIN size_bin 'tiny' boundary) are not generated; they are listed in
PLAN.json `withheld_tiny_cyst`. Reason: label = image extent. With the 5-35 ml edge fit (x0 -1.47 mm, sigma 1.77 mm) a
0.1-0.4 ml cyst cannot reach the TRAIN tiny-cyst image HU (NC q5-q95 -13..18): pilot S0000-S0005 occupancy ~0.58 and
invisible in every texture arm (B_ARMS row 4); a tiny-lesion edge fit is not available because the TRAIN profile operator
needs a core deeper than these cysts' radius. Plan check (same configs, same seeds): categories_2k 136 slots withheld
(all Non-contrast; 1764 generated), categories_pilot 6 of 30. KNOWN COVERAGE GAP: TRAIN has such lesions (cyst tiny NC
n 53, Arterial n 3; stage-A table), and none is generated until the forward model can render them visibly.

### Boundary roughness (QC operator, 2026-12-03; `fieldca.calib.roughness`)

* Lead visual QC: synthetic iso outlines serrated (S0013 lower edge, S0006 lower left, S0008 notch, S0012 appendage),
  real outlines smoother. Operator (in-plane per axial slice, z-interior slices, 3 x 3 square element = radius 1 voxel):
  rough_open = boundary voxels removed by opening / boundary voxels; rough_oc = (opening-removed + closing-added) /
  boundary voxels; defects_cm2 = 2D components of both per cm^2 of boundary surface. Ratios to the boundary, so not
  size-driven; in voxel units in-plane; the through-plane outline is not measured.
* TRAIN (678 lesions >= 0.5 ml, `roughness/ROUGHNESS_TRAIN.json`), median [95 % CI] (q5 / q95):

  | cell | n | rough_oc | defects / cm^2 |
  |---|---|---|---|
  | iso large (>= 2 ml) | 261 | 0.027 [0.023, 0.031] (0.003 / 0.188) | 0.96 [0.76, 1.28] (0.06 / 5.3) |
  | iso small (0.5-2 ml) | 86 | 0.084 [0.060, 0.103] (0.000 / 0.418) | 2.68 [1.85, 4.35] (0.00 / 11.8) |
  | hypo large | 140 | 0.018 [0.015, 0.023] (0.003 / 0.137) | 0.61 [0.42, 0.77] (0.10 / 4.8) |
  | cyst large | 47 | 0.022 [0.016, 0.034] (0.004 / 0.204) | 1.57 [0.70, 2.08] (0.13 / 7.7) |
  | all large | 506 | 0.023 [0.021, 0.025] (0.002 / 0.179) | 0.81 [0.69, 0.97] (0.06 / 5.3) |

* Synthetic (`roughness/ROUGHNESS_SYN.json`): every pilot / smoke iso and hypo mask >= 2 ml except S0007 lies outside the
  TRAIN q95: rough_oc 0.25-0.47 (PIT 0.99-1.00), defects 7.4-35 / cm^2 (PIT 0.98-1.00); S0007 0.12 (PIT 0.90). The
  tiny cysts (< 0.5 ml, no TRAIN reference) are 0.24-1.24. Pilot masks before and after the no-holes relabel are the
  same within 0.05 (pilot_v3p vs pilot_v3p_holes), and no protrusion voxel was absorbed by the relabel or added by a
  vessel edit (absorbed 0, narrowed 0); notches at protected vessels 0-4 voxels, HARD_HU notches 0. The serration is the
  field-CA front itself: protrusion and notch voxels sit on host fat (label 0) and pancreas (17-20), e.g. S0013 prot
  {fat 217, pancreas 383}.
* S0012 "appendage": one component (cc26 = 1); slot abut vein without narrowing or occlusion; the relabel added 0 voxels.
  The largest protrusion (radius-2 opening) is 170 voxels (0.16 ml) over z 76-87, host labels fat 146 / tail 23 /
  pancreas 1, CT median -40 HU: a CA finger grown into peripancreatic fat, not a separate component, vessel-exclusion
  artefact or duct relabel.
* Fix (inside the growth, not a label smoothing): `FieldWrap(surface_tension=lambda)` raises the resistance of a free
  front voxel with few occupied neighbours and lowers it in a notch, dR = lambda (9 - n) / 9 (n = occupied 26-neighbours),
  through the engine's own `update_fields` hook before every step; the frozen engine file is unchanged (SHA check
  passes). The label is still the CA mask and the render's occupancy is computed from that label, so label = image
  extent holds. lambda is fitted on TRAIN rough_oc by `scripts/fit_surface_tension.py`; `params.SURFACE_TENSION`
  stays None (= unchanged growth) until the fit is accepted.

* Stage C diagnosis (2026-12-04, `scripts/rough_steps.py`, ROUGH_STEPS.json; `scripts/fit_surface_tension.py`,
  SURFACE_TENSION_FIT.json). Surface tension lambda 0 / 0.25 / 0.5 / 1 / 2 / 4 (9 pilot slots x 2 reps, large and a 1 ml
  copy): large rough_oc 0.404 -> 0.244 [0.168, 0.295] at lambda 4 (TRAIN 0.023, q95 0.179; 28 % inside q5-q95), small
  0.361 -> 0.193 (94 % inside); not accepted, SURFACE_TENSION stays None. Per step on 3 large pilot slots (rough_oc):
  CA occupied 0.44 / 0.77 / 0.68 (S0006 / S0009 / S0013), mature cells only 0.40 / 0.73 / 0.65, after fill-holes 0.37 /
  0.64 / 0.65, HARD_HU and no-holes closing change < 0.02, delivered 0.35 / 0.46 / -. The roughness is set at the CA
  output, but 87-92 % of its notch voxels are BLOCKED support (field exclusion 0x08), not free front: S0006 / S0009
  76-81 % unlabelled voxels (label 0) with HU > 0 near the gland (build_fields makes only -160..0 HU label-0 voxels within
  5 mm growable), S0013 (NC) 77 % the in-gland 'fluid' exclusion (1 mm-smoothed HU -15..25), which overlaps NC
  parenchyma. A curvature term cannot fill blocked voxels, which explains why lambda 4 is insufficient; the fix is in
  the support rules (a decision, not taken here).

* TRAIN support measurement (`fieldca.calib.support_train`, SUPPORT_TRAIN.json; TRAIN lesion cases; S = 1 mm smoothed HU):

  | phase | solid tumour S q1 / q99 | shell share label 0 | of it > 0 HU | of it in -160..0 | parenchyma q5 (median) | duct below own par q5 | cyst core below own par q5 |
  |---|---|---|---|---|---|---|---|
  | NC | -16.3 / 74.0 (162) | 0.37 [0.31, 0.43] | 0.88 | 0.12 | 8.3 | 0.40 [0.34, 0.50] n99 | 0.05 [0.03, 0.11] n80 |
  | Arterial | -13.3 / 153.5 (175) | 0.37 [0.30, 0.42] | 0.87 | 0.13 | 35.7 | 0.20 [0.12, 0.36] n131 | 0.98 [0.88, 1.00] n7 |
  | Venous | 4.0 / 162.7 (364) | 0.16 [0.13, 0.20] | 0.93 | 0.07 | 39.0 | 0.12 [0.08, 0.17] n321 | 0.10 [0.02, 0.39] n16 |

  Shell = face-neighbour voxels just outside the TRAIN tumour label (a proxy for tumour extending outside the gland: the
  gland label under a tumour is replaced by 28, so the volume outside the gland is not measurable directly). Real tumours
  border label 0 on 16-37 % of their surface, and 87-93 % of those label-0 neighbours are above 0 HU: the -160..0 window
  of build_fields excludes most of what real tumours touch (supports decision a). The host-relative fluid threshold
  (parenchyma q5) does NOT separate real fluid from parenchyma in NC or Venous (duct-label voxels and TRAIN cyst cores
  mostly lie above it; q1 is worse); only Arterial separates (n 7 cysts). Decision b therefore not implemented as stated.

* Support rule adopted (decision 1(a), 2026-12-04; `grow.build_fields(phase=...)`, `params.LABEL0_GROW_UPPER_HU`,
  `params.SUPPORT_PHASE_RULE`): unlabelled voxels (label 0) within reach are growable when the 1 mm-smoothed HU lies in
  -160 .. the TRAIN solid-tumour q99 of the slot's phase (NC 74.0, Arterial 153.5, Venous 162.7 HU) instead of -160..0.
  Every other exclusion (duct, vessels, other organs, hard block) is unchanged.
* Fluid exclusion dropped in every phase (decision 1(b), option (i); CHOICE, flagged item 45): the in-gland HU-based fluid
  exclusion is not applied when the phase rule is on; fluid is excluded only through the labels (duct 21 and every non-gland
  label stay protected, `label_fields`). Reason: no HU threshold separates real fluid from parenchyma on TRAIN in NC or Venous (table above). Report-only
  QC (no gate): `label_host_below20_frac` = fraction of the synthetic label's voxels whose host 1 mm-smoothed HU is below
  20 (how much of the lesion was grown over low-HU host tissue that a fluid exclusion would have blocked).
* Regrowth with the stage-C support rule (attempt 2; `scripts/fit_surface_tension.py`, SURFACE_TENSION_FIT2.json; the
  same 9 slots, large and a 1 ml small copy each, n 36): rough_oc median [CI]

  | lambda | large (TRAIN 0.023 [0.021, 0.025], q95 0.179) | large inside q5-q95 | small (TRAIN 0.086 [0.067, 0.098]) | fat share | finger ml |
  |---|---|---|---|---|---|
  | 0 | 0.218 [0.191, 0.242] | 0.22 | 0.241 [0.233, 0.252] | 0.20 | 0.067 |
  | 1 | 0.118 [0.110, 0.140] | 0.94 | 0.131 [0.104, 0.145] | 0.19 | 0.050 |
  | 2 | 0.082 [0.072, 0.106] | 1.00 | 0.098 [0.081, 0.106] | 0.17 | 0.046 |
  | 4 | 0.074 [0.048, 0.097] | 1.00 | 0.068 [0.059, 0.085] | 0.18 | 0.060 |

  The support rule alone halves large-mask roughness at lambda 0 (0.404 -> 0.218). Adopted `params.SURFACE_TENSION = 4.0`
  (minimum score). Every large and small mask lies inside TRAIN q5-q95 (the stop criterion), but lambda 4 is the grid edge and
  the large median stays about 3x the TRAIN median (flagged; the grid was not widened). Fat share (0.17-0.20) is inside the
  TRAIN label-0 shell share (0.16-0.37); no fat fingers (finger ml <= 0.07).

### No holes inside the tumour label (USER RULE, 2026-12-03, highest priority)

The user saw S0006_PanTS_00000621 (an enclosed duct island inside the tumour) and ruled: no holes inside the tumour label;
they harm model learning. Rule (`fieldca.gen.fov_duct.close_label`, used in grow after the mask is formed and again after
vessel narrowing / occlusion; `scripts/relabel_holes.py` for masks grown before the rule):

| part | rule | prior / reason |
|---|---|---|
| duct | every duct (21) voxel inside the filled tumour (3D hole or per-axial-slice 2D hole) becomes tumour (28); the duct ends at the tumour boundary; upstream duct unchanged | v4 obstruction: PDAC obstructs the duct and carries no patent lumen through it |
| other enclosed labels | every other non-tumour voxel in a 3D or per-slice 2D hole becomes tumour, whatever its host label (`check_edit(extra_ok=absorbed)`; absorbed voxels saved in `absorbed.npz`) | USER RULE |
| protected vessels | 3, 5, 22, 26, 27 are never absorbed: an encased vessel passes through (2D hole of protected voxels allowed); a protected voxel in a 3D hole (vessel fragment fully enclosed) is not physical -> the attempt is rejected | anatomy: vessels are continuous |
| islands | only the largest 26-connected tumour component is kept (dropped voxels counted); after narrowing an island rejects the attempt | USER RULE (S0000_PanTS_00000547 one-voxel island) |
| image | absorbed voxels that are not soft tissue (host label outside 0 / 17-20, or HU > 300) plus a one-voxel rim inside the tumour (lumen-wall partial volume) are saved in `inpaint.npz` and rendered as tumour tissue through the narrowed-vessel in-painting path of `compose_c7` (host value replaced by the tissue fill, lesion grain from the synthetic noise) | label = image extent |
| QC (hard) | `no_holes_ok`: holes3d = 0, 2D holes protected-only, n_cc26 = 1 | USER RULE |

Hole operator: 3D holes = `binary_fill_holes(tumour) & ~tumour` (6-connected background); 2D holes = the same per axial
slice (array axis 2, 4-connected background). TRAIN descriptor with the same operator (`fieldca.calib.label_holes`,
LABEL_HOLES_TRAIN.json, 873 REAL TRAIN lesion components; the rule stands either way): 3D hole 11 / 873 = 1.3 % [0.6, 2.1]
(hypo 2 / 202, iso 7 / 434, hyper 0 / 66, cyst 2 / 128; hole labels 0, 17, 19, 20, 21 (25 voxels), 14, 25); protected voxel
in a 3D hole 0 / 873; non-protected 2D hole 52 / 873 = 6.0 % [4.5, 7.6] (hypo 5.0 %, iso 6.7 %, hyper 4.5 %, cyst 3.9 %);
cases with > 1 lesion component 111 / 679 = 16.3 % (multifocal real cases; the synthetic rule is one component per lesion).
This supersedes `absorb_duct` (3D-enclosed duct only) and the earlier choice to keep duct inside the 3 mm envelope when it
is not a 3D hole: a duct crossing the tumour now becomes tumour in every slice where the tumour surrounds it.

### Realism diagnosis (2026-12-03, measurement only; `scripts/realism_diag.py`)

* Judge confound. The official weights are `fold_all` (numTraining 9000 = all PanTS TRAIN). Every matched REAL TRAIN lesion,
  and every synthetic host (lesion-free in its label), is a training case of that model. Model outputs on REAL TRAIN
  lesions are reported only, labelled "seen in training (fold_all)", and are not a realism reference; the model-based
  comparison is synthetic arm vs synthetic arm only until an unseen-lesion reference is decided (section 10, item 36).
  Smoke v3b, tumour channel (region {28}, sigmoid) inside the label, checked equal to the saved prediction: cyst / iso
  synthetic p_max <= 0.0012 (not seen at all); hypo Art p_mean 0.39, p_max 1.0. REAL TRAIN iso (seen in training) p_mean
  0.32-0.999 including lesions with image delta -1 and +1 HU.
* Operators. Drawing: `lesion_targets` intrinsic delta = ring (pancreas 2-6 mm) - core (label voxels at depth >= D =
  5.59 mm), blur-free. Class / QC: `lesion_calib` image delta = ring (pancreas 1-5 mm) - median over the whole label. The
  render maps the first to the second; QC gates the image delta per case against TRAIN class x phase x size bin q5-q95.
* Same-operator re-measurement (`realism_diag.py operators`) found two mismatches:
  1. Voxel set of the intrinsic (fixed, `compose_c7 intrinsic_on='core'`): the render set the median of the intrinsic field
     over the whole label, while TRAIN measures the core at depth >= D. Re-measured with the TRAIN operator the realised
     intrinsic missed the draw by -16 HU (hypo Art smoke), -14.2 (hypo Art pilot), -3.9 (iso Ven), -1.3 [-2.3, 0.2] (iso
     NC, n 6). With the fix (pilot masks, field interior, `pilot_v3p_fieldcore2`) the 4 lesions that have a core hit the
     draw within 1 HU (hypo Art 32.7 -> 32.0). Lesions without such a core (< 20 voxels; 9 of 13 pilot lesions) keep the
     whole-label rule; there is no TRAIN-operator intrinsic for them.
  2. Intrinsic-to-image transfer (not fixed; proposal P1). TRAIN, per lesion, image delta regressed on intrinsic delta:
     iso NC slope 0.38 (r 0.75, n 39), iso Art 0.58 (n 55), iso Ven 0.30 (r 0.63, n 109), hypo Art 0.60 (n 33), hypo Ven
     0.85 (n 76); core fraction 0.07-0.14 with no difference between the top intrinsic quartile and the rest. A TRAIN iso
     lesion keeps an iso image even with a 16-33 HU darker core (iso Ven intrinsic q5-q95 -14..33 HU, image q5-q95
     -11..11). The synthetic render passes 0.5-1.1 of the drawn intrinsic contrast into the image: pilot iso Ven drawn
     25.7 / 25.3 / 14.3 -> image 13 / 14 / 16 (TRAIN size-bin q95 11; PIT 1.0, 0.98-1.0), iso NC drawn -5.2 / 4.0 ->
     image -6 / -8 (q5 -4; PIT 0.02). The QC image gate rejects these (pilot: 8 of 13 renders fail QC; passes: hypo Art,
     iso NC 1, Venous tiny cysts 3 that have no TRAIN bin and render at 51-73 HU). So drawing the intrinsic marginal does
     not reproduce the TRAIN iso image distribution; the single edge model (fitted on 5-35 ml enhanced dark lesions) does
     not carry the much more gradual iso profile.
* Smoke iso gap quoted by the lead (synthetic image delta -0.5 vs matched real +6.5): the 6 matched reals are not the
  TRAIN iso population (image delta median 3 / 2 / 3 HU NC / Art / Ven, share > 0 0.55-0.60); the two smoke iso lesions
  (-6 Ven, PIT 0.16; +5 NC, PIT 0.75) lie inside the TRAIN iso range.
* `realism.py` plans every RENDERED case, including QC failures (smoke: the NC tiny cyst; pilot: 8 of 13). Proposal P4.
* Interior texture, field arm vs DiffTumor arm (`fieldca.calib.interior`, same pilot masks; only lesions with a core at
  depth >= D are measurable, 4 of 13). TRAIN median [bootstrap 95 % CI]: sd_intr 0 [0, 0] in every class x phase.

  | lesion | DiffTumor sd_intr / core/par | field sd_intr / core/par / ACF mm | TRAIN core/par | TRAIN ACF mm |
  |---|---|---|---|---|
  | S0006 iso Ven | 10.4 / 1.04 | 0 / 0.98 / 3.51 | 0.78 [0.75, 0.81] | 4.49 [4.06, 4.76] |
  | S0013 iso NC | 19.0 / 1.12 | 15.4 / 1.08 / 2.81 | 0.93 [0.88, 0.96] | 3.61 [3.25, 3.90] |
  | S0012 iso NC | 0 / 1.00 | 0 / 1.00 / 2.51 | 0.93 [0.88, 0.96] | 3.61 [3.25, 3.90] |
  | S0009 hypo Art | 0 / 0.97 | 0 / 0.97 / 2.65 | 0.94 [0.88, 1.00] | 5.98 [4.09, 7.0] |

  The field arm lowers sd_intr (S0006 10.4 -> 0, S0013 19.0 -> 15.4) but is not inside the TRAIN CI: core/par stays
  0.97-1.08 (TRAIN 0.78-0.94; the lesion keeps the host's parenchymal grain, field grain = host high-pass) and the ACF
  width is 2.5-3.5 mm (TRAIN 3.6-6.0; real interiors are smoother and more homogeneous than parenchyma). The default
  interior is therefore NOT switched to field. Proposal P5 below.

Proposals (not implemented; each reproduces a TRAIN-measured sign, biological or physical prior stated):

| # | change | TRAIN sign it reproduces | prior |
|---|---|---|---|
| P1 | iso (and every class): replace the single-edge intrinsic-to-image map by a radial intrinsic profile inside the label, from the field density u (KPP front: tumour cell density falls towards the invasive margin), with the KPP time per class x phase set so that the rendered image/intrinsic transfer equals the TRAIN slope (iso NC 0.38, Art 0.58, Ven 0.30; hypo Art 0.60, Ven 0.85) on TRAIN-sized masks | per-lesion (intrinsic, image delta) pairs, LESION_TARGETS | infiltrative growth with a density gradient (Fisher-KPP), as the field interior already assumes |
| P1b | alternative to P1: joint donor draw, one TRAIN lesion of the class x phase (nearest volume) gives intrinsic AND image delta; the render is accepted when the rendered image delta is within the TRAIN measurement spread of the donor's | the joint distribution instead of two marginals | none beyond TRAIN |
| P2 | tiny lesions (< 0.5 ml, cysts first): size-conditioned label-to-edge fit (psf_fit.edge on TRAIN tiny lesions) instead of the 5-35 ml fit; TRAIN tiny NC cysts sit at image HU q50 9.5 (renders 30-37) | label = visible extent at small size (section 10, item 33) | annotation follows the visible boundary; scanner PSF |
| P3 | upstream duct calibre and gland atrophy for hypo (PDAC) only if the pooled sign table shows a CI-excluding-0 gap | duct_near_mm, tail_p90_mm vs matched TRAIN | ductal obstruction by PDAC (v4 field-duct design) |
| P4 | realism test only on QC-passed (gated) cases; REAL arm and p_* labelled as seen in training | - | test hygiene |
| P5 | field interior grain: scale the lesion's high-pass grain by the TRAIN class x phase core/par (iso Ven 0.78, NC 0.93, hypo Art 0.94) and smooth it to the TRAIN interior ACF width, with the scale carried by the density u (homogenised where tumour cells replace acini) | sd_core_over_par, acf_fwhm_mm (interior.py, TRAIN CI above) | dense tumour cellularity / desmoplastic stroma replaces the lobular acinar pattern (homogeneous interior) |
| P6 | iso boundary softness: the KPP front width of the field density u (sqrt(D / rho)) sets the width of the lesion-to-parenchyma transition inside the label, calibrated so that the rendered edge_grad matches TRAIN iso per phase (iso - null: NC -0.07, Art -0.26, Ven -0.26); the label stays the image extent (transition inside the mask, no halo outside) | edge_grad (iso_signs, shown in all phases) | infiltrative margin: tumour density falls gradually at the invasive front |
| P7 | upstream duct dilatation with cut-off for Venous iso (and hypo): the v4 field-duct obstruction, calibrated to TRAIN iso Ven upstream calibre +2.66 [1.87, 3.54] mm and up - down +2.98 [1.59, 4.38] mm vs null | duct_up_mm, duct_up_minus_down_mm (iso_signs, shown Ven only) | ductal obstruction by the tumour |

| P8 | fat / vessel-facing boundary: recalibrate the fat-side edge (item 31, fitted on 3 synthetic smoke cases) on TRAIN with the boundary_rim inner_rim_nonpan operator (TRAIN median NC -3.5, Art -14.0, Ven -8.0 HU; synthetic -15 to -41) | inner_rim_nonpan | scanner PSF / partial volume at a lesion-fat interface (physics) |
| - | not proposed: focal bulge (TRAIN NC iso bulges less than null; Art / Ven n.s.), upstream atrophy, vessel contact, inner parenchymal rim (none shown on TRAIN) | | |

P7 TRAIN measurement (`fieldca.calib.support_train`; dilated = duct_up_mm above the same-phase null q95: NC 3.1, Art 4.0,
Ven 4.0 mm; contact = duct label in the lesion's 26-shell): Venous iso P(dilated | contact) 0.81 [0.71, 0.90] n69 vs no
contact 0.23 [0.15, 0.31] n96, calibre of dilated contact lesions q25 / q50 / q75 5.0 / 6.7 / 8.0 mm, segment length 6.9 /
30 / 53 mm, lumen HU 18 / 25 / 34; Venous hypo 0.67 [0.54, 0.80] n46 vs 0.24, calibre 4.9 / 5.5 / 6.3, length 7.5 / 17.5 /
34, lumen HU 21 / 28 / 38; Arterial iso 0.68 [0.50, 0.86] n28 vs 0.15, hypo 0.53 [0.32, 0.74] n19 vs 0.06; NC report-only
(contact n 6 / 0). Dilation without contact (0.15-0.24) is above the null 0.05 and is not produced by a contact-only model:
it is a TRAIN sign we do NOT reproduce (flagged, item 46).

P(dilated) by lesion-to-duct distance on TRAIN (measurement only; edge distance from the lesion label to the duct label;
the non-contact bins count non-contact lesions only; the rule was not changed from it):

| cell | contact | 0-2 mm | 2-5 mm | > 5 mm |
|---|---|---|---|---|
| Venous iso | 0.81 [0.71, 0.90] n69 | 1.00 n2 | 0.45 [0.18, 0.73] n11 | 0.18 [0.10, 0.27] n83 |
| Venous hypo | 0.67 [0.54, 0.80] n46 | 0.00 n1 | 0.43 [0.24, 0.67] n21 | 0.17 [0.06, 0.27] n48 |
| Arterial iso | 0.68 [0.50, 0.86] n28 | - n0 | 0.64 [0.36, 0.91] n11 | 0.02 [0.00, 0.07] n41 |
| Arterial hypo | 0.53 [0.32, 0.74] n19 | - n0 | 0.14 [0.00, 0.43] n7 | 0.04 [0.00, 0.12] n25 |
| NC iso | 0.33 [0.00, 0.67] n6 | 0.00 n1 | - n0 | 0.22 [0.12, 0.32] n60 |

The 0-2 mm bin is almost empty, so "contact" (26-shell) and "near" are not separable at this resolution; a lesion 2-5 mm
from the labelled duct dilates about half as often as a contact lesion (Venous) and > 5 mm stays near or above the null
0.05 in Venous only.

P7 as implemented (`fieldca.gen.duct_obstruct`, hook in `grow_c7`, lumen render in `render_c7`; `params.P7_CAL` =
SUPPORT_TRAIN2.json): a cell (class x phase) acts only when it has >= 10 TRAIN contact lesions (Venous / Arterial iso and
hypo; NC and the other classes do nothing). A synthetic lesion whose 26-shell contains host duct (label 21) obstructs with
the cell's P(dilated | contact). One TRAIN donor (dilated contact lesion of the same cell, uniform draw) gives calibre,
segment length and lumen HU jointly (a donor without a lumen HU takes the cell median). The dilated segment is the host
duct of the 26-connected components touching the lesion, tail-ward of the lesion along the head (19) -> tail (20) centroid
axis, within the drawn length; the lumen is every voxel within calibre / 2 of that path inside the same slab, inside the
gland (17-21), outside the lesion and inside the 6-connected erosion of the gland (>= 1 voxel parenchymal rim). Gaps in
the duct label are not bridged (upstream duct in other components is counted in `upstream_duct_not_connected_vox`). No
atrophy. Label: lumen -> 21 (labels28.check_edit allows gland -> 21 only inside the logged lumen). Render: the lumen is
moved to the drawn HU through the scan PSF (weight = lumen mask smoothed with the TRAIN PSF; tumour and vessel voxels
untouched). The achieved calibre is logged (`calibre_achieved_mm`) because the gland rim can cap it in a thin gland.

P8 tested (`fieldca.calib.p8_cal`, P8_CAL.json; stage-B pilot masks, 6 non-tiny scored cases re-rendered with the field
interior; TRAIN target inner_rim_nonpan class x phase median, e.g. iso Ven -8.0, iso NC -3.5, hypo Art -8.5 HU): fat-side
edge grid sigma_f 1.16 (PSF floor) / 1.4 / 1.8 / 2.2 / 2.6 mm x x0_f +0.5 / 0 / -0.4 / -0.8 mm. No grid point brings any
case into the TRAIN CI (0 / 6 everywhere); the best score (1.16 / +0.5, 5.05 vs current 8.11) lies on the grid corner, and
x0_f > 0 places lesion contrast outside the label (label = image extent). Per case the rim moves at most ~15 HU across the
grid and two cases do not move at all (S0008 -23, S0013 -22). The dark synthetic fat-side rim is therefore not set by the
fat-edge parameters; V3_EDGES is unchanged (no tuning to pass). Cause not identified (flagged item 48).

Stage C pilot (2026-12-04; `configs/categories_pilot_c.yaml`, run c7/pilot_c; support rule, SURFACE_TENSION 4.0, P7,
interior field; 15 slots): 13 masks accepted, 2 rejected at the time cap (39 ml hypo: extent > 76 mm; encase veins: fat
> TRAIN encase q95 0.16, non-target CA encased). Gate 10 / 13 (two 2.2-2.6 ml Venous cysts miss the TRAIN image HU, 27 / 56
vs q5-q95 10.8-19.0; one hyper at delta -14.8 vs q5 -15). Label = image extent (QC extent inside / outside) passes 13 / 13.
Placement vs TRAIN_TARGETS_C: 27 / 57 in the TRAIN CI, 47 / 57 in q5-q95 (sd_intr 11 / 11, sd_ratio 12 / 13 in q5-q95;
edge_grad 8 / 13, synthetic sharper). Roughness: every mask inside TRAIN q95 (large rough_oc 0.035-0.075). P7 applied 0
times: no Venous / Arterial lesion touched host duct (nearest 1.4 mm; several hosts have 16-40 duct voxels). Measurements
against decisions (reported, not acted on): synthetic face-shell share on label 0 Venous 0.28-0.61 (TRAIN 0.16 [0.13, 0.20]),
NC 0.31 / 0.50 (TRAIN 0.37), Arterial 0.06 / 0.24 (TRAIN 0.37); inner_rim_nonpan -15 to -63 HU (TRAIN iso Ven -8), darker
than on the stage-B masks; label_host_below20_frac 0.00-0.47. Panel: c7/../stageC/pilot/C_VS_REAL.png.

## 9. Fine-tuning (code shipped, not run here)

| Parameter | Value | Source | Code |
|---|---|---|---|
| base model | official PanTS nnU-Net (`nnUNetResEncUNetMPlansIso1x1x1`, 3d_fullres, `nnUNetTrainer_onlyMirror01_PanCrop`, fold all), checkpoint sha ab7df5e5... checked | LIT (official release) | `train.ft_official` |
| labels | 28 classes, official dataset.json | LIT | `ft_official.prepare` |
| lr | 1e-3 (official initial 1e-2) | CHOICE (flagged: fine-tuning from converged weights) | `--lr` |
| epochs | no default | CHOICE per run | `--epochs` |
| synthetic share | 0.25 of all draws | CHOICE (flagged) | `--syn_share` |
| sampling | per-case weights (synthetic: plan weights, tiny x 3) via a PanCrop loader subclass | TRAIN weights | `ft_official.WeightedPanCrop` |
| monitor | 30 real TRAIN tumour cases (never TEST) | CHOICE | `--n_monitor` |
| arms | FT_REAL (real TRAIN only) and FT_SYN (real + C7) | design | `slurm/ft_official.sh` |

## 10. Flagged items (CHOICE or unverified transfer)


1. **Metadata phase vs aorta HU**: about half of the "Non-contrast" healthy hosts and 108 of 286 NC TRAIN tumour cases
   have an enhanced aorta. Flagged cases are excluded (metadata is the declared source). Relabelling by HU was not done;
   it is a decision for the user.
2. HU flag threshold 100 HU (legacy `MIN_AORTA`); the healthy sample shows an empty gap 47-98 HU, so 100 sits at the
   upper edge of the gap.
3. Delay pooled with Venous (2 TRAIN tumour cases).
4. Iso cut = 95th percentile of the same-phase null; size bins; >= 30 null per bin.
5. Cyst rule frac_lt20 >= 0.5 (the 20 HU bound is legacy; the majority rule is a choice). It is the one class rule that
   is not phase-specific (fluid does not enhance); in non-contrast phase an unenhanced solid lesion lies closer to
   20 HU, so the per-phase cyst counts (section 4) should be read with this in mind.
6. Minimum cell 10 lesions (class x phase; also narrowing pairs).
7. One edge model for every class and phase (decision 2026-12-04); its TRAIN fit pools phases (n 92). The phase
   dependence of the aorta PSF (section 4) is not carried into the lesion edge.
8. The fat-side edge (C6 0.6 / +0.5 mm; v3 1.8 / -0.4 mm, item 31) is one value for every class and phase.
9. sd_ratio fallback 0.74 (C6) when the class x phase cell has < 10 signs.
10. Tiny lesions 0.05-0.5 ml log-uniform, below the TRAIN range; tiny weight x 3.
11. Volume cap 60 ml (DiffTumor crop).
12. Mask acceptance now from TRAIN (section 8): q95 / q5 are CHOICES of quantile; the abutment minimum uses the
    prior_encase emax distribution while the generator measures measure_v8 emax tau 2 (operator transfer); the
    NC ring-median floor is 0.0 HU (TRAIN NC pancreases include fat-infiltrated ones); outside-gland has no limit.
13. Branch-end occlusion envelope 3 mm closing.
14. Host cap factor 2; quotas A 900 / B 650 / C 350 (compensated by weights).
15. Fine-tuning lr 1e-3, synthetic share 0.25, 30 monitor cases.
16. The phase split uses TRAIN lesion counts conditioned on grade (lesion-level); the TRAIN tumour-case mix is
    reported beside it.
17. encase_SMA sizes from encase_CA (TRAIN n = 4); its seed location comes from its own cell (head 3 / body 1),
    not from encase_CA (fixed in C7 smoke v2: the location was borrowed with the sizes and drew a tail seed for SMA).
18. **NC cyst cell** (103 lesions) may be contaminated by unenhanced solid lesions with fat / noise (frac_lt20
    rule built for contrast phases); it drives 256 of 664 NC slots. Decision needed (section 4).
19. **NC hyper cell** (13 lesions from 5 cases, median 0.01 ml) looks like dense fragments, not tumours; a >= 10 cases
    rule would drop it. Decision needed.
20. Duct dilation, a visibility sign TRAIN shows for Venous iso / hypo lesions, is not generated (no duct model).
21. Pancreas-fat host rule (< -20 HU fraction <= 0.15) is not phase-specific and removes 46 % of NC hosts.
22. DiffTumor is CC BY-NC-ND 4.0 (docs/ASSETS.md).
23. Extent rule thresholds TRAIN q25 (inside) / q75 (outside) and their transfer from visible contrast-phase 5-35 ml
    lesions to iso, cyst, hyper, NC and tiny lesions (section 8, "Extent").
24. **Encase x hyper / cyst slots**: the minimum sphericity of hyper and cyst slots is the TRAIN class x phase q10
    (hyper Venous about 0.69, round lesions), applied irrespective of grade. Encasing masks are irregular (smoke r2:
    encase_veins hyper Venous, 36 attempts on 12 hosts, all rejected: sphericity 15, fat 13, outside gland 5, extent 3;
    sphericity 0.38-0.64). TRAIN has 0 hyper-encase lesions in NC and Venous, 2 in Arterial; 0-2 cyst-encase per phase.
    The 2k plan still allocates 11 Arterial hyper-encase and 16 cyst-encase slots (from p(class | phase, grade)); they
    are likely to be rejected. Decision needed (e.g. a grade-specific sphericity floor); no TRAIN cell supports one.
    Superseded 2026-12-04: sphericity is now TRAIN q5 per class x grade with phases
    pooled; hyper-encase and cyst-encase have < 10 TRAIN lesions, so the grade q5 over all classes (0.486) is used.
25. Seed region vs touch target: a slot whose drawn region cannot hold a seed at the C6 seed distance from the target
    vessel is rejected on every host (`no_seed_candidate`). TRAIN abut_SMA has 1 of 44 located lesions in the tail
    (about 2 % of abut_SMA slots, 3 of 150 in the 2k plan); the generator cannot grow such a lesion from a tail seed.
    Superseded 2026-12-04: the region is redrawn among the host's seed-feasible regions with the TRAIN shares (logged).
26. Intrinsic core depth 0.99 level (D = 5.59 mm) and the >= 20-voxel core floor; classes without >= 10 blur-free
    cores in a phase are not generated there (hypo NC, hyper NC / Arterial, cyst Arterial).
27. Image-statistic and class-definition QC are gated only where TRAIN has >= 10 lesions in the same class x phase
    x size bin; tiny lesions of most classes are therefore report-only.
28. Grow time cap 3600 s (operational CHOICE).
29. Evaluation geometry (`fieldca.io.grid`): the CT grid is the reference. A prediction on another grid with the
    same orientation is resampled nearest-neighbour; a label whose header disagrees with its CT but whose shape
    matches is used as written and flagged (PanTS official eval: 9 normals, label headers flipped / origin 0; voxelwise
    pancreas Dice of the prediction 0.77-0.90 as written vs <= 0.37 after any flip, so a world-space resample would
    misalign them). The 2026-12-02 official eval was not rerun.
30. FOV margin max(5 mm, 2 slices) is a physical rule; 4.6 % of REAL TRAIN lesions sit within it (truncated real labels)
    and are not reproduced.
31. Fat-side edge 1.8 / -0.4 mm: calibrated on 3 synthetic smoke cases; the measured width stays above the TRAIN CI at
    every sigma_f >= the PSF floor (fat-weight blending with the pancreas side). Rechecked on the pilot.
32. Field interior parameters (kappa, sig_r, ell) chosen on 2 scored smoke cases; descriptors barely depend on them
    (host low-pass dominates the ACF, as the lead's prototype found). Rechecked on the pilot.
33. Tiny cysts: the forward model (blur-free intrinsic about 11 HU, single edge model) renders NC tiny cysts at an image
    median of about 26 HU against a TRAIN NC tiny-cyst HU_med q5-q95 of -12.6..18.0 (n 53): real tiny cysts look less
    blurred than the single edge model predicts. Part of this is selection: the TRAIN cyst class is assigned from the
    image (frac_lt20 >= 0.5), so a TRAIN tiny cyst has HU_med < 20 by definition, and a blurred tiny fluid lesion whose
    image median is 26 HU would be classed iso / hypo by the same rule. Venous tiny cysts have no TRAIN size bin (n 0).
    Decision needed (a size-conditioned edge fit on TRAIN tiny lesions, or accept that such slots fail the class rule);
    the QC gate is not loosened.
34. **Contact slots rejected under the TRAIN mask limits** (smoke v3, 2026-12-04; every grown mask that reached its
    volume): abut_CA hyper Ven 22 masks, sphericity >= 0.688 met by 2 (median 0.41), fat <= 0.285 by 9 (median 0.30);
    abut_veins hyper Ven 26 masks, sphericity met by 0 (median 0.43); encase_CA iso NC 27 masks, sphericity >= 0.491 met by
    0 (median 0.37); encase_SMA hypo Art 13 masks, 6 meet fat and sphericity, then rejected by depth (emax 84 deg) or the
    detached-cuff gate; encase_veins iso Ven 27 masks, 12 meet fat and sphericity, then rejected by depth (emax 122-178,
    encase needs > 180) or contact length (56-76 > 52 mm). All five slots hit the 3600 s cap or ran out of hosts. The field-CA
    masks around vessels are less round than TRAIN lesions of the same class x grade, which the TRAIN limits now detect.
    The fat-fraction limit compares host fat under the synthetic mask with residual fat inside REAL tumour images; these
    are not the same quantity (the pre-lesion fat under a real tumour is not observable, the same reason the outside-gland
    limit was dropped), while the rendered fat-in-label check (TRAIN q95 0.060) is the TRAIN operator on the image.
    Decision needed: (a) keep the limits and accept that these paths do not run, (b) a growth change that produces rounder
    masks for hyper and encasing lesions (no TRAIN-fitted parameter exists yet), (c) the fat-under-mask limit replaced by
    the rendered fat-in-label check only. Nothing was loosened.
35. Field interior seed: the growth seed of a contact lesion lies near the vessel side; with t_end scaled by the max
    inscribed radius the KPP front from an eccentric seed covers only part of the lesion (smoke v3b abut_SMA hypo:
    median u 0.11; centred lesions 0.85-0.90). Reported, not changed (spec: fixed time scaled by r_max).
36. Realism reference: the official PanTS weights are fold_all, trained on all PanTS TRAIN, so REAL TRAIN lesions (and the
    synthetic hosts) are seen-in-training cases; detection / Dice / p on them is not a realism reference. Options under
    decision by the user: an external public set (MSD Task07 Pancreas), or aggregated detection on TEST (touches TEST).
    Until then: synthetic arm vs synthetic arm only.
37. `compose_c7 intrinsic_on='core'` (default from 2026-12-03, repo copy field_ca_repo_v3c): the intrinsic target is set
    on the TRAIN operator's voxel set (depth >= D); lesions with < 20 such voxels keep the whole-label rule. Renders before
    this date (smoke_v3, smoke_v3b, pilot_v3p, pilot_v3p_field) used the whole-label rule ('whole_label' reproduces them).
38. Intrinsic-to-image transfer for iso (and the tiny-lesion edge): the drawn intrinsic marginal does not reproduce the
    TRAIN iso image distribution (pilot: 5 of 6 iso lesions outside the TRAIN size-bin q5-q95; 3 darker, 2 brighter). Decision
    needed between P1 and P1b; nothing loosened. 2026-12-03: the image-level target (section 7, item 41) now sets the class
    operator directly (pilot iso / hypo within 0.2 HU of the draw); P1 / P1b remain open for the intrinsic profile inside
    the label (which the image target leaves to the edge model).
39. No-holes rule (USER RULE): "filled tumour hull" is read as 3D holes plus per-axial-slice 2D holes (the QC operator), not
    a convex hull or a morphological closing; islands are removed by keeping the largest 26-connected component; non-gland
    host labels (e.g. 14, 25 seen in TRAIN holes) are absorbed under `check_edit(extra_ok)`. State if a different reading is
    meant. TRAIN violates the rule in 6.0 % of lesions (descriptor only).
40. **Thick slices excluded (no z partial-volume model yet)**. `compose_c7` computes the occupancy o from the 3D signed
    distance with the TRAIN edge sigma (about 1.8 mm) and applies no slice-sensitivity profile; on thick slices the lesion's
    first and last slices therefore show full contrast, while a real thick slice averages over its thickness (lead visual
    QC: pilot S0007_PanTS_00000989 8.0 mm, smoke_v3b S0003_PanTS_00000795 7.0 mm). Until a z-PV model exists, hosts with
    slice spacing > 3 mm (`params.MAX_HOST_Z_MM`) are excluded from the plan pool, and QC fails any case on such a host
    (`host_z_ok`, hard). Counts (hosts/HOSTS.json): 81 of the 787 hosts with a recorded z spacing are > 3 mm (116 have none);
    eligible 29 of 517 (NC 9, Art 12, Ven 8); plan pool (eligible, pancreas fat <= 0.15) 24 of 357 (NC 7, Art 10, Ven 7).
    The PV model needs one parameter that is not known yet: where inside the end slab the true lesion end lies (equivalently
    the end-slice contrast fraction). Proposal: measure it on REAL TRAIN lesions on > 3 mm slices, end-slice (ring - HU) /
    (ring - central-slice HU), then average the fine-z occupancy over the slice (box SSP) with that end position.
41. Image-level target (section 7, "Image-level target"): the draw is restricted to the TRAIN cell's q5-q95 (the QC gate
    range); an unrestricted draw would give PIT ~ U(0, 1) on the whole cell but put 10 % of slots outside the gate. The
    solve reverses the "intrinsic only" forward-model decision where the implied intrinsic stays inside the TRAIN core
    range. State if the tails should be drawn too.
42. Tiny cysts cannot reach the TRAIN image HU: the occupancy inside a 0.1-0.4 ml label is about 0.6 (PSF and label offset
    of the 5-35 ml edge fit), so even the TRAIN core q5 leaves the label median 20-73 HU against TRAIN tiny-cyst HU_med
    -12.6..18 (NC). This is a label = image extent failure (the lesion does not fill its mask), not a contrast problem.
    Proposal P2 (size-conditioned label-to-edge fit on TRAIN tiny lesions) addresses it; nothing loosened.
43. Boundary-rim placebo (`fieldca.calib.boundary_rim`): "shifted masks at 10/15/20 mm" is read two ways and both are
    used (translation by 10/15/20 mm, and by the lesion extent + 10/15/20 mm). With the >= 50 % gland and >= 5 mm
    from-any-lesion rules only 3 % of candidates are accepted (gland < 50 % and self-proximity dominate), so 125 of 355
    lesions have a placebo and the paired CIs are wide (Art n 25). A looser rule (e.g. gland-axis directions or >= 30 %
    gland) was not used; state if wanted. The placebo has no step, so it does not control for blur of the step; the
    blur-expected rim from the TRAIN edge fit (sigma 1.77, x0 -1.47 mm, fitted on 5-35 ml enhanced lesions) is reported
    beside it.
44. Synthetic fat / vessel-facing boundary layer is darker than real (pilot iso -15 to -41 HU vs TRAIN median NC -3.5,
    Ven -8.0; hypo Art -41). This is the visible synthetic contour on the fat side; the parenchymal interface matches
    TRAIN. Proposal P8; nothing changed.
45. Fluid exclusion dropped in every phase (option (i)); fluid is excluded only through labels. A synthetic solid lesion
    may therefore grow over unlabelled low-HU host fluid; this is reported per case (`label_host_below20_frac`), not gated.
46. P7 is contact-only. TRAIN also shows dilatation without labelled contact (P 0.15-0.24 vs null 0.05; 2-5 mm from the
    duct about 0.45 in Venous), which the generator does not reproduce. Not changed without a decision.
47. Surface tension lambda 4.0 is the edge of the fitted grid; large synthetic masks are inside TRAIN q5-q95 but their median
    rough_oc (0.074) is about 3x the TRAIN median (0.023).
48. P8: the synthetic fat / vessel-facing inner rim (-13 to -49 HU vs TRAIN -3.5 to -14) is not corrected by any fat-side
    edge (sigma_f, x0_f) on the grid; V3_EDGES unchanged; cause open.
49. Stage-C support rule: Venous synthetic lesions border unlabelled host tissue on 0.28-0.61 of their surface vs TRAIN
    0.16, and the fat-facing inner rim got darker; P6 (edge softness) not implemented because the synthetic edge_grad excess
    may come from this fat-side rim rather than from the parenchymal transition (cause ambiguous, decision needed).
