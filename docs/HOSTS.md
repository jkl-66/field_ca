# Hosts and case ids

## Official PanTS metadata
`inputs.pants_metadata` is the official `metadata.xlsx` from the BodyMaps/PanTSMini dataset repository (the PanTS
GitHub README lists it at the dataset root next to ImageTr / ImageTe / LabelTr / LabelTe). Sheet `PanTS_metadata`,
headers (verbatim): `PanTS ID`, `shape`, `spacing`, `ct phase`, `sex`, `age`, `manufacturer`, `manufacturer model`,
`study type`, `site`, `site detail`, `site nationality`, `study year`, `tumor?`, `structured report`.
`fieldca.io.pants_metadata` reads it with the standard library (no Excel package) and also accepts a CSV export
(`BDMAP ID` + `number of pancreatic lesion instances` variant). In the copy used here (9 901 rows): `tumor?` is `0`/`1`
(8 824 / 1 077); `ct phase` is Non-contrast 4 485, Venous 2 897, Arterial 2 450, Delay 68, missing 1.

## Split
Official: PanTS-tr = `PanTS_00000001`..`PanTS_00009000`, PanTS-te = `PanTS_00009001`..`PanTS_00009901`.
`pants_metadata.is_test()` encodes the test range; host selection, calibration and fine-tuning refuse test ids.

## Host rule (`fieldca.gen.hosts`)
1. TRAIN id, `tumor?` = 0 (TRAIN: 8 074 tumour-free cases).
2. A label (`LabelTr/<id>/combined_labels.nii.gz`) and CT exist. Cases without a label are listed as image-only and never
   used: no label is invented. (On the development cluster only PanTSMini ImageTr 1-1000 is present: 903 tumour-free
   TRAIN cases with label and CT, phases Non-contrast 603 / Arterial 207 / Venous 93.)
3. Label checks: no lesion voxel (28), gland 17-20, aorta 3, CA 5, SMA 26 and veins 27 present; CT and label on one grid.
4. Descriptors recorded per host (metadata phase, aorta / pancreas HU, pancreas fat fraction, slice thickness, gland
   volume).
5. Phase check: the metadata `ct phase` is the phase. A host whose aorta median HU contradicts it
   (`pants_metadata.hu_phase_flag`: Non-contrast with aorta >= 100 HU, or a contrast phase with aorta < 100 HU) gets
   status `PHASE_HU_DISAGREES` and is not used. In the first 80 TRAIN healthy cases 27 of 80 were flagged (26 of 53
   "Non-contrast"; see docs/DESIGN.md section 3).
The generator applies the C6 host rule (pancreas fat <= 0.15), splits every geometry quota by the TRAIN tumour-lesion
phase mix and takes hosts only from the slot's phase (docs/DESIGN.md section 5).

## Reuse cap
A host can be the first choice of at most `ceil(host_cap_factor * N_slots / N_hosts)` slots (config `host_cap_factor`,
default 2, at least 2). Fallback hosts (after rejections) can exceed it during growth; export enforces the cap and sends
the excess to `rejected/` (metadata). The host list, the cap and the realised use per host are in `MANIFEST.json`.

## Synthetic case id
`SYN_<category>-<subcategory>_<PanTS_000xxxxx>_<k>`: category = geometry cell (`none_tiny`, `abut_SMA`, `encase_veins`, ...),
subcategory = attenuation class (`hypo`, `iso`, `hyper`, `cyst`), then the host id and a counter per (category,
subcategory, host).
