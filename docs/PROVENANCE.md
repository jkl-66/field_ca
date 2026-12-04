# Provenance

Each package file was produced from the legacy experiment scripts by exact, asserted text edits (tools in the coordinator workspace, not shipped). Function bodies are verbatim; only file locations, imports and the listed items changed. sha256 = legacy source at port time.

| package file | legacy source (relative to the old experiment tree) | sha256 (first 16) | edits |
|---|---|---|---|
| `fieldca/field/engine/field_ca_v3.py` | `field_synth185_20261105/code/final_ca/legacy_reference/archive/source_v8/source/ca/field_ca_v3.py` | `97132a1bee25d44a` | byte-identical copy |
| `fieldca/field/engine/support_categorical_v1.py` | `field_synth185_20261105/code/final_ca/legacy_reference/archive/source_v8/support_categorical_v1.py` | `47a5ea268f0483f7` | byte-identical copy |
| `fieldca/field/engine/calibration/calib_pants_best_v3.json` | `field_synth185_20261105/code/final_ca/legacy_reference/archive/source_v8/calibration/calib_pants_best_v3.json` | `c1ce0cdfc3417299` | byte-identical copy |
| `fieldca/field/engine/calibration/calib_shape_v3.json` | `field_synth185_20261105/code/final_ca/legacy_reference/archive/source_v8/calibration/calib_shape_v3.json` | `6dfdeeaab01c7434` | metadata field "engine" (an absolute path) replaced; knobs unchanged |
| `fieldca/field/field_wrap.py` | `field_synth185_20261105/code/final_ca/field_wrap.py` | `23af44302170492e` | engine directory moved to fieldca/field/engine (sha256 pins unchanged) |
| `fieldca/place/params.py` | `research_8h_20261111/GEN_V8_20261128/synth_v8.py` | `605d45a7efa644f7` | constants block; v4 duct + v3 QUOTA tables dropped (unused by v8); paths -> site.inp |
| `fieldca/place/plan.py` | `research_8h_20261111/GEN_V8_20261128/synth_v8.py` | `605d45a7efa644f7` | source_sha256 now hashes fieldca/place/params.py (the constants), not the monolithic script |
| `fieldca/place/grow.py` | `research_8h_20261111/GEN_V8_20261128/synth_v8.py` | `605d45a7efa644f7` | angle_sdf / field_wrap imported from the package; duct-slot branch (synth_v4, unused by v8) replaced by an error |
| `fieldca/place/summary.py` | `research_8h_20261111/GEN_V8_20261128/synth_v8.py` | `605d45a7efa644f7` | - |
| `fieldca/render/compose.py` | `research_8h_20261111/GEN_V8_20261128/synth_v8.py` | `605d45a7efa644f7` | - |
| `fieldca/render/difftumor.py` | `research_8h_20261111/GEN_V8_20261128/synth_v8.py` | `605d45a7efa644f7` | device argument (default cuda = original behaviour; cpu changes the DDIM noise draw); adapter = fieldca.render.difftumor_assets; duct lumen render (synth_v4) removed |
| `fieldca/render/edge.py` | `research_8h_20261111/GEN_V8_20261128/synth_v8_edge.py` | `611d40f7c4a539b8` | synth_v8 import replaced by package modules (same objects); __main__ moved to scripts/synth_v8.py (edge sub-command) |
| `fieldca/metrics/angle_metrics.py` | `panvasc_ab_20261101/test_eval/angle_metrics.py` | `1a1f21b02cad3cee` | verbatim |
| `fieldca/metrics/angle_sdf.py` | `research_8h_20261111/GEN_V4_20261122/eval/angle_sdf.py` | `64bb9460d3c13c2d` | angle_metrics imported from the package |
| `fieldca/metrics/arc_ray.py` | `research_8h_20261111/GEN_V4_20261122/eval/arc_ray.py` | `8dd6a4db43c1a53b` | paths -> site |
| `fieldca/metrics/arc_sdf.py` | `research_8h_20261111/GEN_V4_20261122/eval/arc_sdf.py` | `f1635caa4a1f2a3d` | paths -> site |
| `fieldca/metrics/contact_tol.py` | `research_8h_20261111/GEN_V9_TUBE_20261201/contact_tol.py` | `c2cc9d87a14c7178` | imports/paths -> package/site; __main__ moved to scripts/eval_contact.py |
| `fieldca/metrics/ref_metrics.py` | `research_8h_20261111/GEN_V5_20261123/ref_metrics_c6.py` | `350c87583d131e79` | paths -> site; outputs under work_root/ftres |
| `fieldca/metrics/refspec.py` | `research_8h_20261111/GEN_V5_20261123/refspec.py` | `8cb199da71e3aa5c` | input file from argv |
| `fieldca/metrics/final_eval.py` | `research_8h_20261111/GEN_V5_20261123/final_eval.py` | `aea32921daa0af8c` | paths -> site |
| `fieldca/metrics/final_metrics.py` | `research_8h_20261111/GEN_V5_20261123/final_metrics.py` | `293dbae4f150be84` | paths -> site; outputs under work_root/ftres |
| `fieldca/calib/prior_encase.py` | `research_8h_20261111/GEN_V4_20261122/eval/prior_encase.py` | `76ccae1eefb46561` | paths -> site |
| `fieldca/calib/prior_encase_report.py` | `research_8h_20261111/GEN_V4_20261122/eval/prior_encase_report.py` | `9a6ca3cac55de6e5` | verbatim |
| `fieldca/calib/stations.py` | `research_8h_20261111/GEN_V9_TUBE_20261201/tube_gate_v2.py` | `d794f970c3df6232` | stations() only |
| `fieldca/calib/cuff_analysis.py` | `research_8h_20261111/GEN_V9_TUBE_20261201/cuff_analysis.py` | `8910a313e139a13b` | paths -> site; syn mode takes an optional MANIFEST.json (argv[6]) |
| `fieldca/calib/cuff_summary.py` | `research_8h_20261111/GEN_V9_TUBE_20261201/cuff_summary.py` | `615863d8b2eeead7` | input dir from argv |
| `fieldca/calib/host_phase.py` | `research_8h_20261111/SYNTH_V3_20261120/host_phase.py` | `c30dd92d8daf827e` | paths -> site; output from argv |
| `fieldca/calib/psf_fit.py` | `research_8h_20261111/GEN_V8_20261128/psf_fit_v8.py` | `67aee91cfb147215` | manifest loaded lazily from site (edge() is imported by QC without touching data) |
| `fieldca/qc/extent2.py` | `research_8h_20261111/GEN_V8_20261128/qa_extent2_v8.py` | `17fd3b7243cd748f` | paths -> site |
| `fieldca/qc/psf_measure.py` | `research_8h_20261111/GEN_V8_20261128/psf_measure_syn.py` | `172203da3b27bcc9` | psf_fit imported from the package |
| `fieldca/qc/vessel_fat.py` | `research_8h_20261111/GEN_V8_20261128/vessel_fat_ref_v8.py` | `f13ab9ceec083f36` | paths -> site |
| `fieldca/qc/host_band.py` | `research_8h_20261111/GEN_V8_20261128/host_band_v8.py` | `0ff5949a6b588c44` | paths -> site |
| `fieldca/qc/accept.py` | `research_8h_20261111/GEN_V8_20261128/accept_v8.py` | `3f60e49c529bbe13` | verbatim |
| `fieldca/qc/render_gate.py` | `research_8h_20261111/GEN_V8_20261128/build_v8_root_edge.py` | `10d3ebb71aa1e40a` | QC constants + qc_fail |
| `fieldca/train/legacy/train_panvasc.py` | `panvasc_ab_20261101/train_panvasc.py` | `bea692ecfa918a75` | REPO -> site.inp("nnunet_repo") |
| `fieldca/train/legacy/prepare_panvasc.py` | `panvasc_ab_20261101/prepare_panvasc.py` | `3705d7c91cdb3bed` | REPO -> site.inp("nnunet_repo") |
| `fieldca/train/legacy/train_ft.py` | `research_8h_20261111/GEN_V5_20261123/train_ft.py` | `aa561a370481cecc` | train_panvasc imported from the package |
| `fieldca/train/legacy/launch_ft.py` | `research_8h_20261111/GEN_V5_20261123/launch_ft.py` | `b239bce87a00262c` | paths -> site; sibling scripts from the package |
| `fieldca/train/legacy/build_root.py` | `research_8h_20261111/GEN_V8_20261128/build_v8_root_edge.py` | `10d3ebb71aa1e40a` | paths from argv/site; QC gate from fieldca.qc.render_gate |
| `fieldca/render/difftumor_assets.py` | `research_8h_20261111/renderer_source/pilot_native_adapter.py` | `03e31623fcdc6095` | constants + 4 functions; locations from site |
| `fieldca/metrics/interface.py` | `research_8h_20261111/GEN_V4_20261122/eval/interface_viz.py` | `a99b0d1036fd5de0` | contact_wall + metrics only (panels/meshes omitted); SRC set by the caller |
