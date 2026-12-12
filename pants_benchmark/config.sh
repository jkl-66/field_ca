# The only configuration of this folder (bodymaps, Discovery). One absolute path; everything else is relative to it.
# Directory convention: docs/experiment_report/README.md; data paths: docs/experiment_report/CORE_DATA_README.md.
PB_BASE=/groups/bodymaps/hjin37                                # working root

PB_DATA_DIR=$PB_BASE/data/PanTSMini                            # downloaded PanTSMini: PanTS_<ID>/ct.nii.gz, extracted or still as .tar.gz
PB_NIFTI=$PB_BASE/data/PanTSMini_nifti                     # prepared cases, shared by all models: {Tr,Te}/<ID>/ct.nii.gz + label.nii.gz
PB_WORK=$PB_BASE/repro_fieldca/pants_benchmark                 # everything else that is written: environments, logs, weights, results
PB_TRAIN_CSV=$PB_BASE/../Data/PanTS_train.csv                  # /groups/bodymaps/Data. Used for the split only if it lists PanTS_ ids
PB_TEST_CSV=$PB_BASE/../Data/PanTS_test.csv                    #   (it lists BDMAP_ ids, another numbering); otherwise the official split
