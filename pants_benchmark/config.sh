# The only configuration of this folder (bodymaps, Discovery). The data paths are those of docs/experiment_report/CORE_DATA_README.md.
PB_DATA_DIR=/groups/bodymaps/hjin37/data/PanTSMini             # downloaded PanTSMini: PanTS_<ID>/ct.nii.gz, extracted or still as .tar.gz
PB_TRAIN_CSV=/groups/bodymaps/Data/PanTS_train.csv             # used for the split only if it lists PanTS_ ids (it lists BDMAP_ ids,
PB_TEST_CSV=/groups/bodymaps/Data/PanTS_test.csv               #   another numbering); otherwise the official PanTS split is used
PB_WORK=/groups/bodymaps/hjin37/pants_benchmark_PanTSMini      # everything that is written: data, environments, logs, weights
