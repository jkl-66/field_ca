# The only configuration of this folder: dataset and output locations on bodymaps (Discovery). Sourced by every script.
PB_NPZ_DIR=/groups/bodymaps/Data/AbdomenAtlas3.0MedformerNpz   # <ID>.npz (image) + <ID>_gt.npz (42 mask channels)
PB_TRAIN_CSV=/groups/bodymaps/Data/PanTS_train.csv             # official PanTS training cases, column "BDMAP ID"
PB_TEST_CSV=/groups/bodymaps/Data/PanTS_test.csv               # official PanTS test cases (never used for training)
PB_WORK=/groups/bodymaps/hjin37/pants_benchmark                # everything that is written: data, environments, logs, weights
