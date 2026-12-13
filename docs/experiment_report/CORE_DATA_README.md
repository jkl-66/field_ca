# Core Data Paths For Training

This note records the current PanTSMini local data paths for training-time configuration.

Do not hardcode these paths into source code. Fill them in config files, CLI args, or environment variables.

## Downloaded dataset path

- PanTSMini root (downloaded): `/groups/bodymaps/hjin37/data/PanTSMini`

## Label dataset path

- PanTSMini label archive: `/groups/bodymaps/hjin37/data/PanTSMini_Label.tar.gz`
- PanTSMini label unpacked root: `/groups/bodymaps/hjin37/data/PanTSMini_Label_unpacked`

## Related cache path (for download and resume)

- Hugging Face cache root: `/groups/bodymaps/hjin37/data/.cache/huggingface`

## Existing CSV paths used by local pipelines

- Train CSV: `/groups/bodymaps/Data/PanTS_train.csv`
- Test CSV: `/groups/bodymaps/Data/PanTS_test.csv`

## Training-time fill-in checklist

1. Set dataset root to the PanTSMini local path.
2. Set label root to the PanTSMini label unpacked path.
3. Set split CSV paths (train/test) from this document.
4. Keep paths in config or launch scripts, not in Python modules.

## Example usage (CLI)

```bash
python your_train_entry.py \
  --data_root /groups/bodymaps/hjin37/data/PanTSMini \
  --label_root /groups/bodymaps/hjin37/data/PanTSMini_Label_unpacked \
  --train_csv /groups/bodymaps/Data/PanTS_train.csv \
  --test_csv /groups/bodymaps/Data/PanTS_test.csv
```

## Example usage (environment variables)

```bash
export PANTS_DATA_ROOT=/groups/bodymaps/hjin37/data/PanTSMini
export PANTS_LABEL_ROOT=/groups/bodymaps/hjin37/data/PanTSMini_Label_unpacked
export PANTS_TRAIN_CSV=/groups/bodymaps/Data/PanTS_train.csv
export PANTS_TEST_CSV=/groups/bodymaps/Data/PanTS_test.csv
```

Update this file if paths change on cluster storage.
