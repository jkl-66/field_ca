# External assets

Nothing below is in the repository. Each file has a default location under `roots.data_root` (README "Run"; override with
`inputs.<key>`) and is checked by preflight (`scripts/launch.sh`) and by `scripts/difftumor_fetch.py --check`. All files are
downloaded as published; none is built.

| site key | file | used by | where from | pinned | licence |
|---|---|---|---|---|---|
| `difftumor_source` (`difftumor/source`), `difftumor_diffusion` (`difftumor/assets/pancreas_noearly.pt`) | DiffTumor source tree (17 files used, pinned in `fieldca/render/difftumor_manifest.py`) + diffusion weights (290 156 765 bytes) | render stage (texture) | source: GitHub `MrGiovanni/DiffTumor` at commit `ad45fb4e8bbec94105938e69deaca62fd6812c0c` (each file checked by git blob sha1); weights: Hugging Face `MrGiovanni/DiffTumor`, revision `089ba0f3f94a7858603a55106791d7d977d7bc0b`, `DiffusionModel/pancreas_noearly.pt` | sha256 `185239c5...9a3f` | CC BY-NC-ND 4.0 (the source `LICENSE`, © The Johns Hopkins University): non-commercial, no redistribution of modified versions. The repo does not copy or modify the source; it imports it from this path |
| `difftumor_autoencoder` (`difftumor/weights/AutoencoderModel.ckpt`) | `AutoencoderModel.ckpt` (242 617 007 bytes) | render stage | Hugging Face `MrGiovanni/DiffTumor`, `AutoencoderModel/AutoencoderModel.ckpt` | sha256 `be836398...ffed` | as DiffTumor (CC BY-NC-ND 4.0) |
| `difftumor_vgg` (`torch_cache/hub/checkpoints/vgg16-397923af.pth`) | `vgg16-397923af.pth` | loaded by the DiffTumor source through `torch.hub` (offline) | torchvision model zoo, `https://download.pytorch.org/models/vgg16-397923af.pth` | sha256 `397923af...a5bf0` | torchvision is BSD-3-Clause; the weights are ImageNet-trained, so check the ImageNet terms for your use |
| `torch_home` (`torch_cache`) | a directory whose `hub/checkpoints/vgg16-397923af.pth` is (a link to) `difftumor_vgg` | set as `TORCH_HOME` by `fieldca.render.difftumor_assets` | created by `difftumor_fetch.py` | the link must resolve to `difftumor_vgg` | n/a |
| `official_model` (`pants_official/model`) | official PanTS nnU-Net model folder (plans, dataset.json, fold_all/checkpoint_final.pth) | fine-tuning base, official inference, 28-class label round trip | Hugging Face `edomerli/nnUNet-PanTS-regions`, revision `4237bf85e3c768c5c699119462b995e00ac5bb12` | checkpoint sha256 `ab7df5e5...199c` | MIT (model card) |
| `official_code` (`pants_official/code`) | the nnU-Net fork with `nnunetv2/custom_code` (trainer `nnUNetTrainer_onlyMirror01_PanCrop`) | fine-tuning, inference | GitHub `edomerli/nnUNet-PanTS-regions` at commit `24a7ab3ff773c7e7dbeab2e5a574329b118810fe` (`scripts/pants_official_fetch.py`) | commit; `nnunetv2/custom_code` must exist | Apache-2.0 (its `LICENSE`) |
| `pants_metadata`, `pants_images`, `pants_labels` | official PanTS `metadata.xlsx`, CT, `combined_labels.nii.gz` | hosts, calibration | PanTS dataset release (see docs/HOSTS.md) | path only | the dataset's own terms; not restated here |

For a new site: `python scripts/difftumor_fetch.py --fetch` (DiffTumor source, both weight files, VGG16, the `torch_home`
link), then `python scripts/pants_official_fetch.py --fetch` (official model, 0.8 GB, from Hugging Face at the pinned revision,
sha256-checked; the code fork from GitHub at the pinned commit; `HF_ENDPOINT` selects a mirror), then run the preflight
(`bash scripts/launch.sh --site ... --out RUN --pilot --finetune --dry-run`).

Licence note (flagged): DiffTumor is CC BY-NC-ND 4.0. Using it to generate training images for non-commercial research
is what it was released for; whether synthetic images made with it may be redistributed is a question for the licence
holder, not answered here.
