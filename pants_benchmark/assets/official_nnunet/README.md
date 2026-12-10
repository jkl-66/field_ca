# Official PanTS nnU-Net release files

Source: Hugging Face `edomerli/nnUNet-PanTS-regions`, revision `4237bf85e3c768c5c699119462b995e00ac5bb12` (MIT licence per the model card).

| File | sha256 of the released file | Change here |
|---|---|---|
| `plans.json` | `291a0aaeeea0d2cda6efc642678812c99697dcbda1f712d80bd3e5dcc3eab5c1` | none |
| `dataset_fingerprint.json` | `31029808aad5d925eda6e580f8ab515b3618d5918301c93342b62b5a36738035` | none |
| `dataset.json` | `ae5d5f3f4f8b4de41f37ff8fe35149ff2b783b25e2d41b57f01e6b3320113104` | the contact field (`converted_by`) was removed; labels, regions and all other fields are unchanged |

`models/nnunet/use_official_plans.py` installs `plans.json` and the fingerprint so that preprocessing, network topology and
intensity normalisation are identical to the official model. `data/build_nnunet_raw.py` writes `dataset.json` with
`numTraining` set to the number of converted training cases.
