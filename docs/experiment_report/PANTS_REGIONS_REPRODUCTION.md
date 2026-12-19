# PanTS 28-region reproduction

The 28 outputs are independent foreground regions (sigmoid, no background
output). Region 17 is the union of source IDs 17, 18, 19, 20, 21, and 28.
Regions 18–21 and lesion region 28 still have separate outputs.

## Deployment and job order

The scripts in `slurm_fixed/pants_regions/` are snapshots of the cluster jobs.
Deploy these files into the corresponding runtime locations (or adapt the
cluster paths and Slurm settings first):

| Source directory | Destination relative to `repro_fieldca/models/` |
|---|---|
| `slurm_fixed/pants_regions/genesis/` | `genesis/regions/` |
| `slurm_fixed/pants_regions/suprem/` | `suprem/regions/` |
| `slurm_fixed/pants_regions/unetpp/` | `unetpp/` |
| `slurm_fixed/pants_regions/common/eval_raw.sh` | `uniseg/eval_raw.sh` |

These snapshots expect the `field_ca` checkout beside `repro_fieldca`, the
existing model environments, and authorized access to PanTS and the external
pretrained weights. Initialize the relevant submodules and apply the existing
[`cache_dataset.patch`](../../pants_benchmark/models/suprem/cache_dataset.patch)
to SuPreM once if it is not already applied. Create any Slurm output directories
before submitting jobs.

1. Run Genesis `regions.sbatch prepare` to create the RAS, 1.5 mm labels against
   the existing SuPreM CT cache. Submit `shared_regions.sbatch publish` after
   preprocessing succeeds; this verifies all 9,000 training cases and publishes
   the shared manifest. The observed run selected 900 cases for the RAM cache.
2. After publication, run Genesis `shared_regions.sbatch train` with one A100,
   16 CPUs, 160 GB host RAM, and a five-day time limit. It uses the original
   training loop and a new 28-output head. The standalone trainer in
   `train_regions.py` is retained for its preparation stage, not as the active
   Genesis training entry point.
3. SuPreM `train.sbatch` uses the same manifest and a new 28-output head with
   the supervised backbone. It targets 100 epochs at 4,500 batches per epoch.
4. UNet++ uses its separate Task902 preprocessing pipeline. Submit its
   preprocessing, training, test array, and evaluation in order with successful
   completion dependencies. Pass the test array job ID to `regions_eval.sbatch`.

## Completed checkpoint evaluations

These are **three-class** checkpoints evaluated on the same 901-case official
test split; they are not results from the new 28-region runs. All three runs
produced 901 predictions. See the [metric definitions](../../pants_benchmark/docs/METRICS.md).

| Checkpoint | P-Sen | T-Sen | Spe | AUC | DSC |
|---|---:|---:|---:|---:|---:|
| SuPreM epoch 100 | 54.3% | 73.5% | 90.0% | 0.835 | 47.2% |
| SuPreM epoch 114 | 48.3% | 40.4% | 99.1% | 0.739 | 25.4% |
| Genesis epoch 67 | 2.6% | 0.7% | 100% | 0.513 | 0.30% |

P-Sen and Spe are reported at the operating point closest to 90% specificity,
which was not attainable for every checkpoint. SuPreM epoch 114 had lower
training loss than epoch 100 but worse test lesion Dice.