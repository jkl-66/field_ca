"""fieldca: field-CA pancreatic tumour synthesis with TRAIN-calibrated priors, QC and evaluation.
Subpackages: field (CA engine), place (slot plan, growth, contact, narrowing, acceptance), render (DiffTumor texture, compose,
edge model), qc (label = image extent and render gates), calib (TRAIN prior measurement), metrics (contact / angle / patient-level),
train (fine-tune code), io (case layout, manifests). All locations come from configs/site.yaml (fieldca.site)."""
__version__ = '0.1.0'
