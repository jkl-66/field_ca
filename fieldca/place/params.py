"""Generator constants of synth_v8 (C6), verbatim from GEN_V8_20261128/synth_v8.py (built by make_v8.py from synth_v4.py).
Only file locations come from configs/site.yaml. See docs/DESIGN.md for the source of every value."""
from fieldca import site as _site

# legacy planner (fieldca.place.plan) host list; the C7 path uses <work_root>/hosts/HOSTS.json built by `generate.py hosts`
HOSTS = _site.inp('host_manifest') if (_site.cfg().get('inputs') or {}).get('host_manifest') else _site.work('hosts', 'HOSTS.json')
VERSION = 'synth_v8-encase-narrow-20261128'
DUCT = 21

PANC = (17, 18, 19, 20)
VESSEL = {'CA': 5, 'SMA': 26, 'vein': 27}
VASC_PROTECT = (3, 5, 22, 26, 27)
AORTA, TUMOUR = 3, 28
# ---- v8: encasement with calibre narrowing ---------------------------------------------------------------------------
ENCASE_PRIOR_FILE = _site.inp('encase_prior')
V8_TAU = 2.0                   # acceptance on the official primary tau (PanVasc angle_metrics docstring: default 2 mm)
V8_VNAME = {'CA': 'CA', 'SMA': 'SMA', 'vein': 'veins'}
QUOTA_V8 = [  # same structure as QUOTA; encasement over-represented on purpose (the failure mode: every model under-calls it)
    ('v8_CA_abut',     'touch', 'CA',   'abut',   (5, 35), 'tiers', {}, 20, 1),
    ('v8_CA_encase',   'touch', 'CA',   'encase', (5, 35), 'tiers', {}, 20, 1),
    ('v8_SMA_abut',    'touch', 'SMA',  'abut',   (5, 35), 'tiers', {}, 15, 1),
    ('v8_SMA_encase',  'touch', 'SMA',  'encase', (5, 35), 'tiers', {}, 15, 1),
    ('v8_vein_abut',   'touch', 'vein', 'abut',   (5, 35), 'tiers', {}, 20, 1),
    ('v8_vein_encase', 'touch', 'vein', 'encase', (5, 35), 'tiers', {}, 30, 2),
]
FAT_PANC_MM, FAT_VES_MM, HARD_HU, MAX_OUTSIDE_PANC = 5.0, 5.0, 300.0, 0.20
# mask rules m2 (2026-11-19): less tumour in fat (v4.4 had to in-paint a median 22% of large-tumour voxels),
# direct cap on fat-like voxels inside the mask, tumour must fit the DiffTumor 96 mm crop, holes filled at growth
MAX_FAT_FRAC, MAX_FAT_FRAC_ARTERY_ENCASE, MAX_EXTENT_MM = 0.15, 0.25, 76.0
MAX_HOST_PANC_FAT = 0.15     # skip fatty-pancreas hosts up front (m2 test: 'fat' was 86% of failed attempts)
TOUCH_TAU, NEAR_MM = 1.0, 3.0
ABUT_MIN_DEG = 30.0          # abutment must be a real contact, not a grazing voxel
MIN_SPH = {'touch': 0.45, 'small': 0.60, 'free': 0.55, 'duct': 0.50}   # real: 10-40 ml ~0.68, small ~0.8
MIN_SPH_ARTERY_ENCASE, MAX_OUTSIDE_ARTERY_ENCASE = 0.40, 0.35  # CA/SMA sit in fat: encasing them leaves the gland
MIN_RING_HU = 20.0           # reject fatty-pancreas hosts: a solid tumour cannot be darker than fat

# real-train references (PHASE_AUDIT_20261118, n=872; percentiles 0,5,...,100)
DELTA_Q = {
    'noncon': [-78.0, -12.0, -9.0, -7.0, -4.0, -3.0, -1.0, 0.0, 1.0, 2.0, 4.0, 5.0, 5.0, 7.0, 8.0, 9.5, 11.0, 13.0, 19.0, 29.2, 71.0],
    'weak':   [-124.0, -25.4, -16.0, -11.2, -6.9, -5.0, -1.2, 0.0, 1.0, 3.4, 5.0, 7.0, 8.8, 11.0, 13.0, 17.0, 22.8, 27.1, 32.4, 45.7, 75.0],
    'enh':    [-93.0, -19.9, -11.4, -6.0, -2.0, 0.0, 3.0, 5.0, 8.0, 9.0, 12.0, 14.5, 18.0, 20.1, 25.2, 30.0, 34.8, 41.7, 49.8, 68.9, 122.0],
}
VOL_Q = [0.0, 0.34, 0.58, 0.96, 1.26, 1.62, 2.04, 2.52, 3.12, 3.81, 4.6, 5.52, 6.25, 7.23, 8.64, 10.79,
         12.83, 16.35, 22.13, 39.1, 732.39]

TIERS = [(10, 25), (25, 60)]   # low / clear contrast (no iso tier)
HOST_PHASE_FILE = _site.inp('host_phase')   # measured aorta HU per host (host_phase.py)
MIN_AORTA, MIN_AORTA_HYPER, MAX_HOST_FAT = 100.0, 150.0, 0.15
# z partial volume (lead, 2026-12-03): compose_c7 has no slice-sensitivity model, so on thick slices the lesion's first and
# last slices show full contrast; until a z-PV model exists, hosts with slice spacing > MAX_HOST_Z_MM are excluded (plan) and
# QC fails any case on such a host (flagged, docs/DESIGN.md section 10 item 40)
MAX_HOST_Z_MM = 3.0
BODYTAIL = (17, 18, 20)
# vein contact from the body/tail must cross the fat plane around the splenic vein / SMV: pilot r1+r2 vein-abut slots
# failed on 'fat' in 81% of attempts (fat fraction 0.16-0.62), the remaining low-fat attempts over-wrapped (>180 deg)
MAX_FAT_FRAC_VEIN = 0.22
VEIN_ABUT_SEED = (0.9, 1.3)        # seed distance / r_eq for vein abut (was 0.8-1.2 for every abut)
N_HOST_ORDER, MAX_HOSTS = 24, 20   # was 14 / 12
THICK_Z_MM, THICK_WEIGHT = 2.0, 2.0  # test set is 69% 2-3 mm slices; hosts are mostly thin -> favour thick hosts

# Front surface tension of the field CA (fieldca.field.field_wrap, 2026-12-03). None = 0 = the frozen engine's own voxel
# front (TRAIN boundary roughness: synthetic large lesions rough_oc 0.35-0.47 vs TRAIN q95 0.18). The single value is to be
# fitted on TRAIN roughness by scripts/fit_surface_tension.py; until a fitted value is written here growth is unchanged.
# Stage C fit (2026-12-04, SURFACE_TENSION_FIT2.json, with SUPPORT_PHASE_RULE on; 9 slots x large / 1 ml small copy, n 36):
# lambda 0 / 1 / 2 / 4 -> large rough_oc 0.218 / 0.118 / 0.082 / 0.074 (TRAIN 0.023 [0.021, 0.025], q95 0.179), share of
# large masks inside TRAIN q5-q95 0.22 / 0.94 / 1.00 / 1.00; small 0.241 / 0.131 / 0.098 / 0.068 (TRAIN 0.086 [0.067, 0.098]).
# Fitted (minimum score) lambda 4.0 = the grid edge (grid not widened, rule: stop after two attempts); the large median stays
# above the TRAIN median CI (flagged).
SURFACE_TENSION = 4.0
# Extrapancreatic resistance added to R on growable label-0 voxels (grow.build_fields; fit: scripts/fit_extrapanc.py).
EXTRAPANC_R = 0.0
# Tiny cysts (stage C, 2026-12-04): cyst slots below the TRAIN size_bin 'tiny' boundary are not generated. The forward model
# (5-35 ml edge fit x0 -1.47 mm, sigma 1.77 mm) cannot make a 0.1-0.4 ml cyst reach the TRAIN tiny-cyst image HU (q5-q95
# -13..18 NC): pilot S0000-S0005 occupancy ~0.58, invisible (B_ARMS row 4), which breaks label = image extent; a tiny-lesion
# edge fit is not available (the TRAIN profile operator needs a core deeper than the radius of these cysts).
TINY_CYST_MIN_ML = 0.5
# Growth support (stage C, 2026-12-04; fieldca.calib.support_train on TRAIN): label-0 voxels within reach are growable up to
# the TRAIN solid-tumour 1 mm-smoothed HU q99 of the phase; the HU-based in-gland fluid exclusion is dropped (CHOICE).
# SUPPORT_PHASE_RULE False = the synth_v8 rules (fat -160..0 HU, fluid -15..25 HU excluded).
LABEL0_GROW_UPPER_HU = {'Non-contrast': 74.0, 'Arterial': 153.5, 'Venous': 162.7}
SUPPORT_PHASE_RULE = True
# P7 duct obstruction (stage C): TRAIN calibration file under the work root (fieldca.calib.support_train output); None = off
P7_CAL = 'support_train'          # site key (assets/calib/SUPPORT_TRAIN.json)
# duct-aware placement: a host's duct label is usable when its longest component spans >= this along the head -> tail axis
# (fieldca.calib.host_duct; value set from HOST_DUCT.json, DESIGN)
P7_MIN_DUCT_PATH_MM = 20.0
DUCT_LABEL = 21
# label-fill QC reference (fieldca.calib.label_fill train, relative to the work dir; stage C 2026-12-05)
LABEL_FILL_TRAIN = 'stageC/fill/LABEL_FILL_TRAIN.json'

# ---- generator profile ---------------------------------------------------------------------------------------------------
# 'v1'  the configuration pilot-tested with the DiffTumor interior (run pilot_v3p_img, 2026-12-04): growth support of
#       synth_v8 (label-0 voxels -160..0 HU raw within reach, in-gland HU fluid exclusion), no surface tension, no duct
#       obstruction, no duct-aware placement, no extrapancreatic resistance, no in-painting of low host voxels inside the
#       label, DiffTumor interior; the label-fill QC is reported but not gating; image-level delta target, no-holes
#       relabel and tiny-cyst withholding as in v3c.
# 'c'   stage C development state (support rule by phase, surface tension, P7, field interior, label-fill gate).
# Chosen by $FIELDCA_PROFILE (scripts/launch.sh exports site generator.profile); the default is this release's profile.
import os as _os
PROFILE = _os.environ.get('FIELDCA_PROFILE', 'v1')
DEFAULT_INTERIOR = 'field'
LOW_HOST_INPAINT = True
LABEL_FILL_HARD = True
def _validate_profile(profile: str) -> None:
    if profile not in ('v1', 'c'):
        raise ValueError('FIELDCA_PROFILE must be v1 or c, not %r' % profile)

# Profile settings are resolved below without module-level control flow.
def profile_settings(profile: str) -> dict:
    _validate_profile(profile)
    if profile == 'v1':
        return dict(SUPPORT_PHASE_RULE=False, SURFACE_TENSION=None, P7_CAL=None,
                    EXTRAPANC_R=0.0, DEFAULT_INTERIOR='difftumor',
                    LOW_HOST_INPAINT=False, LABEL_FILL_HARD=False)
    return dict(SUPPORT_PHASE_RULE=True, SURFACE_TENSION=True, P7_CAL=True,
                EXTRAPANC_R=None, DEFAULT_INTERIOR='field',
                LOW_HOST_INPAINT=True, LABEL_FILL_HARD=True)

_profile = profile_settings(PROFILE)
SUPPORT_PHASE_RULE = _profile['SUPPORT_PHASE_RULE']
SURFACE_TENSION = _profile['SURFACE_TENSION']
P7_CAL = _profile['P7_CAL']
EXTRAPANC_R = _profile['EXTRAPANC_R']
DEFAULT_INTERIOR = _profile['DEFAULT_INTERIOR']
LOW_HOST_INPAINT = _profile['LOW_HOST_INPAINT']
LABEL_FILL_HARD = _profile['LABEL_FILL_HARD']
