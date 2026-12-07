"""Site configuration: every file location used by fieldca comes from ONE YAML file.

Lookup order for the file: $FIELDCA_SITE, else <repo>/configs/site.yaml (gitignored; copy configs/site.example.yaml).
  roots.*   base directories (absolute): data_root (all external data, layout below), work_root (all outputs)
  inputs.*  optional overrides; absolute, or relative to roots.data_root (roots.legacy_root if no data_root is set)
Without an override every input has a default (DEFAULTS): 'repo:' entries are shipped in this repo (assets/), all others
are relative to roots.data_root:
  PanTS/ImageTr/<case_id>/ct.nii.gz   PanTS/LabelTr/<case_id>/combined_labels.nii.gz   PanTS/metadata.xlsx
  PanTS/ImageTe/<case_id>/ct.nii.gz   PanTS/LabelTe/<case_id>/combined_labels.nii.gz   (official test cases, evaluation only)
  pants_official/model/  pants_official/code/   splits/TEST_SET.json  splits/NORMAL_ALL.json
  difftumor/source/  difftumor/weights/AutoencoderModel.ckpt  difftumor/assets/pancreas_noearly.pt
  torch_cache/hub/checkpoints/vgg16-397923af.pth
  work_root outputs; site.work('a', 'b') -> <work_root>/a/b
Nothing in the package hard-codes a path; paths inside the repo are relative to the repo root (site.repo())."""
from __future__ import annotations
import os
from pathlib import Path

_CFG = None
REPO_ROOT = Path(__file__).resolve().parent.parent


def config_path() -> Path:
    p = os.environ.get('FIELDCA_SITE')
    return Path(p) if p else REPO_ROOT / 'configs' / 'site.yaml'


def cfg() -> dict:
    global _CFG
    if _CFG is None:
        import yaml
        p = config_path()
        if not p.exists():
            raise FileNotFoundError('site config %s not found: copy configs/site.example.yaml to configs/site.yaml '
                                    '(or set FIELDCA_SITE) and fill in your paths' % p)
        _CFG = yaml.safe_load(p.read_text()) or {}
    return _CFG


def root(key: str) -> Path:
    v = (cfg().get('roots') or {}).get(key)
    if not v:
        raise KeyError('roots.%s missing in %s' % (key, config_path()))
    return Path(v)


CALIB = 'repo:assets/calib/'
DEFAULTS = {
    'pants_images': 'PanTS/ImageTr', 'pants_labels': 'PanTS/LabelTr', 'pants_metadata': 'PanTS/metadata.xlsx',
    'pants_images_test': 'PanTS/ImageTe', 'pants_labels_test': 'PanTS/LabelTe',
    'official_model': 'pants_official/model', 'official_code': 'pants_official/code',
    'test_set': 'splits/TEST_SET.json', 'normal_set': 'splits/NORMAL_ALL.json',
    'difftumor_source': 'difftumor/source', 'difftumor_autoencoder': 'difftumor/weights/AutoencoderModel.ckpt',
    'difftumor_diffusion': 'difftumor/assets/pancreas_noearly.pt',
    'difftumor_vgg': 'torch_cache/hub/checkpoints/vgg16-397923af.pth', 'torch_home': 'torch_cache',
    'train_cases': CALIB + 'TRAIN_CASES.json',
    'attenuation_calib': CALIB + 'ATTENUATION_CALIB.json', 'geometry_targets': CALIB + 'GEOMETRY_TARGETS.json',
    'lesion_targets': CALIB + 'LESION_TARGETS.json', 'psf_train': CALIB + 'PSF_TRAIN.json',
    'interior_train': CALIB + 'INTERIOR_TRAIN.json', 'extent_targets': CALIB + 'EXTENT_TARGETS.json',
    'extent_train': CALIB + 'EXTENT_TRAIN.json', 'cuff_summary': CALIB + 'CUFF_SUMMARY.json',
    'host_phase': CALIB + 'HOST_PHASE.json', 'visqc_targets': CALIB + 'VISQC_TARGETS.json',
    'encase_prior': CALIB + 'ENCASE_PRIOR.json', 'field_cal': CALIB + 'FIELD_CAL.json',
    'train_targets': CALIB + 'TRAIN_TARGETS.json', 'label_fill_train': CALIB + 'LABEL_FILL_TRAIN.json',
    'support_train': CALIB + 'SUPPORT_TRAIN.json',
}


def _base() -> Path:
    r = cfg().get('roots') or {}
    if r.get('data_root'): return Path(r['data_root'])
    return root('legacy_root')


def _ensure_pants_nifti_stage(key: str, p: Path) -> Path:
    """Resolve NPZ PanTS inputs to an existing staged cache; never convert on login nodes."""
    if key not in ('pants_images', 'pants_labels', 'pants_images_test', 'pants_labels_test'):
        return p
    staged = root('work_root') / 'fieldca_pants_stage'
    marker = staged / '.complete'
    if not marker.exists():
        return p
    if key in ('pants_images_test', 'pants_labels_test'):
        return staged / ('ImageTe' if key == 'pants_images_test' else 'LabelTe')
    return staged / ('ImageTr' if key == 'pants_images' else 'LabelTr')


def inp(key: str) -> Path:
    v = (cfg().get('inputs') or {}).get(key)
    if not v:
        v = DEFAULTS.get(key)
        if not v:
            raise KeyError('inputs.%s missing in %s and no default' % (key, config_path()))
    if v.startswith('repo:'):
        p = REPO_ROOT / v[5:]
    else:
        p = Path(v)
        if not p.is_absolute():
            # shipped files written without 'repo:' (e.g. assets/calib/X.json) are found in the repo when not under data_root
            p = _base() / p if ((_base() / p).exists() or not (REPO_ROOT / p).exists()) else REPO_ROOT / p
    return _ensure_pants_nifti_stage(key, p)


def opt(key: str):
    """inp(key), or None when the key is neither set nor defaulted (optional legacy inputs read at import)."""
    return inp(key) if has(key) else None


def has(key: str) -> bool:
    return bool((cfg().get('inputs') or {}).get(key)) or key in DEFAULTS


def work(*parts) -> Path:
    return root('work_root').joinpath(*parts)


def repo(*parts) -> Path:
    return REPO_ROOT.joinpath(*parts)


def python() -> str:
    return str(cfg().get('python') or 'python')


def slurm() -> dict:
    return dict(cfg().get('slurm') or {})


def git_hash() -> str | None:
    """Commit of the repo checkout (None outside git); recorded in every generated case's meta.json."""
    import subprocess
    try:
        h = subprocess.check_output(['git', '-C', str(REPO_ROOT), 'rev-parse', 'HEAD'], stderr=subprocess.DEVNULL, text=True).strip()
        dirty = subprocess.call(['git', '-C', str(REPO_ROOT), 'diff', '--quiet'], stderr=subprocess.DEVNULL) != 0
        return h + ('-dirty' if dirty else '')
    except Exception:
        return None
