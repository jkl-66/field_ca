"""Frozen DiffTumor assets for the render stage (optional: only the 'difftumor' interior needs them). Locations from the site
(defaults under <data_root>, fieldca.site.DEFAULTS); pins in fieldca.render.difftumor_manifest. Nothing of DiffTumor is
shipped in this repo (third-party licence); scripts/difftumor_fetch.py downloads and verifies every file:
  difftumor_source       the DiffTumor repository at the pinned commit (only the 17 pinned files are checked; extra files allowed)
  difftumor_autoencoder  AutoencoderModel.ckpt
  difftumor_diffusion    pancreas_noearly.pt
  difftumor_vgg          vgg16-397923af.pth (torchvision; loaded by the source through torch.hub, offline)
  torch_home             TORCH_HOME: must contain hub/checkpoints/vgg16-397923af.pth (= difftumor_vgg)
prepare_model_crop copied verbatim from renderer_source/pilot_native_adapter.py."""
import hashlib, os
from pathlib import Path
from fieldca import site as _site
from fieldca.render import difftumor_manifest as MF


def _need(key):
    p = _site.inp(key)
    if not p.exists():
        raise FileNotFoundError('%s = %s does not exist (run scripts/difftumor_fetch.py --fetch, or see docs/ASSETS.md)' % (key, p))
    return p


SRC_ROOT = _need('difftumor_source')
SOURCE = SRC_ROOT/'STEP3.SegmentationModel/TumorGeneration'
AE = _need('difftumor_autoencoder')
WEIGHT = _need('difftumor_diffusion')
VGG = _need('difftumor_vgg')
TORCH_HOME = _need('torch_home')
COMMIT = MF.COMMIT


def is_cuda(device):
    return str(device).startswith('cuda')


class build_on(object):
    """Context manager for a NON-CUDA device only: while the DiffTumor model is constructed, .cuda() (called
    unconditionally by the DiffTumor source, ldm/ddpm/diffusion.py GaussianDiffusion.__init__ on the VQGAN) moves the module
    to `device` instead. Patched: torch.nn.Module.cuda and `cuda` on each class in `classes` (the VQGAN is a Lightning module,
    whose DeviceDtypeModuleMixin overrides .cuda(), so patching Module.cuda alone does not reach it). Everything is restored
    on exit, also after an error. Nothing numerical changes."""
    def __init__(self, device, *classes):
        self.device, self.classes = device, classes

    def __enter__(self):
        import torch
        dev = self.device
        fn = lambda mod, *a, **k: mod.to(dev)
        self._saved = [(torch.nn.Module, 'cuda' in vars(torch.nn.Module), vars(torch.nn.Module).get('cuda'))]
        self._saved += [(c, 'cuda' in vars(c), vars(c).get('cuda')) for c in self.classes]
        for c, _, _ in self._saved:
            setattr(c, 'cuda', fn)
        return self

    def __exit__(self, *exc):
        for c, had, orig in reversed(self._saved):
            if had:
                setattr(c, 'cuda', orig)
            else:
                delattr(c, 'cuda')
        return False


def buffers_on(sampler, device):
    """NON-CUDA device only: DDIMSampler.register_buffer (DiffTumor source, ldm/ddpm/ddim.py) moves every schedule tensor to
    'cuda'; it runs at every sample() call (make_schedule). This instance-level replacement keeps the same semantics
    (setattr after moving the tensor) with `device` instead of 'cuda'. The DiffTumor file itself is not modified."""
    import torch
    dev = torch.device(device)

    def register_buffer(name, attr):
        if type(attr) == torch.Tensor and attr.device != dev:
            attr = attr.to(dev)
        setattr(sampler, name, attr)
    sampler.register_buffer = register_buffer
    return sampler


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def blob_sha1(p):
    data = Path(p).read_bytes()
    return hashlib.sha1(('blob %d' % len(data)).encode() + bytes([0]) + data).hexdigest()


def verify_source_and_assets():
    rows = []
    for rel, size, gitsha in MF.SOURCE_FILES:
        p = SRC_ROOT/rel
        require(p.is_file() and p.stat().st_size == size, 'DiffTumor source file missing or different size: %s (pinned commit %s)' % (rel, COMMIT))
        require(blob_sha1(p) == gitsha, 'Pinned DiffTumor source differs: %s (check out commit %s)' % (rel, COMMIT))
        rows.append(dict(path=rel, git_blob_sha1=gitsha))
    for key, p in (('difftumor_autoencoder', AE), ('difftumor_diffusion', WEIGHT), ('difftumor_vgg', VGG)):
        require(sha(p) == MF.WEIGHTS[key][0], '%s sha256 mismatch: %s' % (key, p))
    env = os.environ.get('TORCH_HOME')
    require(env is None or Path(env).resolve() == TORCH_HOME.resolve(),
            'TORCH_HOME in the environment (%s) differs from torch_home (%s)' % (env, TORCH_HOME))
    os.environ['TORCH_HOME'] = str(TORCH_HOME)
    cache = TORCH_HOME/'hub/checkpoints/vgg16-397923af.pth'
    require(cache.is_file() and cache.resolve() == VGG.resolve(),
            'torch_home must contain hub/checkpoints/vgg16-397923af.pth resolving to difftumor_vgg (offline VGG cache)')
    return rows


def prepare_model_crop(ctimg, tumor):
    """Build only model conditions; preserve the original native output geometry."""
    import numpy as np
    import nibabel as nib
    from nibabel.processing import resample_to_output, resample_from_to
    ct1img = resample_to_output(ctimg,voxel_sizes=(1,1,1),order=1,cval=37.5)
    tumorimg = nib.Nifti1Image(tumor.astype(np.uint8),ctimg.affine)
    t1img = resample_from_to(tumorimg,ct1img,order=0,cval=0)
    t1 = np.asarray(t1img.dataobj) > 0
    require(t1.any(),'Tumor vanished at official 1mm grid')
    coords = np.argwhere(t1); low, high = coords.min(0), coords.max(0)+1
    require(np.all(high-low <= 80),'Tumor does not fit official 96mm crop with >=8mm context; never resize shape to fit')
    start = ((low+high)//2)-48
    require(np.all(low-start >= 8) and np.all(start+96-high >= 8), 'Crop lacks eight model voxels of context')
    shift = np.eye(4); shift[:3,3] = start
    cropaff = ct1img.affine@shift
    cropgrid = ((96,96,96),cropaff)
    cropimg = resample_from_to(ct1img,cropgrid,order=1,cval=37.5)
    cropct = cropimg.get_fdata(dtype=np.float32)
    cropmask = np.asarray(resample_from_to(tumorimg,cropgrid,order=0,cval=0).dataobj)>0
    require(int(cropmask.sum()) == int(t1.sum()),'Crop lost conditioned tumor voxels')
    return cropct, cropmask, cropaff
