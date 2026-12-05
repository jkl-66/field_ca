"""Fetch and verify the third-party DiffTumor inputs of the 'difftumor' interior (not shipped: CC BY-NC-ND 4.0).
Everything lands at the site locations (defaults under <data_root>):
  difftumor/source/<17 pinned files of MrGiovanni/DiffTumor @ commit>   downloaded from raw.githubusercontent.com
  difftumor/assets/pancreas_noearly.pt                                   downloaded (Hugging Face, pinned revision)
  difftumor/weights/AutoencoderModel.ckpt                                downloaded (Hugging Face)
  torch_cache/hub/checkpoints/vgg16-397923af.pth                          downloaded (torchvision)
Nothing is built: the files are used as downloaded; every file is checked (Git blob sha1 / sha256) after download.
Existing files are verified, never overwritten. HF_ENDPOINT (e.g. a Hugging Face mirror) replaces https://huggingface.co in
the two Hugging Face URLs, as in scripts/pants_official_fetch.py.
usage: python scripts/difftumor_fetch.py --check | --fetch"""
import hashlib, os, sys, urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fieldca import site  # noqa: E402
from fieldca.render import difftumor_manifest as MF  # noqa: E402


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''): h.update(b)
    return h.hexdigest()


def blob(p):
    d = Path(p).read_bytes()
    return hashlib.sha1(('blob %d' % len(d)).encode() + bytes([0]) + d).hexdigest()


def hf(url):
    """Hugging Face URL through $HF_ENDPOINT when set (mirror); other URLs unchanged."""
    ep = os.environ.get('HF_ENDPOINT', '').rstrip('/')
    return ep + url[len('https://huggingface.co'):] if ep and url.startswith('https://huggingface.co/') else url


def items():
    src = site.inp('difftumor_source')
    for rel, size, g in MF.SOURCE_FILES:
        yield 'difftumor_source/' + rel, src / rel, MF.SOURCE_URL + rel, (lambda p, g=g: blob(p) == g)
    for key, (h, url, _) in MF.WEIGHTS.items():
        yield key, site.inp(key), hf(url), (lambda p, h=h: sha256(p) == h)


def get(url, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + '.part')
    req = urllib.request.Request(url, headers={'User-Agent': 'fieldca-fetch'})
    with urllib.request.urlopen(req, timeout=60) as r, open(tmp, 'wb') as f:
        for b in iter(lambda: r.read(8 << 20), b''): f.write(b)
    tmp.rename(dst)


def main(mode):
    bad = 0
    for name, p, url, ok in items():
        if not p.exists() and mode == '--fetch':
            print('FETCH  ', name, '<-', url, flush=True); get(url, p)
        st = 'MISSING' if not p.exists() else ('OK' if ok(p) else 'BAD-SHA')
        bad += st != 'OK'
        print('%-8s %s  %s%s' % (st, name, p, '' if st == 'OK' else '   (source: %s)' % url))
    th = site.inp('torch_home') / 'hub' / 'checkpoints' / 'vgg16-397923af.pth'
    vgg = site.inp('difftumor_vgg')
    if vgg.exists() and not th.exists():
        th.parent.mkdir(parents=True, exist_ok=True); th.symlink_to(vgg.resolve())
    print('%-8s torch_home cache %s' % ('OK' if th.exists() and th.resolve() == vgg.resolve() else 'MISSING', th))
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    if len(sys.argv) != 2 or sys.argv[1] not in ('--check', '--fetch'):
        sys.exit(__doc__)
    main(sys.argv[1])
