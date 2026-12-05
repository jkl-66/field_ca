"""Fetch and verify the official PanTS nnU-Net release used as the fine-tune base and for inference (not shipped: 0.8 GB).
Everything lands at the site locations (defaults under <data_root>):
  pants_official/model/   plans.json, dataset.json, dataset_fingerprint.json, fold_all/checkpoint_final.pth
                          Hugging Face edomerli/nnUNet-PanTS-regions @ pinned revision (MIT, model card)
  pants_official/code/    the nnU-Net fork with nnunetv2/custom_code (PanCrop trainer)
                          GitHub edomerli/nnUNet-PanTS-regions @ pinned commit (Apache-2.0)
Files are used as downloaded; the model files are checked by sha256. Existing files are verified, never overwritten.
If huggingface.co is not reachable from the cluster, set HF_ENDPOINT to a mirror, or download the four model files and the
code archive elsewhere and copy them to the locations above; --check then verifies them.
usage: python scripts/pants_official_fetch.py --check | --fetch"""
import hashlib, io, os, shutil, sys, time, urllib.request, zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fieldca import site  # noqa: E402

HF_REV = '4237bf85e3c768c5c699119462b995e00ac5bb12'
HF_URL = '%s/edomerli/nnUNet-PanTS-regions/resolve/%s/' % (os.environ.get('HF_ENDPOINT', 'https://huggingface.co').rstrip('/'), HF_REV)
MODEL_FILES = {                                                     # path -> sha256
    'plans.json': '291a0aaeeea0d2cda6efc642678812c99697dcbda1f712d80bd3e5dcc3eab5c1',
    'dataset.json': 'ae5d5f3f4f8b4de41f37ff8fe35149ff2b783b25e2d41b57f01e6b3320113104',
    'dataset_fingerprint.json': '31029808aad5d925eda6e580f8ab515b3618d5918301c93342b62b5a36738035',
    'fold_all/checkpoint_final.pth': 'ab7df5e58dd5225575769baa752b826b7d2ddeceec1c7e50b2b216e6976c199c',
}
CODE_COMMIT = '24a7ab3ff773c7e7dbeab2e5a574329b118810fe'
CODE_URL = 'https://codeload.github.com/edomerli/nnUNet-PanTS-regions/zip/' + CODE_COMMIT
CODE_MARK = 'nnunetv2/custom_code'                                  # must exist in the fork
CODE_PART = 'FETCH_IN_PROGRESS'                                     # marker of an interrupted unpack


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''): h.update(b)
    return h.hexdigest()


def get(url, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + '.part')
    req = urllib.request.Request(url, headers={'User-Agent': 'fieldca-fetch'})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=120) as r, open(tmp, 'wb') as f:
                for b in iter(lambda: r.read(8 << 20), b''): f.write(b)
            break
        except OSError as e:
            if attempt == 2: raise
            print('retry', attempt + 1, repr(e), flush=True); time.sleep(5)
    tmp.rename(dst)


def get_code(dst):
    """Unpack the pinned GitHub archive straight into dst (top-level folder stripped); nothing is deleted."""
    req = urllib.request.Request(CODE_URL, headers={'User-Agent': 'fieldca-fetch'})
    with urllib.request.urlopen(req, timeout=120) as r:
        z = zipfile.ZipFile(io.BytesIO(r.read()))
    tops = {n.split('/', 1)[0] for n in z.namelist()}
    assert len(tops) == 1, 'unexpected archive layout'
    dst.mkdir(parents=True, exist_ok=True)
    (dst / CODE_PART).write_text(CODE_COMMIT + '\n')            # present = unpack not finished
    for info in z.infolist():
        rel = info.filename.split('/', 1)[1] if '/' in info.filename else ''
        if not rel or rel.startswith('/') or '..' in Path(rel).parts: continue
        out = dst / rel
        if info.is_dir():
            out.mkdir(parents=True, exist_ok=True); continue
        out.parent.mkdir(parents=True, exist_ok=True)
        with z.open(info) as src, open(out, 'wb') as f: shutil.copyfileobj(src, f)
    (dst / CODE_PART).replace(dst / 'FETCHED_COMMIT')               # renamed only after the last file is written


def main(mode):
    om, oc = site.inp('official_model'), site.inp('official_code')
    bad = 0
    for rel, h in MODEL_FILES.items():
        p = om / rel
        if not p.exists() and mode == '--fetch':
            print('FETCH  ', rel, '<-', HF_URL + rel, flush=True); get(HF_URL + rel, p)
        st = 'MISSING' if not p.exists() else ('OK' if sha256(p) == h else 'BAD-SHA')
        bad += st != 'OK'
        print('%-8s official_model/%s  %s%s' % (st, rel, p, '' if st == 'OK' else '   (source: %s)' % (HF_URL + rel)))
    if (not oc.exists() or (oc / CODE_PART).exists()) and mode == '--fetch':
        print('FETCH  ', 'official_code', '<-', CODE_URL, flush=True); get_code(oc)
    st = ('MISSING' if not oc.exists() else 'BAD (unpack interrupted; run --fetch again)' if (oc / CODE_PART).exists()
          else 'OK' if (oc / CODE_MARK).is_dir() else 'BAD (no %s)' % CODE_MARK)
    bad += st != 'OK'
    print('%-8s official_code  %s%s' % (st, oc, '' if st == 'OK' else '   (source: %s)' % CODE_URL))
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    if len(sys.argv) != 2 or sys.argv[1] not in ('--check', '--fetch'):
        sys.exit(__doc__)
    main(sys.argv[1])
