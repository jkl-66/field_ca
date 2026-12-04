"""site.py resolves every location from the YAML file (no defaults that point at real data)."""
import os, re, sys, tempfile, importlib
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))


def test_resolution():
    old = os.environ.get('FIELDCA_SITE')
    with tempfile.TemporaryDirectory() as d:
        d = Path(d); f = d / 'site.yaml'
        f.write_text('roots:\n  legacy_root: %s\n  work_root: %s\ninputs:\n  a: rel/x.json\n  b: /abs/y.json\n' % (d / 'L', d / 'W'))
        os.environ['FIELDCA_SITE'] = str(f)
        try:
            from fieldca import site
            importlib.reload(site)
            assert site.inp('a') == d / 'L' / 'rel' / 'x.json'
            assert site.inp('b') == Path('/abs/y.json')
            assert site.work('r', 's') == d / 'W' / 'r' / 's'
            assert site.has('a') and not site.has('zz')
            try:
                site.inp('zz'); raise AssertionError('missing key must raise')
            except KeyError:
                pass
        finally:
            if old is None: os.environ.pop('FIELDCA_SITE', None)
            else: os.environ['FIELDCA_SITE'] = old
            importlib.reload(site)


def test_example_has_all_keys_used_in_code():
    """Every input key used in the code has a default location (fieldca.site.DEFAULTS, under roots.data_root or the
    shipped assets/calib) or is documented in configs/site.example.yaml (set, or listed in a comment as optional)."""
    import yaml
    from fieldca import site
    txt = (REPO / 'configs' / 'site.example.yaml').read_text()
    ex = yaml.safe_load(txt)
    documented = set((ex.get('inputs') or {})) | set(re.findall(r'^#\s+(\w+):', txt, re.M))
    used = set()
    for p in list((REPO / 'fieldca').rglob('*.py')) + list((REPO / 'scripts').rglob('*.py')):
        t = p.read_text()
        used |= set(re.findall(r"""(?:site|_site)\.(?:inp|has)\(['"](\w+)['"]""", t))
    missing = sorted(used - set(site.DEFAULTS) - documented)
    assert not missing, missing
