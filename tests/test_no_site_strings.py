"""The repo must not contain absolute data paths, user names, hosts, IPs or e-mail addresses.
Generic patterns are checked always; when configs/site.yaml exists, every root path, the python path, the Slurm account
every absolute input path from it, the login user name and the host name are also forbidden (so the site-specific strings are never named in the repo itself).
Extra forbidden strings: $FIELDCA_FORBIDDEN (comma-separated). Run: python -m pytest tests  (or python tests/test_no_site_strings.py)"""
import os, re, sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SKIP_DIRS = {'.git', '__pycache__', '.pytest_cache', 'work', 'runs', 'third_party'}
SKIP_FILES = {'site.yaml', 'discovery.yaml'}       # discovery.yaml: the default dataset paths of pants_benchmark, committed on purpose
GENERIC = [re.compile(p) for p in (
    r'(?<![\w.])/(gpfs|home|scratch|work|data|mnt|lustre|project)\d*/[\w.-]+',   # absolute cluster paths
    r'\b(?:\d{1,3}\.){3}\d{1,3}\b',                                              # IPv4
    r'[\w.+-]+@[\w-]+\.[\w.-]+',                                                 # e-mail
    r'[A-Za-z]:\\?Users\\?',                                                 # Windows user dirs
)]
ALLOWED = [re.compile(p) for p in (r'noreply@anthropic\.com',)]


def files():
    for p in REPO.rglob('*'):
        if p.is_file() and not (set(p.relative_to(REPO).parts) & SKIP_DIRS) and p.name not in SKIP_FILES:
            yield p


def site_strings():
    out = set(x for x in os.environ.get('FIELDCA_FORBIDDEN', '').split(',') if x.strip())
    f = REPO / 'configs' / 'site.yaml'
    if f.exists():
        import yaml
        c = yaml.safe_load(f.read_text()) or {}
        vals = list((c.get('roots') or {}).values()) + [c.get('python')] + [(c.get('slurm') or {}).get('account')]
        vals += [v for v in (c.get('inputs') or {}).values() if isinstance(v, str) and v.startswith('/')]
        out.update(v for v in vals if isinstance(v, str) and len(v) > 4 and v != '/tmp')
    import getpass, socket
    for who in (os.environ.get('USER'), os.environ.get('LOGNAME'), getpass.getuser()):
        if who and len(who) > 2: out.add(who)
    h = socket.gethostname()
    if h and len(h) > 3: out.add(h)                        # the machine name (and its domain, if any)
    out.update(x for x in h.split('.')[1:] if len(x) > 3 and x not in ('local', 'localdomain'))
    return sorted(out)


def violations():
    bad, extra = [], site_strings()
    for p in files():
        try:
            t = p.read_text()
        except UnicodeDecodeError:
            bad.append((str(p.relative_to(REPO)), 'binary file in repo')); continue
        for i, line in enumerate(t.splitlines(), 1):
            if any(a.search(line) for a in ALLOWED):
                continue
            for g in GENERIC:
                m = g.search(line)
                if m: bad.append(('%s:%d' % (p.relative_to(REPO), i), m.group(0)))
            for s in extra:
                if s in line: bad.append(('%s:%d' % (p.relative_to(REPO), i), '<site string>'))
    return bad


def test_no_site_strings():
    v = violations()
    assert not v, v[:20]


def test_crlf_free():
    crlf = [str(p.relative_to(REPO)) for p in files() if b'\r\n' in p.read_bytes()]
    assert not crlf, crlf


if __name__ == '__main__':
    v = violations()
    print('n_files', sum(1 for _ in files()), 'n_site_strings', len(site_strings()), 'violations', len(v))
    for x in v[:50]: print(*x)
    sys.exit(1 if v else 0)
