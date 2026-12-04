"""Run every tests/test_*.py function without pytest (the cluster env has none). Exit 1 on any failure."""
import importlib.util, sys, traceback
from pathlib import Path

here = Path(__file__).resolve().parent
fails = 0
for f in sorted(here.glob('test_*.py')):
    spec = importlib.util.spec_from_file_location(f.stem, f); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    for name in sorted(n for n in dir(m) if n.startswith('test_')):
        try:
            getattr(m, name)(); print('PASS', f.stem, name)
        except Exception:
            fails += 1; print('FAIL', f.stem, name); traceback.print_exc(limit=3)
print('failures', fails)
sys.exit(1 if fails else 0)
