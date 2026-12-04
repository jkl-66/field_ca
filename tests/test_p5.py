"""P5 grain (interior_field.p5_grain): identity at u = 0 and at (beta 1, ell 0); smoothing keeps the host grain level on the
reference ring and widens the correlation; beta scales the amplitude inside the lesion."""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fieldca.gen import interior_field as IF   # noqa: E402


def _rs(v):
    return 1.4826 * float(np.median(np.abs(v - np.median(v))))


def test_p5_grain():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((48, 48, 6)); sp = (0.8, 0.8, 2.0)
    ring = np.zeros(x.shape, bool); ring[:, :8] = True
    U0, U1 = np.zeros(x.shape), np.ones(x.shape)
    assert np.allclose(IF.p5_grain(x, U0, ring, sp, 0.5, 2.0), x)
    assert np.allclose(IF.p5_grain(x, U1, ring, sp, 1.0, 0.0), x)
    y = IF.p5_grain(x, U1, ring, sp, 1.0, 1.5)
    assert abs(_rs(y[ring]) / _rs(x[ring]) - 1.0) < 1e-6
    c = lambda a: float(np.corrcoef(a[:-1].ravel(), a[1:].ravel())[0, 1])
    assert c(y) > c(x) + 0.3
    z = IF.p5_grain(x, U1, ring, sp, 0.6, 1.5)
    assert abs(_rs(z[ring]) / _rs(y[ring]) - 0.6) < 1e-6


def test_factorised_grain():
    rng = np.random.default_rng(1)
    hp = rng.standard_normal((32, 32, 4)); sp = (0.8, 0.8, 2.0)
    f = np.array([0.0, 1.0]); H0, H1 = np.zeros(2), np.ones(2)
    U = np.ones(hp.shape)
    assert np.allclose(IF.factorised_grain(hp, U, sp, f, H0), hp)          # all noise: kept unchanged
    assert np.allclose(IF.factorised_grain(hp, U, sp, f, H1), 0.0, atol=1e-9)   # all structure: removed where u = 1
    assert np.allclose(IF.factorised_grain(hp, 0 * U, sp, f, H1), hp)      # u = 0: host unchanged
