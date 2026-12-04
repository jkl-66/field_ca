"""qc_c7.extent_verdict applies the EXTENT_TARGETS rule bin by bin (needs the site config: qc_c7 imports place.params)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

BINS = [-3.75, -3.25, -2.75, -2.25, -1.75, -1.25, -0.75, -0.25, 0.25, 0.75, 1.25, 1.75, 2.25, 2.75, 3.25, 3.75]
EXT = dict(bins_mm=BINS, rule=dict(inside_min=0.2, inside_max=0.85, beyond_mm=3.0, beyond_abs_max=0.02),
           fill_per_bin=[dict(x_mm=x, q=None if x <= 0.5 else {'75': 0.4 if x < 3 else 0.02}) for x in BINS])


def _prof(out, far):
    return [1.0] * 8 + [None, out, out, out, out, out, far, far]


def test_outer_depth_spacing():
    from fieldca.gen.render_c7 import outer_depth
    assert abs(outer_depth((0.78, 0.78, 2.5)) - 0.7878) < 1e-6 and outer_depth((1.0, 1.0, 1.0)) > 1.0


def test_pass():
    from fieldca.gen.qc_c7 import extent_verdict
    v = extent_verdict(_prof(0.1, 0.0), 0.3, EXT)
    assert v['inside_ok'] and v['outside_ok'] and not v['fails']
    assert v['not_judged'] == [0.25]


def test_inside_fail():
    from fieldca.gen.qc_c7 import extent_verdict
    v = extent_verdict(_prof(0.1, 0.0), 0.1, EXT)
    assert not v['inside_ok'] and v['outside_ok']


def test_ring_outside_fail():
    from fieldca.gen.qc_c7 import extent_verdict
    v = extent_verdict(_prof(0.5, 0.0), 0.3, EXT)
    assert v['inside_ok'] and not v['outside_ok']


def test_beyond_is_cohort_mean():
    from fieldca.gen.qc_c7 import extent_verdict, cohort_t5
    a = extent_verdict(_prof(0.1, 0.03), 0.3, EXT); b = extent_verdict(_prof(0.1, 0.0), 0.3, EXT)
    assert a['outside_ok'] and a['beyond_report'] == {3.25: 0.03, 3.75: 0.03}
    rows = [dict(extent=dict(verdicts=dict(image_fill=v))) for v in (a, b)]
    assert cohort_t5(rows)['pass_']                               # mean 0.015
    assert not cohort_t5(rows[:1])['pass_']                       # mean 0.03
    c = extent_verdict(_prof(0.1, -0.05), 0.3, EXT)
    assert not cohort_t5([dict(extent=dict(verdicts=dict(image_fill=c)))])['pass_']   # sign-agnostic


def test_no_profile_fails():
    from fieldca.gen.qc_c7 import extent_verdict
    v = extent_verdict(None, None, EXT)
    assert not (v['inside_ok'] or v['outside_ok'])
