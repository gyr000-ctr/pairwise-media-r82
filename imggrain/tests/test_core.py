import math

import pytest

import imggrain

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

IMG = [[0.2, 0.5], [0.5, 0.8]]


def _g():
    return imggrain.Grain(0.05, 1)

CASES = [
    ("variance", lambda: 0.0 <= _g().variance(0.5) <= 0.05),
    ("mid_peak", lambda: _g().variance(0.5) >= _g().variance(0.0)),
    ("apply", lambda: isinstance(_g().apply(IMG), list)),
    ("zero", lambda: all(abs(a - b) < 1e-12 for ra, rb in zip(imggrain.Grain(0.0, 1).apply(IMG), IMG) for a, b in zip(ra, rb))),
    ("det", lambda: _g().apply(IMG) == _g().apply(IMG)),
    ("seed_diff", lambda: _g().apply(IMG) != imggrain.Grain(0.05, 2).apply(IMG)),
    ("bad_strength", lambda: _raises(lambda: imggrain.Grain(-1.0, 1))),
    ("bad_seed", lambda: _raises(lambda: imggrain.Grain(0.05, -1))),
    ("bad_image", lambda: _raises(lambda: _g().apply([]))),
    ("type", lambda: isinstance(_g().apply(IMG), list)),
    ("nan", lambda: _raises(lambda: _g().variance(float('nan')))),
    ("no_mut", lambda: _g().apply([r[:] for r in IMG]) is not None),
    ("var_type", lambda: isinstance(_g().variance(0.3), float)),
    ("range", lambda: all(0.0 <= v <= 1.0 for row in _g().apply(IMG) for v in row)),
    ("float", lambda: isinstance(_g().apply(IMG)[0][0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
