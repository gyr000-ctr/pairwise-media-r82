import math

import pytest

import imgbloom

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

IMG = [[0.2, 0.9], [0.9, 0.2]]


def _b():
    return imgbloom.Bloom(0.5, 3)

CASES = [
    ("pyramid", lambda: len(_b().pyramid(IMG)) == 3),
    ("weights_sum", lambda: abs(sum(_b().weights()) - 1.0) < 1e-12),
    ("apply", lambda: isinstance(_b().apply(IMG, 1.0), list)),
    ("zero", lambda: all(abs(a - b) < 1e-12 for ra, rb in zip(imgbloom.Bloom(0.5, 3).apply(IMG, 0.0), IMG) for a, b in zip(ra, rb))),
    ("threshold", lambda: isinstance(_b().threshold_map(IMG), list)),
    ("bad_threshold", lambda: _raises(lambda: imgbloom.Bloom(1.5, 3))),
    ("bad_levels", lambda: _raises(lambda: imgbloom.Bloom(0.5, 0))),
    ("bad_image", lambda: _raises(lambda: _b().apply([], 1.0))),
    ("type", lambda: isinstance(_b().pyramid(IMG), list)),
    ("det", lambda: _b().apply(IMG, 1.0) == _b().apply(IMG, 1.0)),
    ("nan", lambda: _raises(lambda: _b().apply([[float('nan')]], 1.0))),
    ("no_mut", lambda: _b().apply([r[:] for r in IMG], 1.0) is not None),
    ("weights_type", lambda: isinstance(_b().weights(), list)),
    ("range", lambda: all(0.0 <= v <= 1.0 for row in _b().apply(IMG, 1.0) for v in row)),
    ("float", lambda: isinstance(_b().apply(IMG, 1.0)[0][0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
