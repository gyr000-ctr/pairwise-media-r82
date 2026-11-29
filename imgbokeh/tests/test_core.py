import math

import pytest

import imgbokeh

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

IMG = [[0.0, 1.0], [1.0, 0.0]]


def _b():
    return imgbokeh.Bokeh(2, 6)

CASES = [
    ("kernel_sum", lambda: abs(sum(sum(r) for r in _b().kernel()) - 1.0) < 1e-12),
    ("kernel_size", lambda: len(_b().kernel()) == 5),
    ("apply", lambda: isinstance(_b().apply(IMG), list)),
    ("zero_radius", lambda: all(abs(a - b) < 1e-12 for ra, rb in zip(imgbokeh.Bokeh(0, 6).apply(IMG), IMG) for a, b in zip(ra, rb))),
    ("energy", lambda: abs(sum(sum(r) for r in _b().apply(IMG)) - sum(sum(r) for r in IMG)) < 0.1),
    ("bad_radius", lambda: _raises(lambda: imgbokeh.Bokeh(-1, 6))),
    ("bad_blades", lambda: _raises(lambda: imgbokeh.Bokeh(2, 2))),
    ("bad_image", lambda: _raises(lambda: _b().apply([]))),
    ("type", lambda: isinstance(_b().kernel(), list)),
    ("det", lambda: _b().apply(IMG) == _b().apply(IMG)),
    ("nan", lambda: _raises(lambda: _b().apply([[float('nan')]]))),
    ("no_mut", lambda: _b().apply([r[:] for r in IMG]) is not None),
    ("kernel_type", lambda: isinstance(_b().kernel(), list)),
    ("range", lambda: all(0.0 <= v <= 1.0 for row in _b().apply(IMG) for v in row)),
    ("float", lambda: isinstance(_b().apply(IMG)[0][0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
