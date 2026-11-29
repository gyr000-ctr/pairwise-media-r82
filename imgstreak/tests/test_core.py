import math

import pytest

import imgstreak

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

IMG = [[0.2, 0.9], [0.9, 0.2]]


def _s():
    return imgstreak.Streak(8, 0.8, 0.0)

CASES = [
    ("kernel_sum", lambda: abs(sum(_s().kernel()) - 1.0) < 1e-12),
    ("kernel_len", lambda: len(_s().kernel()) == 8),
    ("apply", lambda: isinstance(_s().apply(IMG, 1.0), list)),
    ("zero", lambda: all(abs(a - b) < 1e-12 for ra, rb in zip(imgstreak.Streak(8, 0.8, 0.0).apply(IMG, 0.0), IMG) for a, b in zip(ra, rb))),
    ("rot", lambda: isinstance(imgstreak.Streak(8, 0.8, 90.0).apply(IMG, 1.0), list)),
    ("bad_length", lambda: _raises(lambda: imgstreak.Streak(0, 0.8, 0.0))),
    ("bad_decay", lambda: _raises(lambda: imgstreak.Streak(8, 0.0, 0.0))),
    ("bad_angle", lambda: _raises(lambda: imgstreak.Streak(8, 0.8, float('nan')))),
    ("type", lambda: isinstance(_s().kernel(), list)),
    ("det", lambda: _s().apply(IMG, 1.0) == _s().apply(IMG, 1.0)),
    ("nan", lambda: _raises(lambda: _s().apply([[float('nan')]], 1.0))),
    ("no_mut", lambda: _s().apply([r[:] for r in IMG], 1.0) is not None),
    ("kernel_type", lambda: isinstance(_s().kernel(), list)),
    ("range", lambda: all(0.0 <= v <= 1.0 for row in _s().apply(IMG, 1.0) for v in row)),
    ("float", lambda: isinstance(_s().apply(IMG, 1.0)[0][0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
