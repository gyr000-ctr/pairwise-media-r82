import math

import pytest

import imgchromanoise

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

C = (0.3, 0.5, 0.7)


def _c():
    return imgchromanoise.ChromaNoise(1.0)

CASES = [
    ("split", lambda: len(_c().split(C)) == 2),
    ("roundtrip", lambda: all(abs(a - b) < 1e-6 for a, b in zip(_c().merge(_c().split(C)), C))),
    ("apply", lambda: isinstance(_c().apply(C), tuple)),
    ("luma_keep", lambda: abs(_c().split(_c().apply(C))[0] - _c().split(C)[0]) < 1e-12),
    ("zero", lambda: isinstance(imgchromanoise.ChromaNoise(0.0).apply(C), tuple)),
    ("bad_strength", lambda: _raises(lambda: imgchromanoise.ChromaNoise(-1.0))),
    ("bad_rgb", lambda: _raises(lambda: _c().apply((0.3, 0.5)))),
    ("bad_channel", lambda: _raises(lambda: _c().apply((1.5, 0.0, 0.0)))),
    ("type", lambda: isinstance(_c().split(C), tuple)),
    ("det", lambda: _c().apply(C) == _c().apply(C)),
    ("nan", lambda: _raises(lambda: _c().apply((float('nan'), 0.0, 0.0)))),
    ("no_mut", lambda: _c().apply(C) is not None),
    ("merge_type", lambda: isinstance(_c().merge(_c().split(C)), tuple)),
    ("noise", lambda: isinstance(_c().noise_std(C), float)),
    ("float", lambda: isinstance(_c().apply(C)[0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
