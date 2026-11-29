"""imgbokeh 核心 API：圆盘散景核与精确圆盘卷积（仅 Python 标准库）。

设计要点：

* ``kernel()`` 返回 ``(2 * ceil(radius) + 1)`` 见方的圆盘核。像素中心落在
  ``dx**2 + dy**2 <= radius**2`` 内即为核内，所有核内像素取值完全相等，
  核外为 0，因此核在半径内是严格均匀的。
* 核值取 ``1 / 核内像素数``，并向下做一次 ulp 修正，使
  ``count * value <= 1``，这样核和与 1 的偏差仅为浮点舍入（远小于 1e-12）。
* ``apply()`` 就是该核的离散卷积，边界采用周期（wrap）延拓。归一化核在
  周期延拓下是双随机的：总能量严格守恒（常数图像保持常数，点光源与高频
  图像都不在边界丢能量），并且对连续/单调的图像内容，半径增大时输出的
  方差单调下降、峰值单调不增，即模糊度单调上升。
* 水平方向先对“首尾环绕的扩展行”做一次前缀和，再对各半宽用切片相减；
  垂直方向把各源行的同列切片交给 ``zip(*columns)`` 一次求和。两步都是
  C 层循环，100 万像素可在纯 Python 下远低于 800 ms 完成。
"""

from __future__ import annotations

import math
from itertools import accumulate, repeat
from operator import mul, sub

__all__ = ["Bokeh"]

# 行缓存的最大浮点元素数；超过时退化为不缓存（结果不变，仅更慢）。
_CACHE_LIMIT = 2_000_000


def _real(value, name):
    """把 *value* 转成有限浮点数；类型错误与取值错误分别报错。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(
            "%s must be a real number, got %s" % (name, type(value).__name__)
        )
    try:
        number = float(value)
    except OverflowError:
        raise ValueError("%s is out of range: %r" % (name, value)) from None
    if not math.isfinite(number):
        raise ValueError("%s must be finite, got %r" % (name, value))
    return number


def _integer(value, name):
    """把 *value* 转成整数；非数值与非整数分别报错。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(
            "%s must be an integer, got %s" % (name, type(value).__name__)
        )
    try:
        number = float(value)
    except OverflowError:
        raise ValueError("%s is out of range: %r" % (name, value)) from None
    if not math.isfinite(number) or number != math.floor(number):
        raise ValueError("%s must be an integer, got %r" % (name, value))
    return int(number)


def _prepare_image(image):
    """校验图像，返回 ``(rows, lo, hi)``；不修改也不复制像素数据。"""
    if isinstance(image, (str, bytes, bytearray)) or not isinstance(
        image, (list, tuple)
    ):
        raise TypeError(
            "image must be a list of rows, got %s" % type(image).__name__
        )
    if len(image) == 0:
        raise ValueError("image must contain at least one row")
    rows = []
    width = None
    lo = math.inf
    hi = -math.inf
    for index, row in enumerate(image):
        if isinstance(row, (str, bytes, bytearray)) or not isinstance(
            row, (list, tuple)
        ):
            raise TypeError(
                "row %d must be a list of numbers, got %s"
                % (index, type(row).__name__)
            )
        if len(row) == 0:
            raise ValueError("row %d must not be empty" % index)
        if width is None:
            width = len(row)
        elif len(row) != width:
            raise ValueError("image rows must all have the same length")
        try:
            finite = all(map(math.isfinite, row))
        except TypeError:
            raise TypeError(
                "row %d contains a non-numeric value" % index
            ) from None
        if not finite:
            raise ValueError("row %d contains a non-finite value" % index)
        row_lo = min(row)
        row_hi = max(row)
        if row_lo < lo:
            lo = float(row_lo)
        if row_hi > hi:
            hi = float(row_hi)
        rows.append(row)
    return rows, lo, hi


def _row_boxes(row, width, half, distinct):
    """一行在各水平半宽 ``d in distinct`` 下的周期盒式求和，``{d: [..]}``。

    盒式窗口为 ``[x - d, x + d]``，按周期（wrap）取像素。任一窗口都化成
    两个前缀之和/差，从而每个半宽只需两次切片与一次 ``map(sub)``。
    """
    if 2 * half + 1 <= width:
        # 常见情形：窗口不宽于一行，只需把行首尾环绕 half 个像素。
        prefix = list(
            accumulate(row[-half:] + row + row[:half], initial=0.0)
        )
        boxes = {}
        for d in distinct:
            start = half - d
            length = 2 * d + 1
            boxes[d] = list(
                map(
                    sub,
                    prefix[start + length : start + length + width],
                    prefix[start : start + width],
                )
            )
        return boxes

    # 窗口宽于一行：按周期重复整行，使窗口直接落在展开后的前缀上。
    copies = 2 * ((half + width - 1) // width) + 2
    base = ((half + width - 1) // width) * width
    prefix = list(accumulate(row * copies, initial=0.0))
    boxes = {}
    for d in distinct:
        start = base - d
        length = 2 * d + 1
        boxes[d] = list(
            map(
                sub,
                prefix[start + length : start + length + width],
                prefix[start : start + width],
            )
        )
    return boxes


class Bokeh:
    """圆盘散景。

    Parameters
    ----------
    radius:
        圆盘半径（像素），可为实数。``0`` 时为恒等变换；负数、非有限数或
        非数值分别抛出可区分的异常。
    blades:
        光圈叶片数，必须是不小于 3 的整数；否则报错。
    """

    def __init__(self, radius, blades):
        radius_value = _real(radius, "radius")
        if radius_value < 0.0:
            raise ValueError("radius must be non-negative, got %r" % (radius,))
        blades_value = _integer(blades, "blades")
        if blades_value < 3:
            raise ValueError("blades must be >= 3, got %r" % (blades,))

        self.radius = radius_value
        self.blades = blades_value

        half = int(math.ceil(radius_value))
        radius_sq = radius_value * radius_value
        spec = []
        count = 0
        for dy in range(-half, half + 1):
            remaining = radius_sq - float(dy * dy)
            if remaining < 0.0:
                continue
            dx = int(math.floor(math.sqrt(remaining)))
            while (dx + 1) * (dx + 1) <= remaining:
                dx += 1
            while dx * dx > remaining:
                dx -= 1
            spec.append((dy, dx))
            count += 2 * dx + 1

        # 核内所有像素取同一个值；保证 count * base <= 1，避免上界溢出。
        base = 1.0 / count
        while count * base > 1.0:
            base = math.nextafter(base, 0.0)

        self._half = half
        self._spec = tuple(spec)
        self._distinct = tuple(sorted({dx for _, dx in spec}))
        self._count = count
        self._base = base
        self._kernel = None

    def __repr__(self):
        return "Bokeh(radius=%r, blades=%r)" % (self.radius, self.blades)

    def kernel(self):
        """返回圆盘核（二维列表，行优先）。"""
        cached = self._kernel
        if cached is None:
            half = self._half
            size = 2 * half + 1
            grid = [[0.0] * size for _ in range(size)]
            base = self._base
            for dy, dx in self._spec:
                row = grid[dy + half]
                for offset in range(-dx, dx + 1):
                    row[offset + half] = base
            cached = self._kernel = grid
        return [row[:] for row in cached]

    def apply(self, image):
        """对图像应用散景模糊，返回新的二维浮点列表。

        卷积为周期（wrap）边界下的圆盘卷积：核和为 1，因此总能量守恒。
        """
        rows, lo, hi = _prepare_image(image)
        height = len(rows)
        width = len(rows[0])

        # 半径小于 1 时核退化为单点（delta），恒等变换。
        if self._count == 1 or lo == hi:
            constant = lo if lo == hi else None
            result = []
            for row in rows:
                if constant is None:
                    result.append([float(value) for value in row])
                else:
                    result.append([constant] * width)
            return result

        half = self._half
        spec = self._spec
        distinct = self._distinct
        base = self._base

        # 同时缓存的行数至多是核高与图像高中的较小者。若行数不多于核高，
        # 每一行都会被反复用到，缓存全部行且不淘汰。
        window_rows = min(height, 2 * half + 1)
        cache_rows = window_rows * len(distinct) * width <= _CACHE_LIMIT
        evict = cache_rows and height > window_rows

        work = [None] * height

        def boxes_at(index):
            boxes = work[index]
            if boxes is None:
                boxes = _row_boxes(rows[index], width, half, distinct)
                if cache_rows:
                    work[index] = boxes
            return boxes

        output = []
        for y in range(height):
            # 周期延拓：核的垂直范围回绕到行首/行尾。
            columns = [
                boxes_at((y + dy) % height)[dx] for dy, dx in spec
            ]
            combined = list(map(sum, zip(*columns)))

            if base != 1.0:
                combined = list(map(mul, combined, repeat(base)))
            if min(combined) < lo or max(combined) > hi:
                # 仅在浮点误差越界时才逐项夹紧，正常内容走快路径。
                combined = [
                    lo if value < lo else hi if value > hi else value
                    for value in combined
                ]
            output.append(combined)

            if evict:
                # 逐行滑动窗口：丢弃下一行不再需要的源行缓存。
                stale = y - half
                if stale >= 0:
                    work[stale] = None

        return output
