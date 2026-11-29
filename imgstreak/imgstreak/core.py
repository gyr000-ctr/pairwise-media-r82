"""imgstreak 核心 API（仅使用 Python 标准库）。

光晕条纹：沿指定方向的一维指数衰减卷积，再做强度混合。

模型
----
长度为 ``L``、衰减为 ``0 < d < 1`` 的条纹核为

    k[i] = d**i / sum(d**j for j in range(L)),   i = 0 .. L-1

因此:

* 核和为 1（构造时显式归一化）；
* ``k[i+1] / k[i] == d``，即长度（抽头数）与衰减常数解析对应；
* 核沿方向向量 ``(cos a, -sin a)`` 展开（行号向下增大），0 度与 90 度
  分别为行/列方向，在转置意义下严格正交对称。

``apply`` 使用零填充卷积（边界外视作 0）：

* 方向落在行/列轴上（角度为 90 度的整数倍）时，用单遍线性递推
  ``y[n] = d*y[n-1] + k[0]*x[n] - d*k[L-1]*x[n-L]``，每个像素 O(1)；
* 其它角度时把每个抽头落到最近的整数像素偏移，合并相同偏移后按
  扁平索引累加；权重远小于机器精度的尾部抽头会被丢弃。
"""

import math

__all__ = ["Streak"]

# 任意角度时绝对权重低于该值的尾部抽头视为零。
_TAP_EPSILON = 1e-16


def _is_real(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


class Streak:
    """沿指定方向生成指数衰减的光晕条纹。"""

    def __init__(self, length, decay, angle):
        # ---- 长度：必须是不小于 2 的整数 ---------------------------------
        if isinstance(length, bool) or not isinstance(length, int) or length < 2:
            raise ValueError(
                "invalid length: expected an integer >= 2, got %r" % (length,)
            )

        # ---- 衰减：必须位于开区间 (0, 1) 内 -------------------------------
        if not _is_real(decay):
            raise ValueError(
                "invalid decay: expected a real number in (0, 1), got %r" % (decay,)
            )
        decay_value = float(decay)
        if not math.isfinite(decay_value) or not (0.0 < decay_value < 1.0):
            raise ValueError(
                "invalid decay: expected a real number in (0, 1), got %r" % (decay,)
            )

        # ---- 角度：必须是有限实数 -----------------------------------------
        if not _is_real(angle):
            raise ValueError(
                "invalid angle: expected a finite real number, got %r" % (angle,)
            )
        angle_value = float(angle)
        if not math.isfinite(angle_value):
            raise ValueError(
                "invalid angle: expected a finite real number, got %r" % (angle,)
            )

        self.length = length
        self.decay = decay_value
        self.angle = angle_value % 360.0

        self._kernel = self._build_kernel()
        # 一维递推所需的系数（见 _filter_forward 的说明）。
        self._head = self._kernel[0]
        self._tail = self.decay * self._kernel[-1]

        radians = math.radians(self.angle)
        self._cos = math.cos(radians)
        self._sin = math.sin(radians)
        self._axis = self._axis_orientation()
        self._offsets = None if self._axis is not None else self._build_offsets()
        if self._offsets is not None:
            self._bounds = (
                min(dy for dy, _dx, _w in self._offsets),
                max(dy for dy, _dx, _w in self._offsets),
                min(dx for _dy, dx, _w in self._offsets),
                max(dx for _dy, dx, _w in self._offsets),
            )

    # ------------------------------------------------------------------ 构造
    def _build_kernel(self):
        length = self.length
        decay = self.decay
        raw = [1.0] * length
        power = 1.0
        for i in range(length):
            raw[i] = power
            power *= decay
        total = math.fsum(raw)
        kernel = [value / total for value in raw]
        # 再吸收一次归一化残差，确保 ``sum(kernel()) == 1``。
        kernel[0] += 1.0 - math.fsum(kernel)
        return kernel

    def _axis_orientation(self):
        """若方向严格落在行/列轴上，返回 ('h'|'v', +1|-1)，否则 None。

        约定沿方向的偏移为 ``(-i*cos, -i*sin)``（行号向下增大）：
        符号 +1 表示采样自较小下标一侧，-1 表示较大下标一侧。
        """
        cos = self._cos
        sin = self._sin
        snapped_cos = round(cos)
        snapped_sin = round(sin)
        if abs(cos - snapped_cos) > 1e-12 or abs(sin - snapped_sin) > 1e-12:
            return None
        if snapped_sin == 0 and abs(snapped_cos) == 1:
            return ("h", int(snapped_cos))
        if snapped_cos == 0 and abs(snapped_sin) == 1:
            return ("v", int(snapped_sin))
        return None

    def _build_offsets(self):
        """把一维核落到整数像素偏移上；合并重复偏移后返回稀疏核。"""
        offsets = {}
        for i, weight in enumerate(self._kernel):
            if weight < _TAP_EPSILON:
                break
            dy = int(round(-i * self._sin))
            dx = int(round(-i * self._cos))
            key = (dy, dx)
            offsets[key] = offsets.get(key, 0.0) + weight
        return [(dy, dx, w) for (dy, dx), w in sorted(offsets.items())]

    # ---------------------------------------------------------------- 公共 API
    def kernel(self):
        """返回一维指数衰减核（副本）。"""
        return list(self._kernel)

    def apply(self, image, strength):
        """把条纹叠加到 ``image`` 上。

        ``strength`` 为 0 时返回与输入完全一致的副本；为 1 时为纯卷积结果。
        """
        height, width, pixels = self._validate_image(image)
        amount = self._validate_strength(strength)
        if amount == 0.0:
            return [[float(value) for value in row] for row in pixels]
        if self._axis is not None:
            blurred = self._blur_axis(pixels, height, width)
        else:
            blurred = self._blur_general(pixels, height, width)
        return self._blend(pixels, blurred, amount)

    # ---------------------------------------------------------------- 校验
    def _validate_image(self, image):
        try:
            height = len(image)
        except TypeError:
            raise ValueError("invalid image: expected a non-empty 2-D sequence")
        if height == 0:
            raise ValueError("invalid image: expected a non-empty 2-D sequence")
        rows = []
        width = None
        for row in image:
            try:
                row_length = len(row)
            except TypeError:
                raise ValueError(
                    "invalid image: every row must be a sequence of real numbers"
                )
            if width is None:
                width = row_length
            elif row_length != width:
                raise ValueError("invalid image: rows must all have the same length")
            converted = []
            for value in row:
                if not _is_real(value):
                    raise ValueError(
                        "invalid image: pixels must be real numbers, got %r" % (value,)
                    )
                number = float(value)
                if not math.isfinite(number):
                    raise ValueError(
                        "invalid image: pixels must be finite, got %r" % (value,)
                    )
                converted.append(number)
            rows.append(converted)
        if width == 0:
            raise ValueError("invalid image: expected at least one column")
        return height, width, rows

    @staticmethod
    def _validate_strength(strength):
        if not _is_real(strength):
            raise ValueError(
                "invalid strength: expected a real number, got %r" % (strength,)
            )
        amount = float(strength)
        if not math.isfinite(amount):
            raise ValueError(
                "invalid strength: expected a finite real number, got %r" % (strength,)
            )
        return min(1.0, max(0.0, amount))

    # ---------------------------------------------------------------- 卷积
    def _filter_forward(self, sequence):
        """单遍递推计算零填充的一维指数卷积。

        y[n] = d*y[n-1] + k[0]*x[n] - (d*k[L-1])*x[n-L]
        其中 d*k[L-1] 是核在第 L 个（不存在的）抽头上的取值。
        """
        length = self.length
        decay = self.decay
        head = self._head
        tail = self._tail
        size = len(sequence)
        result = []
        append = result.append
        accumulator = 0.0
        limit = length if length < size else size
        for n in range(limit):
            accumulator = decay * accumulator + head * sequence[n]
            append(accumulator)
        for n in range(limit, size):
            accumulator = (
                decay * accumulator
                + head * sequence[n]
                - tail * sequence[n - length]
            )
            append(accumulator)
        return result

    def _blur_axis(self, pixels, height, width):
        orientation, sign = self._axis
        if orientation == "h":
            if sign > 0:
                return [self._filter_forward(row) for row in pixels]
            return [self._filter_forward(row[::-1])[::-1] for row in pixels]

        # 垂直方向：转置后复用一维递推，再转置回来。
        columns = list(zip(*pixels))
        filtered_columns = []
        for column in columns:
            if sign < 0:
                filtered_columns.append(self._filter_forward(column[::-1])[::-1])
            else:
                filtered_columns.append(self._filter_forward(column))
        return [list(row) for row in zip(*filtered_columns)]

    def _blur_general(self, pixels, height, width):
        flat = [value for row in pixels for value in row]
        deltas = [(dy * width + dx, weight) for dy, dx, weight in self._offsets]
        min_dy, max_dy, min_dx, max_dx = self._bounds
        row_lo = max(0, -min_dy)          # 上方越界的行数
        row_hi = min(height, height - max_dy)  # 下方越界的起始行
        col_lo = max(0, -min_dx)          # 左侧越界的列数
        col_hi = min(width, width - max_dx)    # 右侧越界的起始列
        if row_lo > row_hi:
            row_lo, row_hi = row_hi, row_lo
        if col_lo > col_hi:
            col_lo, col_hi = col_hi, col_lo

        result = []
        append_row = result.append
        for r in range(height):
            row = []
            append = row.append
            row_start = r * width
            safe_row = row_lo <= r < row_hi
            for c in range(width):
                if safe_row and col_lo <= c < col_hi:
                    base = row_start + c
                    total = 0.0
                    for delta, weight in deltas:
                        total += weight * flat[base + delta]
                else:
                    total = 0.0
                    for dy, dx, weight in self._offsets:
                        rr = r + dy
                        cc = c + dx
                        if 0 <= rr < height and 0 <= cc < width:
                            total += weight * flat[rr * width + cc]
                append(total)
            append_row(row)
        return result

    @staticmethod
    def _blend(pixels, blurred, amount):
        """线性混合并夹到 [0, 1]，避免浮点溢出破坏像素范围。"""
        result = []
        for row, blur_row in zip(pixels, blurred):
            out_row = []
            for value, blur_value in zip(row, blur_row):
                mixed = value + amount * (blur_value - value)
                if mixed < 0.0:
                    mixed = 0.0
                elif mixed > 1.0:
                    mixed = 1.0
                out_row.append(mixed)
            result.append(out_row)
        return result
