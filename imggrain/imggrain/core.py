"""imggrain 核心 API（仅使用 Python 标准库）。

颗粒模型
--------
- 解析方差曲线 ``variance(L) = strength * 4 * L * (1 - L)``：
  中间调（L=0.5）颗粒最强，暗部 / 亮部趋于 0，值域 [0, strength]。
- 颗粒为零均值高斯噪声，逐像素标准差取 ``sqrt(variance(L))``。
  采用对偶抽样（z, -z），减半高斯采样开销并保持噪声关于原像素值对称；
  再对整图实际施加的噪声做迭代均值校正，使其经验均值严格趋零。
  随机流仅由种子驱动（MT19937），与图像内容不相关。
- 同种子逐位复现，不同种子产生不同颗粒场；强度 0 为恒等变换。
"""

import math
import random

# 均值校正的收敛容差（严格优于题面 1e-9 要求）
_MEAN_TOL = 1e-10
_MEAN_MAX_ITERS = 8


class Grain:
    """胶片颗粒发生器。

    参数
    ----
    strength: 非负有限浮点数，颗粒最大方差（出现在 luma=0.5 处）。
    seed: 非负整数，随机种子；同种子结果可复现。
    """

    def __init__(self, strength, seed):
        if isinstance(strength, bool) or not isinstance(strength, (int, float)):
            raise ValueError("strength 必须为非负数值，收到 %r" % (strength,))
        strength = float(strength)
        if math.isnan(strength) or math.isinf(strength) or strength < 0.0:
            raise ValueError("strength 必须为非负有限值，收到 %r" % (strength,))
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError("seed 必须为非负整数，收到 %r" % (seed,))
        self.strength = strength
        self.seed = seed

    def variance(self, luma):
        """亮度 ``luma`` 处的颗粒方差（解析曲线，返回 float）。"""
        if isinstance(luma, bool) or not isinstance(luma, (int, float)):
            raise ValueError("luma 必须为数值，收到 %r" % (luma,))
        luma = float(luma)
        if math.isnan(luma) or math.isinf(luma):
            raise ValueError("luma 必须为有限值，收到 %r" % (luma,))
        if luma < 0.0:
            luma = 0.0
        elif luma > 1.0:
            luma = 1.0
        return self.strength * 4.0 * luma * (1.0 - luma)

    def apply(self, image):
        """对二维亮度图像叠加胶片颗粒，返回新图像（不修改输入）。

        参数
        ----
        image: 非空 ``list[list[float]]``，像素值域 [0, 1]。
        """
        if not isinstance(image, list) or len(image) == 0:
            raise ValueError("image 必须为非空 list[list[float]]")
        for row in image:
            if not isinstance(row, list) or len(row) == 0:
                raise ValueError("image 的每一行必须为非空 list")

        # 强度 0：恒等变换（返回拷贝，输出与输入差值严格为 0）
        if self.strength == 0.0:
            return [row[:] for row in image]

        rng = random.Random(self.seed)
        gauss = rng.gauss
        sqrt = math.sqrt
        s4 = 4.0 * self.strength

        out = []
        sum_in = 0.0
        sum_out = 0.0
        count = 0
        paired = False
        z = 0.0
        for row in image:
            new_row = []
            append = new_row.append
            for v in row:
                if type(v) is float:
                    # NaN 与 inf 均会使区间比较为 False
                    if not (0.0 <= v <= 1.0):
                        raise ValueError(
                            "像素值必须为 [0, 1] 内的有限浮点数，收到 %r" % (v,))
                elif isinstance(v, int) and not isinstance(v, bool):
                    if not (0 <= v <= 1):
                        raise ValueError(
                            "像素值必须为 [0, 1] 内的有限值，收到 %r" % (v,))
                    v = float(v)
                else:
                    raise ValueError("像素值必须为数值，收到 %r" % (v,))

                sigma = sqrt(s4 * v * (1.0 - v))
                if paired:
                    # 对偶样本 -z，减半高斯采样开销
                    n = -z * sigma
                    paired = False
                else:
                    z = gauss(0.0, 1.0)
                    n = z * sigma
                    paired = True

                y = v + n
                if y < 0.0:
                    y = 0.0
                elif y > 1.0:
                    y = 1.0
                append(y)
                sum_in += v
                sum_out += y
                count += 1
            out.append(new_row)

        # 迭代均值校正：让实际施加的噪声（含边界截断）经验均值趋零。
        # 中灰 / 对称内容首轮即满足容差、零额外开销。
        for _ in range(_MEAN_MAX_ITERS):
            mean_noise = (sum_out - sum_in) / count
            if abs(mean_noise) <= _MEAN_TOL:
                break
            new_sum_out = 0.0
            for new_row in out:
                for j in range(len(new_row)):
                    y = new_row[j] - mean_noise
                    if y < 0.0:
                        y = 0.0
                    elif y > 1.0:
                        y = 1.0
                    new_row[j] = y
                    new_sum_out += y
            sum_out = new_sum_out
        return out
