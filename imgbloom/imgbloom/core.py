"""imgbloom 核心 API：阈值提取 + 多级 2x2 面积降采样 + 能量守恒合成（仅标准库）。"""

import math

__all__ = ["Bloom"]


def _validate_image(image):
    """校验二维图像，返回全新的 float 行（不修改输入）。"""
    if not isinstance(image, (list, tuple)) or len(image) == 0:
        raise ValueError("图像必须是非空的二维序列")
    first = image[0]
    if not isinstance(first, (list, tuple)) or len(first) == 0:
        raise ValueError("图像行必须是非空序列")
    width = len(first)
    rows = []
    is_finite = math.isfinite
    for row in image:
        if not isinstance(row, (list, tuple)) or len(row) != width:
            raise ValueError("图像各行长度必须一致（矩形图像）")
        new_row = [0.0] * width
        for j, x in enumerate(row):
            if not isinstance(x, (int, float)) or isinstance(x, bool):
                raise TypeError("像素值必须是数值")
            v = float(x)
            if not is_finite(v):
                raise ValueError("像素值必须有限，不能为 NaN 或 Inf")
            new_row[j] = v
        rows.append(new_row)
    return rows, len(rows), width


def _downsample(rows, h, w):
    """2x2 面积平均降采样；奇数高/宽时边缘块按实际覆盖像素数平均。"""
    odd_w = w & 1
    out = []
    i = 0
    while i + 1 < h:
        r0 = rows[i]
        r1 = rows[i + 1]
        new_row = [(a + b + c + d) / 4.0
                   for a, b, c, d in zip(r0[0::2], r0[1::2],
                                         r1[0::2], r1[1::2])]
        if odd_w:
            new_row.append((r0[-1] + r1[-1]) / 2.0)
        out.append(new_row)
        i += 2
    if i < h:  # 奇数高：最后一行没有垂直配对
        r0 = rows[i]
        new_row = [(a + b) / 2.0 for a, b in zip(r0[0::2], r0[1::2])]
        if odd_w:
            new_row.append(r0[-1])
        out.append(new_row)
    return out


def _upsample_to(rows, sh, sw, th, tw):
    """最近邻 2x 放大到目标尺寸（目标尺寸与当前尺寸之差为 2 的幂次关系）。"""
    cur = rows
    ch, cw = sh, sw
    while ch < th or cw < tw:
        nh = min(ch * 2, th)
        nw = min(cw * 2, tw)
        expanded = []
        for r in cur:
            if nw == cw * 2:
                er = [0.0] * nw
                er[0::2] = r
                er[1::2] = r
            elif nw == cw * 2 - 1:
                er = [0.0] * nw
                er[0::2] = r
                er[1::2] = r[:-1]
            else:
                er = r[:]
            expanded.append(er)
        if nh > ch:
            result = []
            for j, er in enumerate(expanded):
                result.append(er)
                if 2 * j + 1 < nh:
                    result.append(er[:])
            cur = result
        else:
            cur = expanded
        ch, cw = nh, nw
    return cur


class Bloom:
    """泛光：阈值高亮提取 + 多级 2x2 面积平均金字塔 + 加权合成。"""

    def __init__(self, threshold, levels):
        if not isinstance(threshold, (int, float)) or isinstance(threshold, bool):
            raise ValueError("threshold 必须是数值")
        threshold = float(threshold)
        if not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold 必须落在 [0, 1] 区间")
        if not isinstance(levels, int) or isinstance(levels, bool) or levels < 1:
            raise ValueError("levels 必须是 >= 1 的整数")
        self.threshold = threshold
        self.levels = levels
        # 等权权重，末位补差保证求和严格等于 1.0
        unit = 1.0 / levels
        self._weights = [unit] * (levels - 1) + [1.0 - unit * (levels - 1)]

    def weights(self):
        """各级权重（列表，和严格为 1）。"""
        return self._weights[:]

    def threshold_map(self, image):
        """阈值提取：只保留高亮像素，未超阈值位置严格为 0.0。"""
        rows, _, _ = _validate_image(image)
        t = self.threshold
        return [[v if v > t else 0.0 for v in row] for row in rows]

    def pyramid(self, image):
        """高亮图的多级降采样金字塔，长度等于 levels。"""
        bright = self.threshold_map(image)
        h = len(bright)
        w = len(bright[0])
        levels = self.levels
        pyramid = [bright]
        cur = bright
        ch, cw = h, w
        for _ in range(1, levels):
            cur = _downsample(cur, ch, cw)
            pyramid.append(cur)
            ch = (ch + 1) // 2
            cw = (cw + 1) // 2
        return pyramid

    def apply(self, image, strength):
        """对图像施加泛光，返回同尺寸的新二维列表（输入不被修改）。"""
        rows, h, w = _validate_image(image)
        if not isinstance(strength, (int, float)) or isinstance(strength, bool):
            raise ValueError("strength 必须是数值")
        strength = float(strength)
        if not math.isfinite(strength) or strength < 0.0:
            raise ValueError("strength 必须是 >= 0 的有限数")
        if strength == 0.0:
            return [row[:] for row in rows]

        t = self.threshold
        bright = [[v if v > t else 0.0 for v in row] for row in rows]

        # 多级降采样金字塔
        pyramid = [bright]
        cur = bright
        ch, cw = h, w
        for _ in range(1, self.levels):
            cur = _downsample(cur, ch, cw)
            pyramid.append(cur)
            ch = (ch + 1) // 2
            cw = (cw + 1) // 2

        weights = self._weights
        # 由粗到细累积加权泛光层（线性合并，只需逐级一次上采样）
        last = pyramid[-1]
        w_last = weights[-1]
        acc = [[w_last * x for x in r] for r in last]
        ah, aw = ch, cw
        for k in range(self.levels - 2, -1, -1):
            target = pyramid[k]
            th, tw = len(target), len(target[0])
            if ah < th or aw < tw:
                acc = _upsample_to(acc, ah, aw, th, tw)
                ah, aw = th, tw
            wk = weights[k]
            acc = [[a + wk * x for a, x in zip(ar, tr)]
                   for ar, tr in zip(acc, target)]

        # 掩码：未超阈值像素不接收任何泛光（合成后严格保持原值），同时统计能量
        bloom_energy = 0.0
        bright_energy = 0.0
        for ar, br in zip(acc, bright):
            ar[:] = [x if m != 0.0 else 0.0 for x, m in zip(ar, br)]
            bloom_energy += sum(ar)
            bright_energy += sum(br)

        # 能量重归一化：把泛光层总能量校正回高亮能量（面积平均在奇数尺寸时
        # 存在边缘像素计数差异，此步同时消除该误差）
        scale = bright_energy / bloom_energy if bloom_energy > 0.0 else 0.0
        s = strength
        om = 1.0 - s
        out = []
        for vr, br, ar in zip(rows, bright, acc):
            out.append([
                v if m == 0.0 else s * a * scale + om * v
                for v, m, a in zip(vr, br, ar)
            ])

        # 削顶再分配（capped water-filling）：超过 1.0 的部分按未饱和像素的
        # 剩余余量比例重新分配，保证取值落在 [0, 1] 且总能量不损失（迭代到
        # 单像素残差 < 1e-12）。无超阈值像素时一次扫描即可快速通过。
        n_pixels = h * w
        tol = 1e-12 * n_pixels
        capped = [[False] * w for _ in range(h)]
        for _ in range(64):
            overflow = 0.0
            headroom = 0.0
            new_caps = 0
            for i in range(h):
                out_r = out[i]
                cap_r = capped[i]
                bm_r = bright[i]
                for j in range(w):
                    if bm_r[j] == 0.0 or cap_r[j]:
                        continue
                    v = out_r[j]
                    if v > 1.0:
                        overflow += v - 1.0
                        cap_r[j] = True
                        new_caps += 1
                        out_r[j] = 1.0
                    else:
                        headroom += 1.0 - v
            if overflow == 0.0 or new_caps == 0:
                break
            if headroom == 0.0:
                # 所有高亮像素均已饱和：无余量可分配（仅当输入本身全部为 1.0）
                break
            ratio = overflow / headroom
            for i in range(h):
                out_r = out[i]
                cap_r = capped[i]
                bm_r = bright[i]
                for j in range(w):
                    if bm_r[j] == 0.0 or cap_r[j]:
                        continue
                    out_r[j] += ratio * (1.0 - out_r[j])
            # 再分配后仍可能产生的残差（解析上界），低于容忍度即收敛
            if overflow * ratio <= tol:
                break
        return out
