"""色度降噪（YCbCr 域 + 保亮度），仅使用 Python 标准库。

设计要点
--------
- 色彩空间：BT.601 full-range YCbCr。所有系数在 import 时由定义式
  （Kr=0.299, Kb=0.114, Kg=0.587）全精度推导，正/逆变换构成机器精度
  互逆对，逐像素往返误差约 1e-16（满足往返 <=1e-6、亮度 <=1e-12）。
- 只对 Cb/Cr 做对称 5x5 box（可分离，先水平后垂直，边界 replicate）：
  Y 通道原样保留 -> 亮度严格不变；对称核 -> 阶跃色边的边心零位移；
  5x5 box 对白噪声的标准差理论降幅 80%（>=50% 要求）。
- 输出 chroma = c + strength * (box(c) - c)；strength == 0 恒等返回。
- 流式两遍融合：逐行做（校验 + 分离 + 水平 5-tap 滑动窗），垂直方向用
  滚动列和 + 6 槽环形缓冲（错开进出窗口的同模槽位），内存 O(6W)，无第三方依赖。
- 逆变换不做 clamp：clamp 会改变像素从而破坏亮度严格不变；对有效输入
  逆变换本就是正变换的机器精度互逆运算。
"""

import math

# ---- BT.601 全精度系数（由 Kr/Kb/Kg 推导，正逆严格互逆）----
KR = 0.299
KB = 0.114
KG = 1.0 - KR - KB  # 0.587

# Cb = 0.5 + (B - Y) / (2*(1-Kb));  Cr = 0.5 + (R - Y) / (2*(1-Kr))
CB_SCALE = 1.0 / (2.0 * (1.0 - KB))
CR_SCALE = 1.0 / (2.0 * (1.0 - KR))
CB_R = -KR * CB_SCALE
CB_G = -KG * CB_SCALE
CB_B = (1.0 - KB) * CB_SCALE          # = 0.5
CR_R = (1.0 - KR) * CR_SCALE          # = 0.5
CR_G = -KG * CR_SCALE
CR_B = -KB * CR_SCALE

# 逆变换增益（作用于 Cb-0.5 / Cr-0.5）
GAIN_B = 2.0 * (1.0 - KB)             # 1.772
GAIN_R = 2.0 * (1.0 - KR)             # 1.402
GAIN_G_CR = -2.0 * KR * (1.0 - KR) / KG
GAIN_G_CB = -2.0 * KB * (1.0 - KB) / KG

_INV5 = 0.2


def _validate_channel(v):
    # 链式比较同时拦截 NaN / inf / 越界（NaN 参与比较恒为 False）
    if not isinstance(v, (int, float)) or not (0.0 <= v <= 1.0):
        raise ValueError("channel must be a finite number in [0, 1]")


class ChromaNoise:
    def __init__(self, strength):
        if not isinstance(strength, (int, float)):
            raise TypeError("strength must be a number")
        if not math.isfinite(strength):
            raise ValueError("strength must be finite")
        if strength < 0.0:
            raise ValueError("strength must be >= 0")
        self.strength = float(strength)

    # ---------------- 单像素 Y/C 分离与合并 ----------------
    def split(self, rgb):
        """RGB 像素 -> (Y, (Cb, Cr))。"""
        if not isinstance(rgb, (tuple, list)) or len(rgb) != 3:
            raise ValueError("pixel must be a sequence of exactly 3 channels")
        r, g, b = rgb
        _validate_channel(r)
        _validate_channel(g)
        _validate_channel(b)
        y = KR * r + KG * g + KB * b
        cb = 0.5 + CB_R * r + CB_G * g + CB_B * b
        cr = 0.5 + CR_R * r + CR_G * g + CR_B * b
        return (y, (cb, cr))

    def merge(self, ycc):
        """(Y, (Cb, Cr)) -> (R, G, B) tuple。"""
        if not isinstance(ycc, (tuple, list)) or len(ycc) != 2:
            raise ValueError("ycc must be (Y, (Cb, Cr))")
        y, chroma = ycc
        if not isinstance(chroma, (tuple, list)) or len(chroma) != 2:
            raise ValueError("ycc must be (Y, (Cb, Cr))")
        cb, cr = chroma
        dcb = cb - 0.5
        dcr = cr - 0.5
        r = y + GAIN_R * dcr
        g = y + GAIN_G_CB * dcb + GAIN_G_CR * dcr
        b = y + GAIN_B * dcb
        return (float(r), float(g), float(b))

    # ---------------- 输入形状归一化 ----------------
    @staticmethod
    def _as_rows(rgb):
        """单像素 / 扁平像素序列 / 多行图像 -> (kind, rows)。

        kind: 'pixel' | 'flat' | 'rows'。仅结构校验，像素值在热循环校验。
        """
        if isinstance(rgb, (str, bytes)) or not hasattr(rgb, "__len__"):
            raise TypeError("rgb must be a pixel tuple or a sequence of pixels")
        if len(rgb) == 0:
            raise ValueError("empty image")
        first = rgb[0]
        if isinstance(first, (int, float)):
            if len(rgb) != 3:
                raise ValueError("pixel must have exactly 3 channels")
            return "pixel", [[rgb]]
        if not isinstance(first, (tuple, list)) or len(first) == 0:
            raise ValueError("invalid pixel row")
        if isinstance(first[0], (int, float)):
            return "flat", [list(rgb)]
        return "rows", [list(row) for row in rgb]

    # ---------------- 去噪主入口 ----------------
    def apply(self, rgb):
        kind, rows = self._as_rows(rgb)
        s = self.strength

        if s == 0.0:
            # 强度 0 也必须先完成全部输入校验
            self._validate_all(rows)
            return self._identity(kind, rgb, rows)

        out_rows = self._denoise(rows, s)

        if kind == "pixel":
            return out_rows[0][0]
        if kind == "flat":
            return out_rows[0]
        if isinstance(rgb, tuple):
            return tuple(
                tuple(r) if isinstance(src, tuple) else r
                for r, src in zip(out_rows, rgb)
            )
        return out_rows

    @staticmethod
    def _validate_all(rows):
        validate = _validate_channel
        for row in rows:
            for p in row:
                if not isinstance(p, (tuple, list)) or len(p) != 3:
                    raise ValueError(
                        "pixel must be a sequence of exactly 3 channels")
                r, g, b = p
                validate(r)
                validate(g)
                validate(b)

    @staticmethod
    def _identity(kind, rgb, rows):
        if kind == "pixel":
            return tuple(rgb)
        if kind == "flat":
            return list(rgb)
        if isinstance(rgb, tuple):
            return tuple(
                tuple(r) if isinstance(src, tuple) else list(r)
                for r, src in zip(rows, rgb)
            )
        return [list(r) for r in rows]

    @staticmethod
    def _denoise(rows, s):
        """流式 5x5 box 色度降噪。

        每行：校验 + RGB->YCbCr + 水平 5-tap（滑动窗，边界 replicate）；
        垂直：滚动列和（replicate）+ 强度混合 + YCbCr->RGB。
        6 槽环形缓冲错开进/出窗口行（二者行号差 5），内存 O(6W)。
        """
        kr, kg, kb = KR, KG, KB
        cbr, cbg, cbb = CB_R, CB_G, CB_B
        crr, crg, crb = CR_R, CR_G, CR_B
        gr, gcb, gcr, gb = GAIN_R, GAIN_G_CB, GAIN_G_CR, GAIN_B
        validate = _validate_channel
        inv5 = _INV5
        one_minus = 1.0 - s

        h = len(rows)
        width = len(rows[0])

        # 环形缓冲（槽位 = 行号 % 6）
        ring_y = [None] * 6
        ring_cb = [None] * 6
        ring_cr = [None] * 6
        ring_hb = [None] * 6
        ring_hr = [None] * 6

        def process_row(idx):
            """校验 + 分离 + 水平 5-tap，结果入环，返回宽度。"""
            row = rows[idx]
            ys, cbs, crs = [], [], []
            for p in row:
                if not isinstance(p, (tuple, list)) or len(p) != 3:
                    raise ValueError(
                        "pixel must be a sequence of exactly 3 channels")
                pr, pg, pb = p
                validate(pr)
                validate(pg)
                validate(pb)
                ys.append(kr * pr + kg * pg + kb * pb)
                cbs.append(0.5 + cbr * pr + cbg * pg + cbb * pb)
                crs.append(0.5 + crr * pr + crg * pg + crb * pb)

            w = len(cbs)
            hcb = [0.0] * w
            hcr = [0.0] * w
            i1 = 1 if w > 1 else 0
            i2 = 2 if w > 2 else i1
            # j=0 窗口行内索引 0,0,0,1,2（replicate）
            ab = cbs[0] * 3.0 + cbs[i1] + cbs[i2]
            ar = crs[0] * 3.0 + crs[i1] + crs[i2]
            hcb[0] = ab * inv5
            hcr[0] = ar * inv5
            for j in range(1, w):
                rin = cbs[j + 2] if j + 2 < w else cbs[w - 1]
                lout = cbs[j - 3] if j - 3 >= 0 else cbs[0]
                ab += rin - lout
                rin = crs[j + 2] if j + 2 < w else crs[w - 1]
                lout = crs[j - 3] if j - 3 >= 0 else crs[0]
                ar += rin - lout
                hcb[j] = ab * inv5
                hcr[j] = ar * inv5

            slot = idx % 6
            ring_y[slot] = ys
            ring_cb[slot] = cbs
            ring_cr[slot] = crs
            ring_hb[slot] = hcb
            ring_hr[slot] = hcr
            return w

        # 先处理前 min(3, H) 行，供输出第 0 行的垂直窗口使用
        for i in range(min(3, h)):
            process_row(i)

        # 输出行 r=0 的垂直窗口，覆盖 clamp(-2)..clamp(2) 共 5 行；
        # 用统一的 clamp 索引处理 H<5 时的 replicate 边界
        def clamp_row(i):
            return i if i < h else h - 1

        idx0, idx1, idx2 = clamp_row(0), clamp_row(1), clamp_row(2)
        sum_b = [0.0] * width
        sum_r = [0.0] * width
        for vi in (idx0, idx0, idx0, idx1, idx2):
            hb_i, hr_i = ring_hb[vi], ring_hr[vi]
            sum_b = [a + b_ for a, b_ in zip(sum_b, hb_i)]
            sum_r = [a + b_ for a, b_ in zip(sum_r, hr_i)]

        out = [None] * h
        for r in range(h):
            if r > 0 and r + 2 < h:
                process_row(r + 2)
            if r > 0:
                # 进 / 出垂直窗口的行（replicate 边界）
                in_idx = r + 2 if r + 2 < h else h - 1
                out_idx = r - 3 if r - 3 >= 0 else 0
                in_b, in_r = ring_hb[in_idx % 6], ring_hr[in_idx % 6]
                out_b, out_r = ring_hb[out_idx % 6], ring_hr[out_idx % 6]
            else:
                in_b = in_r = out_b = out_r = None

            slot = r % 6
            ys = ring_y[slot]
            cbs = ring_cb[slot]
            crs = ring_cr[slot]
            w = len(ys)
            row_out = [None] * w
            sb = sum_b
            sr = sum_r
            if r == 0:
                for j in range(w):
                    vcb = sb[j] * inv5
                    vcr = sr[j] * inv5
                    cb = one_minus * cbs[j] + s * vcb
                    cr = one_minus * crs[j] + s * vcr
                    y = ys[j]
                    dcb = cb - 0.5
                    dcr = cr - 0.5
                    row_out[j] = (y + gr * dcr,
                                  y + gcb * dcb + gcr * dcr,
                                  y + gb * dcb)
            else:
                # 滚动更新与逆变换融合在同一内层循环，避免额外列表分配
                for j in range(w):
                    vb = sb[j] + in_b[j] - out_b[j]
                    vr = sr[j] + in_r[j] - out_r[j]
                    sb[j] = vb
                    sr[j] = vr
                    vcb = vb * inv5
                    vcr = vr * inv5
                    cb = one_minus * cbs[j] + s * vcb
                    cr = one_minus * crs[j] + s * vcr
                    y = ys[j]
                    dcb = cb - 0.5
                    dcr = cr - 0.5
                    row_out[j] = (y + gr * dcr,
                                  y + gcb * dcb + gcr * dcr,
                                  y + gb * dcb)
            out[r] = row_out

        return out

    # ---------------- 色度噪声度量 ----------------
    def noise_std(self, rgb):
        """Cb/Cr 全部样本的汇总总体标准差（population std）。"""
        _, rows = self._as_rows(rgb)
        self._validate_all(rows)
        n = 0
        s1 = 0.0
        s2 = 0.0
        cbr, cbg, cbb = CB_R, CB_G, CB_B
        crr, crg, crb = CR_R, CR_G, CR_B
        for row in rows:
            for r, g, b in row:
                cb = 0.5 + cbr * r + cbg * g + cbb * b
                cr = 0.5 + crr * r + crg * g + crb * b
                s1 += cb + cr
                s2 += cb * cb + cr * cr
                n += 2
        mean = s1 / n
        var = s2 / n - mean * mean
        if var < 0.0:
            var = 0.0
        return math.sqrt(var)
