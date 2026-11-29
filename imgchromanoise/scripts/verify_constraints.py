"""题面硬约束验证（非交付测试，放在 scripts 下，验收用 tests/）。"""
import math
import os
import random
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "imgchromanoise"))

from core import ChromaNoise  # noqa: E402

random.seed(42)


def make_noisy(h, w, base=(0.5, 0.5, 0.5), sigma=0.04):
    """固定亮度、仅在色度（Cb/Cr）叠加 iid 噪声。

    在 YCbCr 域加噪后逆变换回 RGB：噪声全部位于 chroma，
    正好对应「色度降噪」的目标信号模型。基色取中性灰并限制噪声
    幅度，保证逆变换结果落在合法的 [0,1] 区间。
    """
    cn = ChromaNoise(1.0)
    y0, (cb0, cr0) = cn.split(base)
    rows = []
    for _ in range(h):
        row = []
        for _ in range(w):
            cb = cb0 + random.gauss(0.0, sigma)
            cr = cr0 + random.gauss(0.0, sigma)
            r, g, b = cn.merge((y0, (cb, cr)))
            row.append((min(1.0, max(0.0, r)),
                        min(1.0, max(0.0, g)),
                        min(1.0, max(0.0, b))))
        rows.append(row)
    return rows


def check(name, ok, detail=""):
    print(("PASS" if ok else "FAIL"), name, detail)
    if not ok:
        check.failed += 1
check.failed = 0


# ---------- 1. 亮度严格不变（多像素、多强度）----------
# 直接用 BT.601 公式算亮度，避免 split 的输入范围校验（大强度可能产生越界输出）
def luma_of(p):
    r, g, b = p
    return 0.299 * r + 0.587 * g + 0.114 * b


img = make_noisy(40, 50)
for s in (0.0, 0.25, 0.5, 1.0, 2.0):
    cn = ChromaNoise(s)
    out = cn.apply(img)
    worst = 0.0
    for r0, r1 in zip(img, out):
        for p0, p1 in zip(r0, r1):
            worst = max(worst, abs(luma_of(p0) - luma_of(p1)))
    check(f"luma_keep s={s}", worst <= 1e-12, f"worst={worst:.3e}")

# ---------- 2. 往返 YCbCr 变换 <=1e-6（随机像素 + 大量样本）----------
cn = ChromaNoise(1.0)
worst_rt = 0.0
for _ in range(10000):
    p = (random.random(), random.random(), random.random())
    rt = cn.merge(cn.split(p))
    worst_rt = max(worst_rt, max(abs(a - b) for a, b in zip(rt, p)))
check("roundtrip <=1e-6", worst_rt <= 1e-6, f"worst={worst_rt:.3e}")

# ---------- 3. 色度噪声标准差下降 >=50% ----------
big = make_noisy(200, 200)
cn = ChromaNoise(1.0)
n0 = cn.noise_std(big)
n1 = cn.noise_std(cn.apply(big))
ratio = n1 / n0
check("chroma noise std drop >=50%", ratio <= 0.5, f"{n0:.4f} -> {n1:.4f} ({ratio:.1%})")

# ---------- 4. 色边位置不移动 <=0.5px ----------
# 构造左右两半不同色度的阶跃边，Cb 剖面的质心位置在处理前后比较。
W, H = 64, 8
edge = []
for i in range(H):
    row = []
    for j in range(W):
        if j < W // 2:
            row.append((0.8, 0.2, 0.2))   # 左：红
        else:
            row.append((0.2, 0.2, 0.8))   # 右：蓝
    edge.append(row)
cn = ChromaNoise(1.0)
out = cn.apply(edge)


def edge_center(im):
    # 用中间一行的 Cb 剖面，取两侧均值的中值所在位置（亚像素插值）
    mid = len(im) // 2
    cb = [0.5 + -0.168736 * p[0] + -0.331264 * p[1] + 0.5 * p[2]
          for p in im[mid]]
    lo, hi = min(cb), max(cb)
    half = 0.5 * (lo + hi)
    for j in range(1, len(cb)):
        if (cb[j - 1] - half) * (cb[j] - half) <= 0:
            # 线性插值亚像素位置
            t = (half - cb[j - 1]) / (cb[j] - cb[j - 1])
            return (j - 1) + t
    return float("nan")


c0, c1 = edge_center(edge), edge_center(out)
check("edge position shift <=0.5px", abs(c0 - c1) <= 0.5,
      f"before={c0:.3f} after={c1:.3f} shift={abs(c0-c1):.3e}")

# ---------- 5. 强度 0 恒等（值完全相等，多种形状）----------
for shape, data in (
    ("pixel", (0.3, 0.5, 0.7)),
    ("flat", [(0.1 * k, 0.2, 0.3) for k in range(5)]),
    ("rows", [[(0.1, 0.2, 0.3), (0.4, 0.5, 0.6)],
              [(0.7, 0.8, 0.9), (0.2, 0.3, 0.4)]]),
):
    out0 = ChromaNoise(0.0).apply(data)
    if shape == "pixel":
        same = all(abs(a - b) == 0.0 for a, b in zip(out0, data))
    elif shape == "flat":
        same = all(abs(a - b) == 0.0
                   for r0, r1 in zip(out0, data) for a, b in zip(r0, r1))
    else:
        same = all(abs(a - b) == 0.0
                   for ro, ri in zip(out0, data)
                   for p0, p1 in zip(ro, ri) for a, b in zip(p0, p1))
    check(f"identity s=0 ({shape})", same)

# ---------- 6. 100 万像素性能 <=800ms ----------
mp = make_noisy(1000, 1000, sigma=0.04)
cn = ChromaNoise(1.0)
t0 = time.perf_counter()
cn.apply(mp)
dt = time.perf_counter() - t0
check("1MP runtime <=800ms", dt <= 0.8, f"{dt*1000:.0f} ms")

# ---------- 7. 非法强度可区分报错 ----------
for bad in (-0.01, -1.0, float("inf"), float("-inf"), float("nan"), "1", None):
    try:
        ChromaNoise(bad)
        check(f"bad strength {bad!r} rejected", False, "no error")
    except (ValueError, TypeError):
        check(f"bad strength {bad!r} rejected", True)

# ---------- 8. 非法像素报错 ----------
cn = ChromaNoise(1.0)
bad_pixels = [
    (0.5, 0.5),                       # 通道数错
    (1.5, 0.0, 0.0),                  # 越界上
    (-0.1, 0.0, 0.0),                 # 越界下
    (float("nan"), 0.0, 0.0),         # NaN
    (float("inf"), 0.0, 0.0),         # inf
    ("0.5", 0.0, 0.0),                # 类型错
]
for bp in bad_pixels:
    try:
        cn.apply(bp)
        check(f"bad pixel {bp} rejected", False, "no error")
    except (ValueError, TypeError):
        check(f"bad pixel {bp} rejected", True)

# ---------- 9. 确定性 + 返回类型/不修改输入 ----------
a = cn.apply(img)
b = cn.apply(img)
check("deterministic", a == b)
# 输入不可变：用同样种子重新生成一份对照
random.seed(42)
ref = make_noisy(40, 50)
check("input untouched", ref == img)
check("output floats pixel", isinstance(ChromaNoise(1.0).apply((0.1, 0.2, 0.3))[0], float))
check("noise_std is float", isinstance(cn.noise_std(img), float))

# ---------- 10. 标准强度(<=1)下输出始终在 [0,1] ----------
std_out = ChromaNoise(1.0).apply(big)
worst_oob = 0.0
for row in std_out:
    for p in row:
        worst_oob = max(worst_oob, max(0.0 - min(p), max(p) - 1.0))
check("output in [0,1] at s=1", worst_oob <= 0.0, f"worst_oob={worst_oob:.3e}")

print()
print("FAILURES:", check.failed)
sys.exit(1 if check.failed else 0)
