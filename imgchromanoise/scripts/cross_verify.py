"""独立参考实现交叉验证 + 边界/形状测试。"""
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "imgchromanoise"))

from core import ChromaNoise, KR, KG, KB, CB_R, CB_G, CB_B, CR_R, CR_G, CR_B, \
    GAIN_R, GAIN_G_CB, GAIN_G_CR, GAIN_B  # noqa: E402

random.seed(7)
fails = 0


def check(name, ok, detail=""):
    global fails
    print(("PASS" if ok else "FAIL"), name, detail)
    if not ok:
        fails += 1


def reference_apply(rows, s):
    """朴素嵌套循环：分离 -> 5x5 box(replicate) -> blend -> 合并。"""
    h = len(rows)
    w = max(len(r) for r in rows)
    Y, Cb, Cr = [], [], []
    for row in rows:
        ys, cbs, crs = [], [], []
        for (r, g, b) in row:
            ys.append(KR * r + KG * g + KB * b)
            cbs.append(0.5 + CB_R * r + CB_G * g + CB_B * b)
            crs.append(0.5 + CR_R * r + CR_G * g + CR_B * b)
        Y.append(ys)
        Cb.append(cbs)
        Cr.append(crs)

    def box(plane, ci, ri):
        tot = 0.0
        for dr in (-2, -1, 0, 1, 2):
            rr = min(h - 1, max(0, ri + dr))
            for dc in (-2, -1, 0, 1, 2):
                cc = min(w - 1, max(0, ci + dc))
                tot += plane[rr][cc]
        return tot / 25.0

    out = []
    for ri in range(h):
        row = []
        for ci in range(w):
            bcb = box(Cb, ci, ri)
            bcr = box(Cr, ci, ri)
            cb = Cb[ri][ci] + s * (bcb - Cb[ri][ci])
            cr = Cr[ri][ci] + s * (bcr - Cr[ri][ci])
            y = Y[ri][ci]
            dcb, dcr = cb - 0.5, cr - 0.5
            row.append((y + GAIN_R * dcr,
                        y + GAIN_G_CB * dcb + GAIN_G_CR * dcr,
                        y + GAIN_B * dcb))
        out.append(row)
    return out


# ---------- 1. 多尺寸、多强度与参考实现逐元素比对 ----------
for h in (1, 2, 3, 4, 5, 6, 8):
    for w in (1, 2, 3, 4, 5, 7):
        for s in (0.3, 1.0):
            rows = [[(random.random(), random.random(), random.random())
                     for _ in range(w)] for _ in range(h)]
            got = ChromaNoise(s).apply(rows)
            exp = reference_apply(rows, s)
            worst = max(abs(got[i][j][k] - exp[i][j][k])
                        for i in range(h) for j in range(w) for k in range(3))
            check(f"match ref {h}x{w} s={s}", worst <= 1e-12, f"worst={worst:.2e}")

# ---------- 2. 输入形状保持 ----------
px = (0.2, 0.4, 0.6)
check("pixel -> tuple", isinstance(ChromaNoise(1.0).apply(px), tuple)
      and len(ChromaNoise(1.0).apply(px)) == 3)

flat = [(0.1, 0.2, 0.3), (0.4, 0.5, 0.6), (0.7, 0.8, 0.9)]
got_flat = ChromaNoise(1.0).apply(flat)
check("flat -> flat list", isinstance(got_flat, list)
      and len(got_flat) == 3 and isinstance(got_flat[0], tuple))

rows_list = [[(0.1, 0.2, 0.3)], [(0.4, 0.5, 0.6)]]
got_rows = ChromaNoise(1.0).apply(rows_list)
check("rows(list) -> list", isinstance(got_rows, list)
      and isinstance(got_rows[0], list))

rows_tup = tuple(tuple(r) for r in rows_list)
got_tup = ChromaNoise(1.0).apply(rows_tup)
check("rows(tuple) -> tuple of tuples",
      isinstance(got_tup, tuple) and isinstance(got_tup[0], tuple))

# ---------- 3. 强度 0 各类形状逐值恒等 ----------
z = ChromaNoise(0.0)
check("pixel identity", z.apply(px) == px)
check("flat identity", z.apply(flat) == flat)
check("rows identity", z.apply(rows_list) == rows_list)

# ---------- 4. 异常类型可区分：强度 ----------
def expect(fn, exc):
    try:
        fn()
    except exc:
        return True
    except Exception:  # noqa: BLE001
        return False
    return False


check("strength TypeError", expect(lambda: ChromaNoise("x"), TypeError))
check("strength None TypeError", expect(lambda: ChromaNoise(None), TypeError))
check("strength bool accepted", ChromaNoise(True).strength == 1.0
      and ChromaNoise(False).strength == 0.0)
check("strength int accepted", ChromaNoise(2).strength == 2.0)
check("strength neg ValueError", expect(lambda: ChromaNoise(-0.5), ValueError))
check("strength nan ValueError",
      expect(lambda: ChromaNoise(float("nan")), ValueError))
check("strength inf ValueError",
      expect(lambda: ChromaNoise(float("inf")), ValueError))

# ---------- 5. 异常像素 ----------
cn = ChromaNoise(1.0)
check("2ch ValueError", expect(lambda: cn.apply((0.1, 0.2)), ValueError))
check("4ch ValueError", expect(lambda: cn.apply((0.1, 0.2, 0.3, 0.4)), ValueError))
check("nan ValueError",
      expect(lambda: cn.apply((float("nan"), 0.1, 0.1)), ValueError))
check("inf ValueError",
      expect(lambda: cn.apply((float("inf"), 0.1, 0.1)), ValueError))
check(">1 ValueError", expect(lambda: cn.apply((1.01, 0.1, 0.1)), ValueError))
check("<0 ValueError", expect(lambda: cn.apply((-0.01, 0.1, 0.1)), ValueError))
check("boundary 0/1 accepted",
      isinstance(cn.apply((0.0, 1.0, 0.5)), tuple))
check("empty ValueError", expect(lambda: cn.apply([]), ValueError))
check("garbage TypeError", expect(lambda: cn.apply(123), (TypeError, ValueError)))

# ---------- 6. 大图里混入坏像素也要报错（热循环校验）----------
big = [[(random.random(),) * 3 for _ in range(10)] for _ in range(10)]
big[7][3] = (0.5, 0.5)  # 坏像素埋在中间
check("interior bad pixel", expect(lambda: cn.apply(big), ValueError))

# ---------- 7. noise_std：纯灰图色度恒定 -> 0 ----------
gray = [[(0.5, 0.5, 0.5) for _ in range(8)] for _ in range(8)]
check("gray noise_std == 0", cn.noise_std(gray) == 0.0)

print()
print("FAILURES:", fails)
sys.exit(1 if fails else 0)
