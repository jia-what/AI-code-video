"""第4段 微表情公式里的肖像：三种备选画法（A 金色圆盘剪影侧脸 / B 发光线稿侧脸 / C 漂浮金色五官）。
每种 draw_*(cv, t, st) 画到 cv 上，返回四个五官锚点 {"brow","eye","mouth","chest"}（画面坐标），给标签引线用。
st: draw(0..1 画出进度) / lit {"eye","lip","brow"} / breath(像素) / op。"""
import math
import numpy as np, cv2
import sys
R = sys.modules["render"] if "render" in sys.modules else sys.modules["__main__"]   # 由 render.py 延迟导入
W, H, L, place, draw_line, partial, clamp, prog, eo, eio, eback, AMBER, CREAM, dot = (
    getattr(R, n) for n in "W H L place draw_line partial clamp prog eo eio eback AMBER CREAM dot".split())

GOLD_HI = np.array([1.00, 0.80, 0.45], np.float32)
GOLD = np.array([0.94, 0.62, 0.26], np.float32)
GOLD_LO = np.array([0.62, 0.32, 0.10], np.float32)
INK = np.array([0.030, 0.028, 0.032], np.float32)
IVORY = np.array([0.96, 0.91, 0.81], np.float32)


# ------------------------------------------------------------------ 几何小工具
def crs(pts, n=10, closed=False):
    """Catmull-Rom 样条加密。"""
    P = np.asarray(pts, np.float32)
    if closed:
        P = np.vstack([P[-1:], P, P[:2]])
    else:
        P = np.vstack([P[:1], P, P[-1:]])
    out = []
    for i in range(1, len(P) - 2):
        p0, p1, p2, p3 = P[i - 1], P[i], P[i + 1], P[i + 2]
        for u in np.linspace(0, 1, n, endpoint=False):
            u2, u3 = u * u, u * u * u
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * u + (2 * p0 - 5 * p1 + 4 * p2 - p3) * u2 + (-p0 + 3 * p1 - 3 * p2 + p3) * u3))
    out.append(P[-2])
    return np.array(out, np.float32)


def taper(pts, w0, w1, wm=None):
    """沿折线生成变宽笔画的多边形（两端 w0/w1，中间 wm）。"""
    P = np.asarray(pts, np.float32)
    d = np.gradient(P, axis=0)
    n = np.stack([-d[:, 1], d[:, 0]], -1)
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-6
    u = np.linspace(0, 1, len(P))[:, None]
    if wm is None:
        w = w0 * (1 - u) + w1 * u
    else:
        w = np.where(u < 0.5, w0 + (wm - w0) * (u / 0.5), wm + (w1 - wm) * ((u - 0.5) / 0.5))
    return np.vstack([P + n * w / 2, (P - n * w / 2)[::-1]])


def _box(pts, pad):
    x0, y0 = np.floor(pts.min(0)).astype(int) - pad
    x1, y1 = np.ceil(pts.max(0)).astype(int) + pad
    x0, y0 = max(x0, -pad), max(y0, -pad); x1, y1 = min(x1, W + pad), min(y1, H + pad)      # 只算画面内
    return x0, y0, max(2, x1 - x0), max(2, y1 - y0)


def mask_poly(pts, pad=8, feather=1.0):
    pts = np.asarray(pts, np.float32)
    x0, y0, w, h = _box(pts, pad)
    m = np.zeros((h, w), np.float32)
    cv2.fillPoly(m, [np.int32((pts - [x0, y0]) * 8)], 1.0, cv2.LINE_AA, shift=3)
    if feather > 0:
        m = cv2.GaussianBlur(m, (0, 0), feather)
    return m, x0, y0


def put_mask(cv, m, x0, y0, col_img, op=1.0):
    """col_img: (h,w,3) 或 (3,) 颜色。"""
    if op <= 0.003:
        return
    c = col_img if np.ndim(col_img) == 3 else np.ones(m.shape + (3,), np.float32) * col_img
    place(cv, L(c * m[..., None], m), x0, y0, op=op)


def vgrad(h, w, top, bot, gamma=1.0):
    u = (np.linspace(0, 1, h, dtype=np.float32) ** gamma)[:, None, None]
    return np.broadcast_to(top * (1 - u) + bot * u, (h, w, 3)).astype(np.float32)


def halftone(inten, cell=7.0, ox=0, oy=0):
    h, w = inten.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    fx = ((xx + ox) % cell) - cell / 2; fy = ((yy + oy) % cell) - cell / 2
    dd = np.sqrt(fx ** 2 + fy ** 2) / (cell * 0.62)
    return np.clip((inten - dd) * 4 + 0.5, 0, 1)


def glow_mask(cv, m, x0, y0, col, op, sigma=10, k=0.8):
    g = cv2.GaussianBlur(m, (0, 0), sigma) * k
    put_mask(cv, g, x0, y0, col, op)


# ------------------------------------------------------------------ 侧脸轮廓（朝右，头高 = 1）
PROFILE = [(0.22, -0.42), (0.29, -0.30), (0.32, -0.18), (0.335, -0.06), (0.318, 0.000), (0.330, 0.045), (0.360, 0.100),
           (0.395, 0.155), (0.390, 0.180), (0.352, 0.193), (0.342, 0.205), (0.352, 0.238), (0.356, 0.250), (0.338, 0.270),
           (0.350, 0.290), (0.344, 0.310), (0.322, 0.335), (0.338, 0.385), (0.330, 0.435), (0.300, 0.472), (0.240, 0.495),
           (0.140, 0.510), (0.105, 0.555), (0.110, 0.680), (0.140, 0.790), (0.300, 0.880), (0.580, 0.970), (0.680, 1.050)]
PROFILE_BACK = [(-0.72, 1.05), (-0.62, 0.97), (-0.50, 0.90), (-0.47, 0.70), (-0.48, 0.45), (-0.50, 0.20), (-0.50, -0.05),
                (-0.46, -0.28), (-0.36, -0.45), (-0.20, -0.555), (0.00, -0.58), (0.14, -0.55), (0.21, -0.48)]
HAIRLINE = [(0.22, -0.42), (0.12, -0.38), (0.02, -0.28), (-0.10, -0.10), (-0.15, 0.15), (-0.20, 0.45), (-0.26, 0.72),
            (-0.36, 0.90)]
EAR = [(-0.005, -0.03), (-0.06, -0.05), (-0.09, 0.02), (-0.075, 0.11), (-0.03, 0.15), (0.0, 0.13)]
LIP_I = (10, 16)                                  # PROFILE 里嘴唇那一段
P_EYE = (0.262, 0.000); P_BROW = [(0.185, -0.072), (0.245, -0.088), (0.308, -0.072)]
P_LIP = (0.345, 0.270); P_CHEST = (0.18, 0.92)


def profile_xf(c, s):
    c = np.asarray(c, np.float32)
    return lambda p: np.asarray(p, np.float32) * s + c


def profile_poly(xf, breath=0.0):
    front = crs(PROFILE, 8)
    back = crs(PROFILE_BACK, 8)
    pts = np.vstack([front, back])
    pts = xf(pts)
    # 呼吸：胸口/肩膀那一截往上抬
    yb = xf(np.array([[0, 0.75]]))[0, 1]
    k = np.clip((pts[:, 1] - yb) / 60, 0, 1)
    pts[:, 1] -= breath * k
    return pts


def head_units(st):
    return st.get("s", 470.0)


# ------------------------------------------------------------------ A：金色网点圆盘 + 黑色侧脸剪影
def draw_A(cv, t, st):
    op = st.get("op", 1.0); dq = st.get("draw", 1.0); lit = st.get("lit", {}); br = st.get("breath", 0.0)
    c = np.array(st.get("c", (720, 368)), np.float32); s = head_units(st)
    xf = profile_xf(c, s)
    # 圆盘：从中心长出来
    dqa = eo(prog(dq, 0.0, 0.55))
    R0 = 0.70 * s * dqa
    dop = st.get("disc_op", 1.0)
    if R0 > 2 and dop > 0.003 and R0 < 1400:
        dc = c + np.array([-0.04 * s, -0.02 * s])
        Rr = int(R0) + 4
        yy, xx = np.mgrid[-Rr:Rr, -Rr:Rr].astype(np.float32)
        r = np.sqrt(xx ** 2 + yy ** 2)
        m = np.clip(R0 - r + 0.5, 0, 1)
        inten = np.clip(1.05 - (np.sqrt((xx + 0.35 * R0) ** 2 + (yy + 0.35 * R0) ** 2) / (R0 * 1.6 + 1)), 0, 1)
        dots = halftone(inten * 0.9 + 0.08, 6.5)
        col = GOLD_LO[None, None] * (1 - inten[..., None]) + GOLD[None, None] * inten[..., None]
        col = col * (0.78 + 0.22 * dots[..., None]) + GOLD_HI * 0.18 * (dots * inten)[..., None]
        rng = np.random.default_rng(5)
        col = col * (0.94 + 0.06 * rng.random(m.shape, dtype=np.float32))[..., None]
        gp = 80                                                            # 光晕留边，免得被方框截断
        glow = cv2.GaussianBlur(np.pad(m, gp), (0, 0), 26) * 0.55
        put_mask(cv, glow, int(dc[0] - Rr) - gp, int(dc[1] - Rr) - gp, GOLD, op * 0.5 * dop)
        place(cv, L(col.astype(np.float32) * m[..., None], m), int(dc[0] - Rr), int(dc[1] - Rr), op=op * dop)
    # 剪影：从下往上“升”出来
    sq = eio(prog(dq, 0.25, 0.85))
    if sq > 0:
        pts = profile_poly(xf, br)
        pts = pts + np.array([0, 40 * (1 - sq)])
        m, x0, y0 = mask_poly(pts, 6, 1.0)
        yy = np.arange(m.shape[0], dtype=np.float32)[:, None] + y0
        m = m * np.clip((900 - yy) / 90, 0, 1)                             # 胸口往下渐隐，不进字幕区
        put_mask(cv, m, x0, y0, INK, op * sq)
        # 轮廓边上一圈细亮边
        if s < 1200:
            draw_line(cv, xf(crs(PROFILE, 8))[:22 * 8] + np.array([0, 40 * (1 - sq)]), 2, GOLD_HI, op * sq * 0.35 * st.get("feat_op", 1.0), glow=0.2)
    if st.get("feat_op", 1.0) <= 0.003:
        return anchors_profile(xf, s, br)
    return _features_profile(cv, t, xf, dict(st, op=op * st.get("feat_op", 1.0)), dark=True)


def anchors_profile(xf, s, br=0.0):
    lp = xf(crs(PROFILE, 8)[LIP_I[0] * 8:LIP_I[1] * 8])
    bp = xf(crs(P_BROW, 8))
    ch = xf(np.array([P_CHEST]))[0] - np.array([0, br])
    return {"brow": bp[len(bp) // 2], "eye": xf(np.array([P_EYE]))[0] + np.array([0.075 * s, 0]),
            "mouth": lp[len(lp) // 2] + np.array([0.06 * s, 0]), "chest": ch + np.array([0.2 * s, -0.06 * s])}


def _features_profile(cv, t, xf, st, dark):
    op = st.get("op", 1.0); lit = st.get("lit", {}); dq = st.get("draw", 1.0); br = st.get("breath", 0.0)
    fq = eo(prog(dq, 0.70, 1.0))
    s = head_units(st)
    base = (CREAM * 0.55) if dark else CREAM
    # 眼睛：小杏仁
    e = xf(np.array([P_EYE]))[0]
    le = lit.get("eye", 0.0)
    eye = np.array([[-0.045, 0.0], [-0.02, -0.018], [0.012, -0.016], [0.03, 0.004], [0.008, 0.016], [-0.022, 0.014]]) * s + e
    eye = crs(eye, 6, closed=True)
    colE = base * (1 - le) + AMBER * le
    if fq > 0:
        m, x0, y0 = mask_poly(eye, 30, 0.8)
        if le > 0:
            glow_mask(cv, m, x0, y0, AMBER, op * fq * le, 9, 1.2)
        put_mask(cv, m, x0, y0, colE, op * fq * (0.75 + 0.25 * le))
        dot(cv, e[0] + 0.004 * s, e[1], 0.011 * s, INK, op * fq)
    # 眉毛
    lb = lit.get("brow", 0.0)
    bp = xf(crs(P_BROW, 8))
    poly = taper(bp, 0.020 * s, 0.006 * s, 0.017 * s)
    if fq > 0:
        m, x0, y0 = mask_poly(poly, 30, 0.8)
        if lb > 0:
            glow_mask(cv, m, x0, y0, AMBER, op * fq * lb, 9, 1.2)
        put_mask(cv, m, x0, y0, base * (1 - lb) + AMBER * lb, op * fq * (0.6 + 0.4 * lb))
    # 嘴唇：沿轮廓前缘一段发光唇线 + 唇缝
    ll = lit.get("lip", 0.0)
    lipc = crs(PROFILE, 8)
    i0, i1 = LIP_I[0] * 8, LIP_I[1] * 8
    lp = xf(lipc[i0:i1]) + np.array([-3, 0])
    seam = xf(np.array([[0.338, 0.270], [0.29, 0.274], [0.268, 0.281]]))
    if fq > 0:
        col = base * (1 - ll) + AMBER * ll
        draw_line(cv, lp, 4 + 2 * ll, col, op * fq * (0.6 + 0.4 * ll), glow=0.2 + 0.6 * ll)
        draw_line(cv, crs(seam, 6), 2.5, col, op * fq * (0.6 + 0.4 * ll), glow=0.2 * ll)
    # 耳朵（细线）
    if fq > 0:
        draw_line(cv, xf(crs(EAR, 6)), 2.5, base, op * fq * 0.55)
    # 呼吸：胸口一道起伏的金线
    hb = st.get("breath_line", 0.0)
    ch = xf(np.array([P_CHEST]))[0] - np.array([0, br])
    if hb > 0:
        xs_ = np.linspace(ch[0] - 0.75 * s, ch[0] + 0.20 * s, 80)
        ys_ = ch[1] - 0.06 * s + 10 * np.sin((xs_ - xs_[0]) / 40 - t * 5) * np.sin(np.linspace(0, math.pi, 80))
        draw_line(cv, partial(np.stack([xs_, ys_], -1), hb), 3, AMBER, op * hb, glow=0.5)
    # 点亮时套一圈光环（参照上一期 4:33）
    for key, p, r in (("eye", e, 0.075), ("lip", xf(np.array([P_LIP]))[0] + np.array([-0.02 * s, 0]), 0.085)):
        lv = lit.get(key, 0.0)
        if lv > 0 and fq > 0:
            ang = np.linspace(0, 2 * math.pi * eo(lv), 60)
            ring = np.stack([p[0] + r * s * np.cos(ang - 1.2), p[1] + r * s * np.sin(ang - 1.2)], -1)
            draw_line(cv, ring, 2.5, AMBER, op * fq * 0.9, glow=0.5)
    return {"brow": bp[len(bp) // 2], "eye": e + np.array([0.075 * s, 0]), "mouth": lp[len(lp) // 2] + np.array([0.06 * s, 0]),
            "chest": ch + np.array([0.2 * s, -0.06 * s])}


# ------------------------------------------------------------------ B：发光线稿侧脸（内部渐变网点）
def draw_B(cv, t, st):
    op = st.get("op", 1.0); dq = st.get("draw", 1.0); br = st.get("breath", 0.0)
    c = np.array(st.get("c", (720, 368)), np.float32); s = head_units(st)
    xf = profile_xf(c, s)
    pts = profile_poly(xf, br)
    fill = eo(prog(dq, 0.45, 0.95))
    if fill > 0:
        m, x0, y0 = mask_poly(pts, 6, 1.0)
        h, w = m.shape
        yy = np.arange(h, dtype=np.float32)[:, None] + y0
        m = m * np.clip((900 - yy) / 90, 0, 1)
        # 头里：上半暖金网点（像一轮光），下半深蓝
        u = np.clip((yy - (c[1] - 0.5 * s)) / (1.3 * s), 0, 1)
        inten = np.clip(1.0 - u * 1.5, 0, 1) * np.ones((h, w), np.float32)
        dots = halftone(inten, 6.0)
        warm = GOLD * (0.55 + 0.45 * dots[..., None]) * inten[..., None]
        navy = np.array([0.10, 0.14, 0.24], np.float32)
        col = warm + navy * (1 - inten[..., None]) * (0.8 + 0.2 * dots[..., None])
        put_mask(cv, m, x0, y0, col.astype(np.float32), op * fill)
        # 头发：沿发际线往后，压暗一层 + 几根发丝
        hl = xf(crs(HAIRLINE, 8))
        back = xf(crs(PROFILE_BACK, 8))
        hm, hx, hy = mask_poly(np.vstack([hl, back[16:]]), 6, 1.5)
        hm = hm * np.clip((900 - (np.arange(hm.shape[0], dtype=np.float32)[:, None] + hy)) / 90, 0, 1)
        put_mask(cv, hm, hx, hy, np.array([0.05, 0.06, 0.10], np.float32), op * fill * 0.85)
        for k in range(4):
            off = np.array([-(0.06 + 0.07 * k), 0.02 * k])
            strand = xf(crs([np.array(p) + off for p in HAIRLINE[2:7]], 8))
            draw_line(cv, strand, 1.6, GOLD, op * fill * 0.35)
        draw_line(cv, hl, 2.0, CREAM, op * fill * 0.6)
    # 轮廓线：一笔画出
    q = eo(prog(dq, 0.0, 0.75))
    if q > 0:
        draw_line(cv, partial(pts, q), 3, CREAM, op * 0.95, glow=0.45)
    return _features_profile(cv, t, xf, dict(st, op=op), dark=False)


# ------------------------------------------------------------------ C：漂浮金色五官（没有脸的轮廓）
def gold_fill(cv, poly, op, feather=1.0, hi=GOLD_HI, lo=GOLD_LO, sheen=0.0, gamma=1.0):
    m, x0, y0 = mask_poly(poly, 20, feather)
    h, w = m.shape
    g = vgrad(h, w, hi, lo, gamma)
    put_mask(cv, m, x0, y0, g, op)
    return m, x0, y0


def icon_lips(cv, c, sz, op, q=1.0, lit=1.0):
    cx, cy = c
    U = np.array([[-1, 0], [-0.62, -0.30], [-0.25, -0.44], [0, -0.28], [0.25, -0.44], [0.62, -0.30], [1, 0],
                  [0.5, -0.02], [0, 0.02], [-0.5, -0.02]], np.float32)
    Lw = np.array([[-1, 0], [-0.5, 0.04], [0, 0.06], [0.5, 0.04], [1, 0], [0.62, 0.36], [0, 0.52], [-0.62, 0.36]], np.float32)
    k = np.array([sz, sz * (0.6 + 0.4 * q)], np.float32)
    up = crs(U * k + c, 6, closed=True); lo = crs(Lw * k + c, 6, closed=True)
    m1, x1, y1 = mask_poly(up, 30, 1.0); m2, x2, y2 = mask_poly(lo, 30, 1.0)
    glow_mask(cv, m1, x1, y1, GOLD, op * 0.5 * lit, 16, 0.9); glow_mask(cv, m2, x2, y2, GOLD, op * 0.5 * lit, 16, 0.9)
    gold_fill(cv, up, op, hi=GOLD_HI, lo=GOLD)
    gold_fill(cv, lo, op, hi=GOLD, lo=GOLD_LO, gamma=0.8)
    hl = crs(np.array([[-0.38, 0.22], [0, 0.30], [0.38, 0.22]]) * k + c, 6)                  # 下唇高光
    draw_line(cv, hl, max(3, sz * 0.05), GOLD_HI * 1.05, op * 0.55)
    seam = crs(np.array([[-1, 0], [-0.5, 0.0], [0, 0.04], [0.5, 0.0], [1, 0]]) * k + c, 6)
    draw_line(cv, seam, 3, GOLD_LO * 0.45, op)


def icon_eye(cv, c, sz, op, lit=1.0, look=0.0):
    E = np.array([[-1, 0.05], [-0.55, -0.42], [0, -0.55], [0.55, -0.40], [1, 0.0], [0.5, 0.30], [0, 0.38], [-0.55, 0.28]])
    poly = crs(E * sz + c, 8, closed=True)
    m, x0, y0 = mask_poly(poly, 30, 1.0)
    glow_mask(cv, m, x0, y0, GOLD, op * 0.45 * lit, 16, 0.9)
    put_mask(cv, m, x0, y0, IVORY, op)
    # 虹膜（裁在眼眶里）
    ir = 0.42 * sz
    ic = np.array(c) + np.array([look * 0.25 * sz, 0.0])
    yy, xx = np.mgrid[0:m.shape[0], 0:m.shape[1]].astype(np.float32)
    d = np.sqrt((xx + x0 - ic[0]) ** 2 + (yy + y0 - ic[1]) ** 2)
    iris = np.clip(ir - d + 0.5, 0, 1) * m
    rr = np.clip(d / ir, 0, 1)[..., None]
    col = GOLD_HI * (1 - rr) + GOLD_LO * rr
    col = col * (1 - np.clip(0.45 * ir - d + 0.5, 0, 1))[..., None] + INK * np.clip(0.45 * ir - d + 0.5, 0, 1)[..., None]
    put_mask(cv, iris, x0, y0, col.astype(np.float32), op)
    dot(cv, ic[0] + 0.15 * sz, ic[1] - 0.15 * sz, 0.07 * sz, IVORY, op)
    # 上眼线（粗、两头尖）+ 下眼线
    upl = crs(E[[0, 1, 2, 3, 4]] * sz + c, 8)
    put_mask(cv, *mask_poly(taper(upl, 2, 3, 0.10 * sz), 8, 0.8), GOLD_LO * 0.55, op)
    draw_line(cv, crs(E[[4, 5, 6, 7, 0]] * sz + c, 8), 2.5, GOLD, op * 0.9)


def icon_brow(cv, c, sz, op, flip=False, lit=1.0):
    B = np.array([[-1, 0.25], [-0.4, -0.12], [0.3, -0.18], [1, 0.05]], np.float32)
    if flip:
        B = B * [-1, 1]
    pts = crs(B * sz + c, 8)
    poly = taper(pts, 0.26 * sz, 0.05 * sz, 0.20 * sz) if not flip else taper(pts, 0.26 * sz, 0.05 * sz, 0.20 * sz)
    m, x0, y0 = mask_poly(poly, 30, 0.9)
    glow_mask(cv, m, x0, y0, GOLD, op * 0.5 * lit, 14, 0.9)
    gold_fill(cv, poly, op, hi=GOLD_HI, lo=GOLD)


def icon_breath(cv, c, wid, t, op, q=1.0):
    xs_ = np.linspace(c[0] - wid / 2, c[0] + wid / 2, 120)
    env = np.sin(np.linspace(0, math.pi, 120))
    ys_ = c[1] + 22 * np.sin((xs_ - xs_[0]) / 38 - t * 4.5) * env
    pts = np.stack([xs_, ys_], -1)
    pts = partial(pts, q)
    if len(pts) < 3:
        return
    poly = taper(pts, 2, 2, 9)
    m, x0, y0 = mask_poly(poly, 30, 0.9)
    glow_mask(cv, m, x0, y0, GOLD, op * 0.6, 12, 1.0)
    gold_fill(cv, poly, op)


def draw_C(cv, t, st):
    op = st.get("op", 1.0); dq = st.get("draw", 1.0); lit = st.get("lit", {})
    c = np.array(st.get("c", (960, 400)), np.float32); s = head_units(st) / 470.0
    pos = {"browL": c + np.array([-150, -150]) * s, "browR": c + np.array([150, -150]) * s,
           "eyeL": c + np.array([-150, -55]) * s, "eyeR": c + np.array([150, -55]) * s,
           "mouth": c + np.array([0, 170]) * s, "chest": c + np.array([0, 360]) * s}
    def pop(a):
        return eback(prog(dq, a, a + 0.35), 1.8)
    # 出场顺序：眼睛、嘴巴先，然后眉毛、呼吸（点亮时才出）
    k = pop(0.0)
    if k > 0:
        lk = lit.get("eye", 1.0)
        for nm in ("eyeL", "eyeR"):
            icon_eye(cv, pos[nm], 88 * s * k, op * clamp(k), lit=lk, look=0.15 * math.sin(t * 0.9))
    k = pop(0.25)
    if k > 0:
        icon_lips(cv, pos["mouth"], 120 * s * k, op * clamp(k), lit=lit.get("lip", 1.0))
    lb = lit.get("brow", 0.0)
    if lb > 0:
        kb = eback(lb, 1.8)
        icon_brow(cv, pos["browL"] + np.array([0, 30 * (1 - lb)]), 92 * s * kb, op * clamp(lb))
        icon_brow(cv, pos["browR"] + np.array([0, 30 * (1 - lb)]), 92 * s * kb, op * clamp(lb), flip=True)
    hb = st.get("breath_line", 0.0)
    if hb > 0:
        icon_breath(cv, pos["chest"], 520 * s, t, op, hb)
    return {"brow": pos["browR"] + np.array([90, 0]) * s, "eye": pos["eyeL"] - np.array([90, 0]) * s,
            "mouth": pos["mouth"] - np.array([125, 0]) * s, "chest": pos["chest"] + np.array([260, 0]) * s}


DRAW = {"A": draw_A, "B": draw_B, "C": draw_C}
