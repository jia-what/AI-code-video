"""第3段 第5版：93.80 以后的画面（拆解倒计时 → 6·5·3 同屏 → 看见/眼神 → 层次感）。

时间一律用“成片时间” O（第3段工程里的 t）。118.88 以前 O = 口播时间；
口播在两处停住、画面接着播原片：
  停顿 1：口播 1:58.88（“喊出”之后）插 3.23 秒 —— 原片“十 九 八 七”
  停顿 2：口播 2:01.44（“戏谑喊”之后）插 1.96 秒 —— 原片“六 五”
所以 118.88 ≤ 口播 < 121.44 时 O = 口播 + 3.23；口播 ≥ 121.44 时 O = 口播 + 5.19。
render.py 里 bind() 之后调用 frame_after(cv, t)。
"""
import math, functools
import numpy as np, cv2
from PIL import Image, ImageDraw

import r2
from r2 import (W, H, L, place, place_c, put_text, draw_panel, rr_fill, rr_ring, fnt, draw_line, clamp, prog, eo, eio,
                eback, lerp, CREAM, SERIF, SANS, SANSB, f32, text_wipe, partial, brk, view, clamp_center, face_center,
                rgba, scaled, RED, shadow_alpha)
import eyes_track as ET

M = None                                     # 第3段 render 模块（bind 时传进来）

# ------------------------------------------------------------------ 时间映射
G1_AT, G1 = 118.88, 3.23
G2_AT, G2 = 121.44, 1.96
T1_OUT = 131.90 + G1 + G2                   # 137.09


def vo2out(v):
    if v < G1_AT:
        return v
    if v < G2_AT:
        return v + G1
    return v + G1 + G2


# 卡点（成片时间）
T_SHOUXIAN, T_BUSHI, T_ZIGU, T_ERSHI, T_HUDONG = 93.91, 94.91, 95.57, 96.67, 97.83
T_HUAN, T_SISI = 98.71, 100.05
T_ZHELI, T_653, T_GUO = 101.23, [101.99, 102.41, 102.89], 104.37
T_ZHEN, T_KANJIAN = 105.48, 107.49
T_SUOYI, T_YANSHEN, T_QINGXU, T_SHIXIAN = 108.30, 109.83, 111.00, 111.68
T_CENGCI, T_CONG = 112.36, 112.95
T_CHEN2, T_MEIYOU, T_KUAZHANG, T_SIHOU = 113.95, 114.44, 115.34, 116.30
T_TA, T_JIAZHONG = 116.94, 117.40
T_FANGMAN, T_XIXUE = vo2out(119.32), vo2out(120.62)            # 122.55 / 123.85
T_ZUIHOU, T_JIROU, T_SHENGLIANG, T_YONGLI = vo2out(121.86), vo2out(122.88), vo2out(123.70), vo2out(124.24)
T_XINGFEN = vo2out(126.08)
T_QX, T_KEZHI, T_YICENG, T_BAOFA, T_SUOYOU, T_WEIKOU = (vo2out(v) for v in (126.54, 127.24, 127.90, 129.48, 130.50, 131.18))

# ------------------------------------------------------------------ 颜色（上一期的偏金色）
GOLD = np.array([226, 168, 90], np.float32) / 255
GOLD_HI = np.array([255, 214, 140], np.float32) / 255
GOLD_DK = np.array([120, 86, 44], np.float32) / 255
INK = np.array([0.08, 0.07, 0.06], np.float32)
DIMC = CREAM * 0.62


@functools.lru_cache(maxsize=64)
def gtag(s, lit=True, size=56):
    S = 2; f = fnt(SANSB, size * S); tw = f.getlength(s) / S
    w, h = int(tw + size * 0.95), int(size * 1.55)
    im = Image.new("RGBA", (w * S, h * S), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    if lit:
        d.rounded_rectangle((0, 0, w * S - 1, h * S - 1), h * S // 2, fill=(226, 168, 90, 248))
        d.text((w * S / 2, h * S / 2), s, font=f, fill=(32, 22, 12, 255), anchor="mm")
    else:
        d.rounded_rectangle((0, 0, w * S - 1, h * S - 1), h * S // 2, fill=(28, 25, 22, 228), outline=(226, 168, 90, 230),
                            width=3 * S)
        d.text((w * S / 2, h * S / 2), s, font=f, fill=(246, 222, 180, 255), anchor="mm")
    return rgba(im.resize((w, h), Image.LANCZOS))


def tw_(s, size, path=SERIF):
    return fnt(path, size).getlength(s)


def pop(t, t0, dur=0.24, k=0.22):
    p = prog(t, t0, t0 + dur)
    return eo(p), lerp(1 + k, 1.0, eback(p, 1.6)) if p < 1 else 1.0


def dot(cv, x, y, r, col, op=1.0):
    M.dot(cv, x, y, r, col, op)


def dashed(*a, **k):
    M.dashed(*a, **k)


def ring(cv, x, y, r, w, col, op=1.0, glow=0.3):
    pts = [(x + r * math.cos(a), y + r * math.sin(a)) for a in np.linspace(0, 2 * math.pi, max(24, int(r * 0.8)))]
    draw_line(cv, pts, w, col, op, glow=glow)


def arc(cx, cy, r, a0, a1, n=40):
    return [(cx + r * math.cos(math.radians(a)), cy - r * math.sin(math.radians(a))) for a in np.linspace(a0, a1, n)]


def arrow_head(cv, tip, d, size, col, op=1.0):
    d = np.array(d, np.float32); d /= max(np.linalg.norm(d), 1e-6); n = np.array([-d[1], d[0]])
    tip = np.array(tip, np.float32)
    poly = np.array([tip, tip - d * size + n * size * 0.55, tip - d * size - n * size * 0.55], np.float32)
    x0, y0 = poly.min(0) - 3; x1, y1 = poly.max(0) + 3
    m = np.zeros((int(y1 - y0) + 1, int(x1 - x0) + 1), np.float32)
    cv2.fillPoly(m, [((poly - [x0, y0]) * 16).astype(np.int32)], 1.0, cv2.LINE_AA, shift=4)
    place(cv, L(np.ones(m.shape + (3,), np.float32) * col * m[..., None], m), x0, y0, op=op)


def fill_poly(cv, poly, col, op):
    poly = np.array(poly, np.float32)
    x0, y0 = np.floor(poly.min(0)) - 2; x1, y1 = np.ceil(poly.max(0)) + 2
    m = np.zeros((int(y1 - y0) + 1, int(x1 - x0) + 1), np.float32)
    cv2.fillPoly(m, [((poly - [x0, y0]) * 16).astype(np.int32)], 1.0, cv2.LINE_AA, shift=4)
    place(cv, L(np.ones(m.shape + (3,), np.float32) * col * m[..., None], m), x0, y0, op=op)


def dark_card(cv, x, y, w, h, op=1.0, r=26, a=0.5):
    m = rr_fill(int(w), int(h), r)
    place(cv, L(np.zeros(m.shape + (3,), np.float32), m * a), x, y, op=op)


@functools.lru_cache(maxsize=64)
def _circ_mask(d):
    return rr_fill(d, d, d // 2)


def circle_img(img, r, ring_col=GOLD, ring_w=4):
    """img: float32 方图 → 圆形贴图 Layer（带金边）。"""
    d = int(2 * r)
    im = cv2.resize(img, (d, d), interpolation=cv2.INTER_AREA)
    m = _circ_mask(d)
    lay = L(im * m[..., None], m.copy())
    rg = rr_ring(d, d, d // 2, ring_w)
    lay.p = lay.p * (1 - rg[..., None]) + rg[..., None] * ring_col
    lay.a = np.maximum(lay.a, rg)
    return lay


def place_shadowed(cv, lay, cx, cy, s=1.0, op=1.0):
    sa, pad = shadow_alpha(lay.w, lay.h, lay.w // 2, 18)
    place_c(cv, L(np.zeros(sa.shape + (3,), np.float32), sa * 0.5), cx, cy + 10, s, op)
    place_c(cv, lay, cx, cy, s, op)


def panel_at(cv, img, rect, op=1.0, r=22, gold=0.0, dim=1.0, shadow=0.55):
    x, y, w, h = rect
    draw_panel(cv, img, int(round(x)), int(round(y)), r=r, op=op, dim=dim, border=0.18, shadow=shadow)
    if gold > 0.003:
        rg = rr_ring(img.shape[1], img.shape[0], min(r, img.shape[1] // 2, img.shape[0] // 2), 4)
        place(cv, L(rg[..., None] * GOLD * gold, rg * gold), int(round(x)), int(round(y)), op=op)


def lerp_rect(a, b, q):
    return tuple(lerp(u, v, q) for u, v in zip(a, b))


def film_view(name, src, w, h, cx, cy, zoom=1.0):
    fr = M.RR(name).get(src)
    s = max(w / W, h / H) * zoom
    cx, cy = clamp_center(cx, cy, s, w, h, W, H)
    return view(fr, w, h, cx, cy, s), (cx, cy, s)


def to_panel(p, rect, vc):
    """原片坐标 → 屏幕坐标（vc = film_view 返回的 (cx, cy, s)）。"""
    x, y, w, h = rect; cx, cy, s = vc
    return (x + w / 2 + (p[0] - cx) * s, y + h / 2 + (p[1] - cy) * s)


def caption(cv, parts, x, y, size, op=1.0, anchor="lt"):
    """一行混色标题：parts = [(文字, 颜色, 出现进度0..1, 缩放)]。"""
    total = sum(tw_(s, size) for s, *_ in parts)
    if anchor == "mt":
        x -= total / 2
    for s, col, o, k in parts:
        if o > 0:
            put_text(cv, s, x, y, size, tuple(col), SERIF, op=o * op, s_=k, shadow=0.6,
                     glow=0.25 if col is GOLD else 0.0)
        x += tw_(s, size)


# ================================================================== 93.80–101.45 拆解：原片 + 俯视示意图
FP = (60, 180, 1150, 647)                                     # 原片窗（16:9）
DG = (1250, 180, 610, 647)                                    # 示意图卡片
DC = (1555, 700)                                              # “他”在示意图里的位置
DR = 255                                                      # 人群半圈半径
CROWD = list(np.linspace(18, 162, 9))
GUO_I = 2                                                     # 锅盖头 = 第 3 个（右前方）
GUO_ANG = CROWD[GUO_I]


def clip_src2(t):
    return M.clip_src(min(t, T_653[0] - 0.01))


@functools.lru_cache(maxsize=1)
def chen_thumb():
    img = M.cd_still(2.05)
    lp = M.face_pts(2.05)
    c = (lp.min(0) + lp.max(0)) / 2; r = (lp.max(0) - lp.min(0)).max() * 0.62
    x0, y0 = int(c[0] - r), int(c[1] - r * 0.9)
    return f32(img[y0:y0 + int(2 * r), x0:x0 + int(2 * r)].copy())


@functools.lru_cache(maxsize=1)
def guo_thumb():
    img = M.cd_still(M.GUO_SRC, True)
    gx, gy = M.GUO_C; r = 95
    return f32(img[gy - r - 10:gy + r - 10, gx - r:gx + r].copy())


def head_ang(t, src, shot):
    """视线扇形的角度：I 镜头跟着头转；之后锁到锅盖头。"""
    if shot == "I":
        return M._ang(src)
    if shot == "F":
        a0 = M._ang(12.05 + (T_SISI - 98.40))
        return lerp(a0, GUO_ANG, eio(prog(t, T_SISI, T_SISI + 0.45)))
    return 90.0


def diagram(cv, t, shot, src, op):
    x, y, w, h = DG
    dark_card(cv, x, y, w, h, op, 28, 0.42)
    cx, cy = DC
    a_in = eo(prog(t, 94.05, 94.55)) * op
    if a_in <= 0:
        return
    lock = eio(prog(t, T_SISI, T_SISI + 0.45))
    hud = eo(prog(t, T_ERSHI + 0.30, T_HUDONG + 0.10))                         # 连线
    hud_out = eio(prog(t, T_HUAN - 0.25, T_HUAN + 0.15))
    sweep = eo(prog(t, T_HUAN - 0.25, T_HUAN + 0.10))
    ang = head_ang(t, src, shot)
    # 人群
    for j, a in enumerate(CROWD):
        px, py = cx + DR * math.cos(math.radians(a)), cy - DR * math.sin(math.radians(a))
        q = eo(prog(t, 94.10 + j * 0.04, 94.45 + j * 0.04))
        if q <= 0:
            continue
        lit = hud * (1 - hud_out)
        if sweep > 0 and lock < 1:
            lit = max(lit, clamp(1 - abs(a - ang) / 16) * sweep)
        is_g = j == GUO_I
        if lock > 0:
            lit = lit * (1 - lock) + (1.0 if is_g else 0.0) * lock
        dim = 1 - 0.55 * lock * (0 if is_g else 1)
        col = DIMC * (1 - lit) + GOLD * lit
        if is_g and lock > 0:
            continue
        dot(cv, px, py, 15 + 3 * lit, col, q * a_in * dim)
    # 互动：他 → 每个人的虚线
    if hud > 0 and hud_out < 1:
        for j, a in enumerate(CROWD):
            qq = eo(prog(t, T_ERSHI + 0.30 + j * 0.07, T_ERSHI + 0.75 + j * 0.07))
            if qq <= 0:
                continue
            px, py = cx + (DR - 26) * math.cos(math.radians(a)), cy - (DR - 26) * math.sin(math.radians(a))
            p0 = (cx + 62 * math.cos(math.radians(a)), cy - 62 * math.sin(math.radians(a)))
            dashed(cv, p0, (px, py), qq, GOLD, 4, 0.85 * a_in * (1 - hud_out), dash=16, gap=11, phase=t * 1.4, glow=0.25)
    # 环顾：扇形 + 扫过的弧
    if sweep > 0:
        half = lerp(17, 9, lock)
        wedge = [(cx, cy)] + arc(cx, cy, DR - 30, ang - half, ang + half, 14)
        fill_poly(cv, wedge, GOLD, 0.30 * sweep * a_in)
        draw_line(cv, [(cx, cy), arc(cx, cy, DR - 30, ang, ang, 1)[0]], 4, GOLD, 0.8 * sweep * a_in, glow=0.3)
        lo, hi = sorted([M._ang(12.05), ang if lock <= 0 else M._ang(12.05 + (T_SISI - 98.40))])
        if hi - lo > 1:
            draw_line(cv, arc(cx, cy, DR + 40, lo, hi, 40), 7, GOLD, sweep * a_in * (1 - lock), glow=0.5)
            for a_ in (lo, hi):
                pass
        draw_line(cv, arc(cx, cy, DR + 40, 0, 180, 61), 2, DIMC, 0.45 * sweep * a_in * (1 - lock))
    # 锁定锅盖头：脸 + 呼吸光圈
    if lock > 0:
        gx, gy = cx + DR * math.cos(math.radians(GUO_ANG)), cy - DR * math.sin(math.radians(GUO_ANG))
        k = lerp(0.4, 1.0, eback(lock, 1.4))
        place_shadowed(cv, circle_img(guo_thumb(), 46), gx, gy, k, a_in)
        pulse = (t - T_SISI) * 1.3 % 1.0
        ring(cv, gx, gy, 52 + 40 * pulse, 3, GOLD, a_in * lock * (1 - pulse) * 0.8)
    # 自顾自：绕着自己的小圈
    zg = eo(prog(t, T_ZIGU - 0.05, T_ZIGU + 0.45))
    if zg > 0:
        strike = eio(prog(t, 96.10, 96.40))
        out = eio(prog(t, 96.45, 96.80))
        col = DIMC * (1 - strike) + RED * strike
        pts = arc(cx, cy, 78, 110, 110 + 330 * zg, 50)
        draw_line(cv, pts, 5, col, a_in * (1 - out), glow=0.2)
        if len(pts) > 2:
            p1, p0 = np.array(pts[-1]), np.array(pts[-3])
            arrow_head(cv, p1 + (p1 - p0) * 0.5, p1 - p0, 22, col, a_in * (1 - out))
    # 他
    place_shadowed(cv, circle_img(chen_thumb(), 50, CREAM, 3), cx, cy, 1.0, a_in)


def film_marks(cv, t, shot, src, rect, vc):
    if shot == "H":
        hx, hy = to_panel(TR_at("H_chen", src), rect, vc)
        crowd = ["H_c1", "H_c2", "H_c3", "H_guo", "H_c4"]
        for j, nm in enumerate(crowd):
            q = eo(prog(t, T_ERSHI + 0.30 + j * 0.10, T_ERSHI + 0.70 + j * 0.10))
            if q <= 0:
                continue
            px, py = TR_at(nm, src)
            p = to_panel((px, py - 20), rect, vc)
            dashed(cv, (hx, hy - 10), p, q, GOLD, 4, 0.9, phase=(t - T_ERSHI) * 1.6, glow=0.3)
            if q >= 1:
                dot(cv, p[0], p[1], 8, GOLD, 0.95)
    elif shot == "F":
        lp = M.face_pts(src)
        if lp is None:
            return
        pts = np.array([to_panel(q, rect, vc) for q in lp[np.array(list(M.F.EYE_L) + list(M.F.EYE_R))]])
        b0, b1 = pts.min(0) - 22, pts.max(0) + 22
        p = prog(t, T_SISI + 0.05, T_SISI + 0.35)
        k = 1 + 0.6 * (1 - eo(p))
        c = (b0 + b1) / 2; hb = (b1 - b0) / 2 * k
        brk(cv, (c[0] - hb[0], c[1] - hb[1], c[0] + hb[0], c[1] + hb[1]), p, GOLD, 34, 5, eo(p), glow=0.4)


def TR_at(nm, src):
    return M.TR.at(nm, src)


CAPS = [  # (开始, 结束, [(文字, 颜色, 出现时刻)])
    (T_ZIGU - 0.15, 96.62, [("自顾自地数数？", CREAM, T_ZIGU - 0.15)]),
    (96.70, T_HUAN - 0.12, [("而是跟眼前的人", CREAM, 96.70), ("互动", GOLD, T_HUDONG)]),
    (T_HUAN - 0.10, T_SISI - 0.12, [("要么", CREAM, T_HUAN - 0.10), ("环顾半周", GOLD, T_HUAN)]),
    (T_SISI - 0.10, 101.30, [("要么", CREAM, T_SISI - 0.10), ("死死盯住一个人", GOLD, T_SISI + 0.05)]),
]


def captions_chai(cv, t, op):
    for a, b, parts in CAPS:
        if not (a <= t < b + 0.2):
            continue
        o_out = 1 - eio(prog(t, b, b + 0.18))
        pp = []
        for s, col, t0 in parts:
            o, k = pop(t, t0, 0.24, 0.12)
            pp.append((s, col, o, k))
        caption(cv, pp, FP[0] + 6, 62, 84, op * o_out)
        if a == T_ZIGU - 0.15:                                        # “不是”→ 划掉
            sp = eio(prog(t, 96.10, 96.40))
            if sp > 0:
                w_ = tw_("自顾自地数数？", 84)
                draw_line(cv, [(FP[0], 118), (FP[0] + 6 + w_ * sp, 118)], 8, RED, op * o_out)


def sec_chai(cv, t):
    q = eio(prog(t, 93.85, 94.60))
    out = eio(prog(t, 101.05, 101.38))
    rect = lerp_rect((0, 0, W, H), FP, q)
    shot, src, wide = clip_src2(t)
    rw, rh = int(round(rect[2])), int(round(rect[3]))
    img, vc = film_view("cdw" if wide else "cd", src, rw, rh, W / 2, H / 2)
    op = 1 - out
    if q < 1:
        cv[:] = cv * q + 0                                          # 背景从黑里亮出来
    panel_at(cv, img, (rect[0], rect[1], rw, rh), op, r=int(22 * q), gold=0.0, shadow=0.55 * q)
    film_marks(cv, t, shot, src, (rect[0], rect[1], rw, rh), vc)
    if q > 0:
        diagram(cv, t, shot, src, q * op)
        captions_chai(cv, t, op)


# ================================================================== 101.23–105.55 6 · 5 · 3 三格同屏
TRI = [(60, 150, 572, 700), (674, 150, 572, 700), (1288, 150, 572, 700)]
TRI_SPEC = [  # 读取器, 起点, 终点（原片秒）, 镜头中心
    ("cd2", 6.40, 7.45, None),
    ("cdw", 7.52, 8.42, (760, 540)),
    ("cdw2", 10.50, 11.90, (1150, 540)),
]


def play_hold(t, t0, s0, s1, rate=1.0, ease=0.5):
    """t0 起按 rate 播放，末尾 ease 秒（原片）减速停在 s1。"""
    d_lin = max(0.0, (s1 - s0) - ease) / rate
    x = t - t0
    if x <= 0:
        return s0
    if x < d_lin:
        return s0 + rate * x
    T = 2 * ease / rate
    u = clamp((x - d_lin) / T)
    return s0 + rate * d_lin + ease * (2 * u - u * u)


def tri_src(i, t):
    nm, s0, s1, _ = TRI_SPEC[i]
    return play_hold(t, T_653[i] - 0.08, s0, s1, 1.0 if i < 2 else 0.85)


@functools.lru_cache(maxsize=1)
def p6_center():
    return face_center("cd", 6.4, 7.45)


def tri_panel(cv, t, i, op):
    x, y, w, h = TRI[i]
    nm, s0, s1, c = TRI_SPEC[i]
    a = eo(prog(t, T_ZHELI + 0.17 + i * 0.09, T_ZHELI + 0.55 + i * 0.09))
    if a <= 0:
        return
    on = eo(prog(t, T_653[i] - 0.06, T_653[i] + 0.16))
    src = tri_src(i, t)
    if c is None:
        c = p6_center()
    if i == 1:
        c = ((TR_at("E_guo", src)[0] + TR_at("E_chen", src)[0]) / 2, 540)
    elif i == 2:
        c = ((TR_at("H_guo", src)[0] + TR_at("H_chen", src)[0]) / 2 + 30, 540)
    img, vc = film_view(nm, src, w, h, c[0], c[1])
    gl = eo(prog(t, T_GUO - 0.05, T_GUO + 0.30))
    gpos = None
    if i == 1:
        gpos = TR_at("E_guo", src); cpos = TR_at("E_chen", src)
    elif i == 2:
        gpos = TR_at("H_guo", src); cpos = TR_at("H_chen", src)
    if gpos is not None and gl > 0:                                       # 聚光
        gp = to_panel(gpos, (0, 0, w, h), vc)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        d = np.sqrt((xx - gp[0]) ** 2 + ((yy - gp[1] - 30) / 1.2) ** 2)
        img = img * (1 - np.clip((d - 120) / 130, 0, 1) * 0.55 * gl)[..., None]
    dim = lerp(0.30, 1.0, on)
    yy_ = y + 50 * (1 - a)
    panel_at(cv, img, (x, yy_, w, h), a * op, r=24, gold=on * 0.9, dim=dim)
    rect = (x, yy_, w, h)
    # 数字
    o, k = pop(t, T_653[i], 0.26, 0.35)
    if o > 0:
        put_text(cv, "653"[i], x + 46, yy_ + h - 236, 190, tuple(GOLD_HI), SERIF, op=o * op, s_=k, glow=0.45, shadow=0.8)
    # 锅盖头
    q = eo(prog(t, T_GUO - 0.05, T_GUO + 0.30))
    if q <= 0:
        return
    if i == 0:
        lp = M.face_pts(src)
        gx, gy = x + w - 96, yy_ + 112
        place_shadowed(cv, circle_img(guo_thumb(), 72), gx, gy, lerp(0.5, 1.0, eback(q, 1.4)), q * op)
        if lp is not None:
            e = lp[33] if lp[33][0] > lp[263][0] else lp[263]               # 画面右边那只眼
            e = to_panel(e, rect, vc)
            dashed(cv, (e[0] + 18, e[1] - 6), (gx - 70, gy + 26), q, GOLD, 5, 0.95 * op, phase=t * 1.6, glow=0.35)
        lay = gtag("锅盖头", True, 56)
        place(cv, lay, gx - lay.w / 2, gy + 82, op=q * op)
    else:
        g = to_panel(gpos, rect, vc); cc = to_panel(cpos, rect, vc)
        dashed(cv, (cc[0], cc[1] + 10), (g[0], g[1] - 20), q, GOLD, 5, 0.95 * op, phase=t * 1.6, glow=0.35)
        bw, bh = (70, 80) if i == 1 else (66, 76)
        kk = 1 + 0.35 * (1 - q)
        brk(cv, (g[0] - bw * kk, g[1] - bh * kk, g[0] + bw * kk, g[1] + bh * kk), q, GOLD, 26, 5, op, glow=0.4)
        lay = gtag("锅盖头", True, 56)
        ty = g[1] - bh - 24 - lay.h if i == 1 else g[1] + bh + 20
        tx = clamp(g[0] - lay.w / 2, x + 14, x + w - lay.w - 14)
        place(cv, lay, tx, ty, op=q * op)


def sec_tri(cv, t):
    if t < T_ZHELI or t >= 105.70:
        return
    out = eio(prog(t, 105.28, 105.60))
    op = 1 - out
    for i in range(3):
        tri_panel(cv, t, i, op)
    # 顶上一句
    o0 = eo(prog(t, 103.40, 103.70))
    if o0 > 0:
        og, kg = pop(t, T_GUO, 0.26, 0.2)
        caption(cv, [("都是冲着这个", CREAM, o0, 1.0), ("锅盖头", GOLD, og, kg), ("喊的", CREAM, o0, 1.0)],
                W / 2, 46, 76, op, anchor="mt")


# ================================================================== 105.40–112.50 看见 / 眼神 = 情绪 + 视线
Y1_T0 = 105.40


def y1_src(t):
    """0.38 倍慢放 → 106.85–107.25 提速到 1 倍；抬眼正好落在“看见”上。"""
    x = t - Y1_T0
    if x <= 1.45:
        return 0.38 * max(0.0, x)
    if x <= 1.85:
        u = (x - 1.45) / 0.40
        return 0.551 + 0.40 * (0.38 * u + 0.62 * u * u / 2)
    return 0.827 + (x - 1.85)


def y1_frame(t):
    s = min(y1_src(t), ET.Y1_END - 2 / 60)
    f = s * 60; a = math.floor(f); w = f - a
    A = f32(M.RR("y1").get(a / 60))
    if w < 0.02:
        return A, s
    B = f32(M.RR("y1b").get((a + 1) / 60))
    return A * (1 - w) + B * w, s


ECU = (630, 108, 1230, 692)                                   # 眼睛特写窗（16:9）
Y2_T0 = 109.42


def y2_src(t):
    return ET.Y2_RANGE[0] + 0.02 + max(0.0, t - Y2_T0) * 0.48         # 眨眼（原片 2.6 秒）之前那段，慢放


def y2_frame(t):
    s = y2_src(t); f = s * 60; a = math.floor(f); w = f - a
    A = f32(M.RR("y2").get(a / 60))
    if w < 0.02:
        return A, s
    return A * (1 - w) + f32(M.RR("y2b").get((a + 1) / 60)) * w, s


def sec_see(cv, t):
    if t < 105.30 or t >= 112.70:
        return
    a_in = eo(prog(t, 105.32, 105.62))
    out = eio(prog(t, 112.30, 112.65))
    mo = eio(prog(t, 109.30, 109.75))                         # 眼神1 推进眼睛 → 眼睛特写窗
    # —— 眼神1 全屏
    if mo < 1:
        img, s = y1_frame(t)
        lp = ET.y1_at(s)
        eye = (lp[468] + lp[473]) / 2
        z = lerp(1.06, 1.0, eo(prog(t, 105.32, 106.4))) * (1 + 1.4 * eio(prog(t, 109.20, 109.75)))
        cx = lerp(W / 2, eye[0], eio(prog(t, 109.20, 109.75))); cy = lerp(H / 2, eye[1], eio(prog(t, 109.20, 109.75)))
        if abs(z - 1) > 1e-3:
            Mx = np.float32([[z, 0, W / 2 - cx * z], [0, z, H / 2 - cy * z]])
            img = cv2.warpAffine(img, Mx, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        o = a_in * (1 - eio(prog(t, 109.22, 109.55)))
        cv *= 1 - o
        cv += img * o
        # 眼睛四角框
        q = eo(prog(t, T_KANJIAN - 0.10, T_KANJIAN + 0.25)) * (1 - eio(prog(t, 109.10, 109.35)))
        if q > 0:
            pts = lp[np.array(list(r2.F.EYE_L) + list(r2.F.EYE_R))]
            b0, b1 = pts.min(0) - (40, 34), pts.max(0) + (40, 34)
            c = (b0 + b1) / 2; hb = (b1 - b0) / 2 * (1 + 0.5 * (1 - q))
            brk(cv, (c[0] - hb[0], c[1] - hb[1], c[0] + hb[0], c[1] + hb[1]), q, GOLD, 40, 5, q * o, glow=0.45)
        # 右侧：真情实感的表演 / 首先来自 / 看见
        o1 = eo(prog(t, T_ZHEN + 0.05, T_ZHEN + 0.45)) * (1 - eio(prog(t, T_SUOYI - 0.1, T_SUOYI + 0.2)))
        if o1 > 0:
            text_wipe(cv, "真情实感的表演", 1390, 250, 68, CREAM, eio(prog(t, T_ZHEN + 0.05, T_ZHEN + 0.75)), SERIF, o1 * o, 0.7)
            text_wipe(cv, "首先来自", 1390, 342, 68, CREAM, eio(prog(t, 106.75, 107.30)), SERIF, o1 * o, 0.7)
            og, kg = pop(t, T_KANJIAN, 0.30, 0.25)
            if og > 0:
                put_text(cv, "看见", 1390, 450, 200, tuple(GOLD_HI), SERIF, op=og * o1 * o, s_=kg, glow=0.45, shadow=0.8)
    # —— 左列文字 + 眼睛特写窗（108.30 起）
    ob = eo(prog(t, T_SUOYI, T_SUOYI + 0.35)) * (1 - out)
    if ob > 0:
        if mo < 1:                                            # 全屏阶段左上角压一点暗，字读得清
            put_text(cv, "面部表演", 80, 96, 76, tuple(CREAM), SERIF, op=ob, shadow=0.8)
        else:
            put_text(cv, "面部表演", 80, 96, 76, tuple(CREAM), SERIF, op=ob, shadow=0.6)
    if mo > 0:
        x, y, w, h = ECU
        k = lerp(1.10, 1.0, mo)
        rw, rh = int(w * k), int(h * k)
        img, src = y2_frame(t)
        img = cv2.resize(img, (rw, rh), interpolation=cv2.INTER_AREA)
        rx, ry = x + (w - rw) / 2, y + (h - rh) / 2
        panel_at(cv, img, (rx, ry, rw, rh), mo * (1 - out), r=26, gold=0.0)
        s = rw / W
        e = ET.ecu_at(src); ex, ey = rx + e[0] * s, ry + e[1] * s
        # 眼神
        oy, ky = pop(t, T_YANSHEN, 0.30, 0.25)
        if oy > 0:
            put_text(cv, "眼神", 80, 200, 170, tuple(GOLD_HI), SERIF, op=oy * (1 - out), s_=ky, glow=0.45, shadow=0.6)
            put_text(cv, "=", 470, 262, 96, tuple(GOLD), SERIF, op=oy * (1 - out), shadow=0)
        # 情绪：含泪（下眼睑描一道金弧）
        oq, kq = pop(t, T_QINGXU, 0.26, 0.2)
        if oq > 0:
            put_text(cv, "情绪", 80, 452, 104, tuple(CREAM), SERIF, op=oq * (1 - out), s_=kq, shadow=0.6)
            lay = gtag("含泪", True, 60)
            place(cv, lay, 320, 470, op=oq * (1 - out))
            pa = eio(prog(t, T_QINGXU + 0.05, T_QINGXU + 0.55))
            pts = lid_arc(ex, ey, s)
            draw_line(cv, partial(pts, pa), 6, GOLD_HI, oq * (1 - out), glow=0.55)
        # ＋ 视线：直直盯住（瞳孔光圈 + 向外的脉冲）
        osx, ksx = pop(t, T_SHIXIAN, 0.26, 0.2)
        if osx > 0:
            put_text(cv, "+", 104, 578, 96, tuple(GOLD), SERIF, op=osx * (1 - out), shadow=0)
            put_text(cv, "视线", 80, 668, 104, tuple(CREAM), SERIF, op=osx * (1 - out), s_=ksx, shadow=0.6)
            lay = gtag("直直盯住", True, 60)
            place(cv, lay, 320, 686, op=osx * (1 - out))
            rr = 70 * s / 0.64
            ring(cv, ex, ey, rr, 5, GOLD_HI, osx * (1 - out), glow=0.5)
            for j in range(2):
                ph = ((t - T_SHIXIAN) * 0.9 + j * 0.5) % 1.0
                ring(cv, ex, ey, rr + 20 + 170 * ph, 3, GOLD, osx * (1 - out) * (1 - ph) * 0.7, glow=0.2)


def lid_arc(ex, ey, s):
    """清楚那只眼的下眼睑（含泪的水线）：以瞳孔为中心的下半椭圆，随脸倾斜约 -24°。"""
    rx, ry, th = 150 * s, 108 * s, math.radians(28)
    out = []
    for a in np.linspace(math.radians(20), math.radians(170), 40):
        x, y = rx * math.cos(a), ry * math.sin(a) + 22 * s
        out.append((ex + x * math.cos(th) - y * math.sin(th), ey + x * math.sin(th) + y * math.cos(th)))
    return out


# ================================================================== 112.36–137.09 层次感（金色力度阶梯）
NUMS = "十九八七六五四三二一"
NUM_ON = [1.88, 2.80, 3.67, 4.42, 6.50, 7.52, 8.43, 10.38, 12.00, 13.90]
LEVEL = [0.30, 0.30, 0.32, 0.33, 0.33, 0.37, 0.48, 0.60, 0.72, 0.84]
SLOT = [0, 1, 2, 3, 5, 6, 7, 8, 9, 10]                         # 横轴按“第几个字”排，七和六之间空一格（停顿/放慢）
CUTS = [0.0, 4.35, 5.283, 7.5, 8.467, 10.5, 12.0, 99]
WIDE_C = {1: (960, 540), 3: (900, 540), 5: (1120, 540)}
LP = (70, 96, 660, 776)                                     # 原片竖窗
CX0, CX1, BASE, CEIL = 810, 1860, 790, 200
SRC_END = 14.72


def nx(src):
    return 880 + 90 * float(np.interp(src, [1.30] + NUM_ON + [SRC_END], [-0.7] + SLOT + [10.75]))


def sx(slot):
    return 880 + 90 * slot


def ny(lev):
    return BASE - lev * (BASE - CEIL)


# 原片播放速度（成片时间 → 原片秒）：先定在开头，116.8 起提到 1 倍；“放慢节奏”时降到 0.32 倍；最后一个字后缓停
def _speed(o):
    if o < 116.80:
        return 0.0
    if o < 117.30:
        u = (o - 116.80) / 0.50; return u * u * (3 - 2 * u)
    if vo2out(G1_AT) + 0 <= o < G2_AT + G1 and o >= G1_AT + G1:
        u = (o - (G1_AT + G1)) / (G2_AT - G1_AT); return 1 - 2.74 * u * (1 - u)
    if o >= 132.60:
        return max(0.0, 1 - (o - 132.60) / 0.70)
    return 1.0


@functools.lru_cache(maxsize=1)
def _src_table():
    dt = 1 / 600
    o = np.arange(113.0, T1_OUT + 0.5, dt)
    v = np.array([_speed(x) for x in o])
    s = np.concatenate([[0], np.cumsum((v[1:] + v[:-1]) / 2 * dt)])
    i = int(round((G1_AT - 113.0) / dt))
    s += 1.82 - s[i]                                       # 十 前 0.06 秒进入停顿 1，原片和停顿严格同步
    return o, np.clip(s, 0, SRC_END)


def lv_src(t):
    o, s = _src_table()
    return float(np.interp(t, o, s))


def num_out(i):
    o, s = _src_table()
    return float(np.interp(NUM_ON[i], s, o))


def shot_of(src):
    return int(np.searchsorted(CUTS, src, side="right") - 1)


@functools.lru_cache(maxsize=16)
def shot_center(k):
    if k in WIDE_C:
        return WIDE_C[k]
    a, b = CUTS[k], min(CUTS[k + 1], 14.8)
    return face_center("cd", a + 0.05, b - 0.05)


def level_at(u):
    """原片时间 u → 力度（阶梯：每个数字一级，喊出那一刻往上迈）。"""
    if u < NUM_ON[0] - 0.25:
        return 0.12
    lev = 0.12
    for i, s in enumerate(NUM_ON):
        a, b = s - 0.22, s + 0.10
        if u >= b:
            lev = LEVEL[i]
        elif u > a:
            q = (u - a) / (b - a); q = q * q * (3 - 2 * q)
            lev = lev + (LEVEL[i] - lev) * q
            break
        else:
            break
    return lev


@functools.lru_cache(maxsize=1)
def curve_full():
    us = np.linspace(1.30, SRC_END, 700)
    return us, np.array([(nx(u), ny(level_at(u))) for u in us], np.float32)


def curve_upto(src):
    us, pts = curve_full()
    k = int(np.searchsorted(us, src))
    if k < 2:
        return pts[:0]
    p = pts[:k]
    if k < len(us):
        p = np.vstack([p, [[nx(src), ny(level_at(src))]]])
    return p


@functools.lru_cache(maxsize=1)
def _vgrad():
    y = np.arange(CEIL - 20, BASE + 1, dtype=np.float32)
    return y


def draw_fill(cv, pts, op, bright=0.0):
    if len(pts) < 3 or op <= 0:
        return
    x0, x1 = int(pts[0, 0]), int(math.ceil(pts[-1, 0]))
    poly = np.vstack([pts, [[pts[-1, 0], BASE], [pts[0, 0], BASE]]])
    y0 = int(pts[:, 1].min()) - 2
    h, w = BASE - y0 + 1, x1 - x0 + 2
    m = np.zeros((h, w), np.float32)
    cv2.fillPoly(m, [((poly - [x0, y0]) * 16).astype(np.int32)], 1.0, cv2.LINE_AA, shift=4)
    yy = np.arange(h, dtype=np.float32)[:, None] + y0
    g = np.clip((BASE - yy) / (BASE - CEIL), 0, 1) ** 0.8          # 越高越亮
    a = m * (0.10 + 0.30 * g + bright * (0.25 + 0.35 * g))
    col = GOLD * (1 - bright * 0.4) + GOLD_HI * bright * 0.4
    place(cv, L(np.ones((h, w, 3), np.float32) * col * a[..., None], a), x0, y0, op=op)


@functools.lru_cache(maxsize=16)
def thumb_at(src):
    img = M.cd_still(src)
    lp = M.face_pts(src)
    c = (lp.min(0) + lp.max(0)) / 2; r = (lp.max(0) - lp.min(0)).max() * 0.66
    x0, y0 = int(c[0] - r), int(c[1] - r * 0.95)
    return f32(img[max(0, y0):y0 + int(2 * r), max(0, x0):x0 + int(2 * r)].copy())


THUMBS = [(0, 2.10, "十"), (4, 6.75, "六")]                         # (第几个数字, 截图原片秒)
BRACKETS = [(-0.3, 3.42, "加重语气", T_JIAZHONG), (3.58, 6.42, "放慢 · 戏谑", T_FANGMAN), (6.58, 10.75, "越喊越用力", T_YONGLI)]


@functools.lru_cache(maxsize=16)
def num_glyph(ch):
    """数字字形按墨迹包围盒居中（“一”这种扁字也落在圆心）。返回 (Layer, 中心x, 中心y)。"""
    lay, pad = r2.text(ch, 118, tuple(float(c) for c in GOLD_HI), SERIF, False, 0.04, 0.4, 0.0)
    ys, xs = np.nonzero(lay.a > 0.5)
    return lay, (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2


def bg_dark(cv, t):
    d = eio(prog(t, T_CENGCI - 0.05, T_CENGCI + 0.40))
    if d <= 0:
        return
    vig = r2.VIG if hasattr(r2, "VIG") else 0
    cv *= 1 - 0.70 * d
    cv += (np.float32([0.035, 0.028, 0.02]) * d)


def sec_level(cv, t):
    if t < T_CENGCI - 0.05:
        return
    bg_dark(cv, t)
    # —— 片头：层次感从哪来？
    mv = eio(prog(t, T_CHEN2 - 0.05, T_CHEN2 + 0.55))
    o, k = pop(t, T_CENGCI + 0.02, 0.32, 0.25)
    if o > 0:
        size = lerp(210, 88, mv)
        x = lerp(W / 2 - (tw_("层次感", 210) + tw_("从哪来？", 110) + 30) / 2, CX0 + 10, mv)
        y = lerp(400, 70, mv)
        put_text(cv, "层次感", x, y, size, tuple(GOLD_HI), SERIF, op=o, s_=k, glow=0.45, shadow=0.6)
        oc = eo(prog(t, T_CONG - 0.05, T_CONG + 0.25)) * (1 - eio(prog(t, T_CHEN2 - 0.05, T_CHEN2 + 0.25)))
        if oc > 0:
            put_text(cv, "从哪来？", x + tw_("层次感", 210) + 30, 470, 110, tuple(CREAM), SERIF, op=oc, shadow=0.5)
    if t < T_CHEN2 - 0.05:
        return
    a = mv
    src = lv_src(t)
    # —— 原片竖窗
    x, y, w, h = LP
    xx = lerp(-w - 40, x, a)
    kk = shot_of(src)
    wide = kk in WIDE_C
    c = shot_center(kk)
    img, vc = film_view("cdw" if wide else "cd", src, w, h, c[0], c[1])
    panel_at(cv, img, (xx, y, w, h), a, r=26, gold=0.85 * a)
    # 当前数字（窗右下角）
    cur = -1
    for i, s in enumerate(NUM_ON):
        if src >= s - 0.04:
            cur = i
    if cur >= 0:
        on = num_out(cur)
        o, k = pop(t, on, 0.24, 0.35)
        bx, by = xx + w - 112, y + h - 112
        d = 170; m = _circ_mask(d)
        place_c(cv, L(np.zeros((d, d, 3), np.float32), m * 0.62), bx, by, k, o * a)
        ring(cv, bx, by, 85 * k, 4, GOLD, o * a, glow=0.3)
        lay, ox, oy = num_glyph(NUMS[cur])
        place(cv, lay, bx - ox * k, by - oy * k, k, o * a)
    # 面部肌肉 / 声量（贴在原片窗左上）
    for j, (s_, t0) in enumerate([("面部肌肉 ↑", T_JIROU), ("声量 ↑", T_SHENGLIANG), ("神情兴奋", T_XINGFEN - 0.1)]):
        o, k = pop(t, t0, 0.26, 0.2)
        o *= 1 - eio(prog(t, T_QX - 0.2, T_QX + 0.2))
        if o > 0:
            lay = gtag(s_, True, 58)
            place(cv, lay, xx + 26, y + 26 + j * 104, op=o * a)
    # —— 坐标：底线 + 嘶吼天花板
    ob = eo(prog(t, T_CHEN2 + 0.25, T_CHEN2 + 0.85))
    draw_line(cv, [(CX0, BASE), (CX0 + (CX1 - CX0) * ob, BASE)], 3, CREAM, 0.35 * ob)
    oc = eo(prog(t, T_KUAZHANG - 0.40, T_KUAZHANG + 0.20))
    if oc > 0:
        dashed(cv, (CX0, CEIL), (CX1, CEIL), oc, CREAM * 0.8, 3, 0.55, dash=18, gap=14)
        lab = "夸张邪魅的嘶吼"
        put_text(cv, lab, 1190, CEIL - 76, 56, tuple(CREAM * 0.78), SERIF, op=oc, shadow=0.4)
    # 反例：一上来就冲到顶（灰）→ 打叉
    sp = eio(prog(t, T_KUAZHANG - 0.05, T_KUAZHANG + 0.45))
    so = 1 - eio(prog(t, 116.55, 116.95))
    if sp > 0 and so > 0:
        spike = [(880, BASE), (894, BASE - 60), (906, CEIL + 6), (922, CEIL + 2), (1300, CEIL + 2)]
        draw_line(cv, partial(spike, sp), 7, np.float32([0.55, 0.53, 0.50]), so * 0.9)
        ox, kx = pop(t, T_SIHOU, 0.22, 0.4)
        if ox > 0:
            cx_, cy_ = 1060, 330
            for d in (1, -1):
                draw_line(cv, [(cx_ - 70, cy_ - 70 * d), (cx_ + 70, cy_ + 70 * d)], 12, RED, ox * so)
    # 阶段括号（曲线下方）
    for s0, s1, lab, t0 in BRACKETS:
        q = eo(prog(t, t0 - 0.05, t0 + 0.35))
        if q <= 0:
            continue
        xa, xb = sx(s0), sx(s1)
        lx = (xa + xb) / 2
        ym = BASE + 18
        pts = [(xa, ym - 12), (xa, ym), (xb, ym), (xb, ym - 12)]
        draw_line(cv, partial(pts, q), 4, GOLD, q, glow=0.3)
        put_text(cv, lab, lx, BASE + 26, 56, tuple(GOLD_HI), SERIF, anchor="mt", op=q, shadow=0.5)
    # —— 力度阶梯
    pts = curve_upto(src) if t >= 117.2 else curve_full()[1][:0]
    lit = eio(prog(t, T_WEIKOU - 0.75, T_WEIKOU + 0.45))
    if len(pts) > 2:
        draw_fill(cv, pts, 1.0, lit)
        draw_line(cv, pts, 7, GOLD_HI, 1.0, glow=0.65)
        # 一层层往上推：一颗光点沿着台阶走一遍
        ps = eio(prog(t, T_YICENG, T_YICENG + 1.45))
        if 0 < ps < 1:
            p = partial(pts, ps)[-1]
            for rr_, aa in ((34, 0.25), (20, 0.5), (10, 1.0)):
                dot(cv, p[0], p[1], rr_, GOLD_HI, aa)
    # 节点 + 数字
    for i, s in enumerate(NUM_ON):
        if src < s - 0.04:
            continue
        px, py = nx(s), ny(LEVEL[i])
        o, k = pop(t, num_out(i), 0.22, 0.4)
        is_cur = i == cur
        ps = prog(t, T_YICENG + 1.45 * i / 9 - 0.05, T_YICENG + 1.45 * i / 9 + 0.30)
        flash = math.sin(ps * math.pi) if 0 < ps < 1 else 0.0
        dot(cv, px, py, 11 + 6 * flash, GOLD_HI, o)
        col = GOLD_HI if (is_cur or flash > 0.1) else CREAM * 0.80
        put_text(cv, NUMS[i], px + 45, py + 14, 56, tuple(col), SERIF, anchor="mt", op=o, s_=k, shadow=0.6,
                 glow=0.3 if is_cur else 0.0)
    # 表情截图
    for i, s_t, _ in THUMBS:
        t0 = num_out(i) + 0.10
        o, k = pop(t, t0, 0.30, 0.0)
        if o <= 0:
            continue
        px = nx(NUM_ON[i]) + (30 if i == 0 else 0)
        ty = ny(LEVEL[i]) - 130
        sc = lerp(0.5, 1.0, eback(prog(t, t0, t0 + 0.32), 1.5))
        draw_line(cv, [(nx(NUM_ON[i]), ny(LEVEL[i]) - 14), (px, ty + 56)], 3, GOLD, 0.7 * o)
        place_shadowed(cv, circle_img(thumb_at(s_t), 54), px, ty, sc, o)
    # —— 结尾：克制 / 爆发点 / 吊满胃口
    q = eo(prog(t, T_KEZHI - 0.05, T_KEZHI + 0.35))
    if q > 0:
        xa = nx(SRC_END) - 4; ya, yb = ny(LEVEL[-1]) - 16, CEIL + 10
        ym = (ya + yb) / 2
        draw_line(cv, [(xa, ym + (ya - ym) * q), (xa, ym + (yb - ym) * q)], 5, GOLD_HI, q, glow=0.4)
        arrow_head(cv, (xa, ym + (ya - ym) * q + 6), (0, 1), 18, GOLD_HI, q)
        arrow_head(cv, (xa, ym + (yb - ym) * q - 6), (0, -1), 18, GOLD_HI, q)
        lx = 1500
        qo = q * (1 - eio(prog(t, T_BAOFA - 0.15, T_BAOFA + 0.10)))       # 念到“爆发点”时让位
        put_text(cv, "克制", lx, ym - 50, 72, tuple(GOLD_HI), SERIF, op=qo, glow=0.35, shadow=0.6)
        dashed(cv, (lx + tw_("克制", 72) + 16, ym), (xa - 14, ym), qo, GOLD, 3, 0.8 * qo, dash=10, gap=8)
    q = eo(prog(t, T_BAOFA - 0.05, T_BAOFA + 0.30))
    if q > 0:
        px, py = nx(NUM_ON[-1]), ny(LEVEL[-1])
        for j in range(3):
            ph = ((t - T_BAOFA) * 0.85 + j / 3) % 1.0
            ring(cv, px, py, 20 + 70 * ph, 4, GOLD_HI, q * (1 - ph), glow=0.4)
        dot(cv, px, py, 18, GOLD_HI, q)
        lay = gtag("爆发点", True, 60)
        tx, ty = 1480, py - 16 - lay.h / 2
        draw_line(cv, [(tx + lay.w + 6, py - 16), (px - 30, py - 4)], 3, GOLD_HI, q)
        place(cv, lay, tx, ty, op=q)
