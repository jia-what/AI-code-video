"""第4段（口播 2:11.90–3:00.42）渲染工程：1920×1080 / 60fps，无声。

用法：
  python3 render.py                 # 4 进程并行渲染全段，拼接，生成口播预览（口播在“答案是嘴巴！”后插 5 秒静音）
  python3 render.py --still 140.5   # 渲染口播时间 140.5 秒那一帧到 ../检查/
时间一律用“口播时间”。“答案是嘴巴！”（2:36.20）后面留 5 秒黑屏给用户放《功夫》阿星片段，
所以输出时间 = 口播时间 - T0，过了 GAP_AT 以后再 +GAP。
复用第 1、2 段的工具（../../第2段/工程/render.py → r2，r2.r1 = 第1段）。
"""
import os, sys, math, functools, subprocess
import numpy as np, cv2
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
SEG = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import importlib.util
_spec = importlib.util.spec_from_file_location("r2", os.path.join(HERE, "..", "..", "第2段", "工程", "render.py"))
r2 = importlib.util.module_from_spec(_spec); sys.modules["r2"] = r2; _spec.loader.exec_module(r2)
r1 = r2.r1
import track4 as T4
from r2 import (W, H, FPS, L, place, place_c, put_text, draw_panel, cover, rr_fill, fnt, text, draw_line, shadow_alpha,
                clamp, prog, eo, eio, eback, lerp, AMBER, CREAM, GREY, SERIF, SANS, SANSB, Reader, f32, tag, stamp,
                text_wipe, place_rot, partial, brk, view, rgba, scaled, RED, GREY_L)

ROOT = r1.ROOT
T0, T1 = 131.90, 180.42
GAP_AT, GAP = 156.42, 5.0                      # “答案是嘴巴！”之后留 5 秒黑屏
NFR = int(round((T1 - T0 + GAP) * FPS))

# ------------------------------------------------------------------ 卡点（口播时间）
T_YOUNI, T_BINGGEN, T_ZHAMAO = 133.34, 133.76, 135.30
T_KU, T_CHENGDU = 136.48, 137.82
T_GY, T_HX, T_DK = 138.56, 139.28, 140.44                 # 哽咽 / 回想着落泪 / 伤心大哭
T_KONGZHI, T_FUDU, T_WBQ = 141.68, 142.76, 143.88
T_HAINENG, T_FUHE = 144.44, 145.14
T_JIFEN, T_SHAOXU, T_ZUIZHONG = 146.76, 148.00, 148.62
FH_IN = 145.74                                             # 复合情绪片 1 倍速起点（4.06 秒，正好到 149.80）
T_DAN, T_YSX, T_GOU, T_WUGUAN, T_ZUIBA, T_ZB_END = 150.04, 150.92, 151.70, 152.40, 155.80, 156.36
T_MIN, T_MCQ = 157.10, 158.08                              # 抿嘴 / 嘴唇轻轻抿住
T_DXY, T_ZC2, T_WWZK, T_XCQC = 160.34, 161.58, 162.64, 163.34
T_JIA, T_MEI, T_HUXI, T_GONGSHI, T_BIXIE = 164.48, 165.12, 165.54, 167.76, 168.36
T_ZUIHAO, T_FXXZ = 169.68, 170.56
T_RULE = [171.74, 172.58, 174.10]
T_WEIREN, T_GUIBI, T_ZHEXIE, T_SKILL, T_GUIDING = 175.74, 176.96, 177.46, 178.20, 179.20

# ------------------------------------------------------------------ 素材
RD = {}


def RR(name):
    if name not in RD:
        if name in ("bg", "bg2"):
            RD[name] = Reader(r2.P_BG, W, H, "")
        else:
            p, vf, w, h, _ = T4.CLIPS[name]
            RD[name] = Reader(T4.path(name), w, h, "" if vf == "null" else vf)
    return RD[name]


def background(t):
    u = t % 23.0
    if u >= 1.0:
        return f32(RR("bg").get(u))
    a = f32(RR("bg2").get(u + 23.0)); b = f32(RR("bg").get(u))
    return a * (1 - u) + b * u


def clip(k, src):
    return RR(k).get(max(0.0, src))


@functools.lru_cache(maxsize=16)
def clip_still(k, src):
    p, vf, w, h, _ = T4.CLIPS[k]
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{src:.4f}", "-i", T4.path(k), "-vf",
                          ("" if vf == "null" else vf + ",") + f"scale={w}:{h}", "-frames:v", "1", "-f", "rawvideo",
                          "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(h, w, 3).copy()


def dot(cv, x, y, r, col, op=1.0):
    d = int(2 * r + 2)
    m = rr_fill(d, d, d // 2)
    place(cv, L(np.ones((d, d, 3), np.float32) * col * m[..., None], m), x - d / 2, y - d / 2, op=op)


def dashed(cv, p0, p1, q, col, w=4, op=1.0, dash=22, gap=14, phase=0.0, glow=0.0):
    p0, p1 = np.array(p0, np.float32), np.array(p1, np.float32)
    L_ = float(np.linalg.norm(p1 - p0)) * q
    if L_ < 2:
        return
    d = (p1 - p0) / max(np.linalg.norm(p1 - p0), 1e-6)
    s = -((phase * (dash + gap)) % (dash + gap))
    while s < L_:
        a, b = max(0.0, s), min(L_, s + dash)
        if b > a:
            draw_line(cv, [p0 + d * a, p0 + d * b], w, col, op, glow=glow)
        s += dash + gap


def sharpen(img, k=0.6):
    return np.clip(img + (img - cv2.GaussianBlur(img, (0, 0), 2.0)) * k, 0, 1)


class Cam:
    """面板取景：源图 (cx,cy) 为中心，缩放 s，输出 tw×th。负责源坐标 ↔ 面板坐标换算。"""
    def __init__(self, cx, cy, s, tw, th):
        self.cx, self.cy, self.s, self.tw, self.th = cx, cy, s, int(round(tw)), int(round(th))

    def img(self, u8):
        return view(u8, self.tw, self.th, self.cx, self.cy, self.s)

    def pt(self, P, ox=0.0, oy=0.0):
        P = np.asarray(P, np.float32)
        return np.stack([(P[..., 0] - self.cx) * self.s + self.tw / 2 + ox, (P[..., 1] - self.cy) * self.s + self.th / 2 + oy], -1)


@functools.lru_cache(maxsize=64)
def face_box(k, s0, s1):
    """源坐标里的人脸中心 + 脸高（取区间中位数，取景不跟着抖）。"""
    fps = T4.CLIPS[k][4]
    cs, hs = [], []
    for s in np.arange(s0, s1 + 1e-6, 1 / fps):
        P = T4.at(k, s)
        if P is None:
            continue
        cs.append((P.min(0) + P.max(0)) / 2); hs.append(float(np.hypot(*(P[152] - P[10]))))
    c = np.median(np.array(cs), 0)
    return float(c[0]), float(c[1]), float(np.median(hs))


def face_cam(k, s0, s1, tw, th, face_frac=0.62, dy=0.04):
    cx, cy, fh = face_box(k, s0, s1)
    iw, ih = T4.CLIPS[k][2], T4.CLIPS[k][3]
    s = max(th * face_frac / fh, tw / iw, th / ih)
    cy = cy + dy * th / s
    hw, hh = tw / (2 * s), th / (2 * s)
    return Cam(clamp(cx, hw, iw - hw), clamp(cy, hh, ih - hh), s, tw, th)


def panel(cv, img, box, op=1.0, amber=0.0, s=1.0):
    """box=(x,y,w,h)；s 绕中心缩放。"""
    x, y, w, h = box
    if abs(s - 1) > 1e-3:
        img = cv2.resize(img, (max(4, int(w * s)), max(4, int(h * s))), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
        x, y = x + w * (1 - s) / 2, y + h * (1 - s) / 2
    draw_panel(cv, img, int(round(x)), int(round(y)), r=18, op=op, amber=amber)


def pill(cv, s, cx, cy, lit=True, size=52, op=1.0, sc=1.0):
    lay = tag(s, lit, size)
    place_c(cv, lay, cx, cy, sc, op)
    return lay.w * sc, lay.h * sc


def grey_text_col():
    return tuple(float(c) for c in GREY_L)


# =================================================================== ① 131.90–135.90 炸毛
# 上一期素材段的做法：素材铺满，左侧压暗，竖排衬线字 + 琥珀细线。
ZM_OFF = 8.00 - (T_ZHAMAO - T0)                      # 念“炸毛”时正好到嘶吼最高点（源 8.0 秒）
ZM_DX = 243.0                                        # 关键点是裁切版坐标，加回裁切偏移 = 原画坐标
ZM_COL1, ZM_COL2 = 500, 300                          # 竖排两列中线（右列先读）


def zm_src(t):
    return min(t - T0 + ZM_OFF, 8.60)


@functools.lru_cache(maxsize=4)
def zm_left_shade():
    xx = np.arange(W, dtype=np.float32)
    k = np.clip((800 - xx) / 660, 0, 1) ** 1.2 * 0.84
    return k[None, :, None]


def zm_frame(src):
    fr = clip("zmf", src).copy()
    roi = fr[0:140, 10:270].copy()                                    # 左上角水印（源 y36–85, x38–233）抹掉，墙面好补
    m = np.zeros(roi.shape[:2], np.uint8); m[26:98, 20:236] = 255
    fr[0:140, 10:270] = cv2.inpaint(roi, m, 9, cv2.INPAINT_TELEA)
    return fr


def zm_view(t):
    """(cx, cy, s)：慢推；“炸毛”一下猛推到 1.74 并顶到画面上沿（右下角水印 8.2 秒后出现在源 y≥644，推近后在画外）。"""
    s = lerp(1.52, 1.60, eio(prog(t, T0, T_ZHAMAO)))
    cy = 352.0
    if t >= T_ZHAMAO - 0.02:
        q = prog(t, T_ZHAMAO - 0.02, T_ZHAMAO + 0.22)
        s = lerp(s, 1.74, eback(q, 2.2))
        cy = lerp(352.0, 300.0, eo(q))
    hw, hh = W / (2 * s), H / (2 * s)
    return clamp(600.0, hw, 1280 - hw), clamp(cy, hh, 720 - hh), s


def zm_pts(t, cxcy_s):
    P = T4.at("zm", zm_src(t))
    if P is None:
        return None
    cx, cy, s = cxcy_s
    P = np.asarray(P, np.float32) + [ZM_DX, 0]
    return np.stack([(P[:, 0] - cx) * s + W / 2, (P[:, 1] - cy) * s + H / 2], -1)


@functools.lru_cache(maxsize=1)
def zm_bristles():
    """头顶一圈炸起来的毛：(角度, 长度, 延迟, 弯折, 相位)。"""
    rng = np.random.default_rng(11)
    out = []
    n = 46
    for i in range(n):
        th = math.radians(lerp(-14, 194, (i + rng.random() * 0.7) / n))
        out.append((th, 50 + 110 * rng.random() ** 1.4, rng.random() * 0.10, rng.normal(0, 0.30), rng.random() * 6.28))
    return out


@functools.lru_cache(maxsize=4)
def zm_char_layer(ch, size):
    return text(ch, size, (1.0, 0.80, 0.42), SERIF, False, 0.04, 0.35, 0.0)


def zm_oil_word(cv, word, x, y0, size, t0, op):
    """“油腻”两个字面上扫过一道油光，然后最后一个字底下挂一滴油，慢慢滴落。"""
    sq = prog(_T[0], t0 + 0.25, t0 + 1.15)
    if 0 < sq < 1:
        span = len(word) * size * 1.06
        c = lerp(-0.25, 1.25, eio(sq))
        for i, ch in enumerate(word):
            lay, pad = zm_char_layer(ch, size)
            tw = lay.w - 2 * pad
            X, Y = x - tw / 2 - pad, y0 + i * size * 1.06 - pad          # 和 put_text(anchor="mt") 同位
            hh, ww = lay.a.shape
            yy, xx = np.mgrid[0:hh, 0:ww].astype(np.float32)
            u = ((Y + yy - y0) + (X + xx - (x - size / 2)) * 0.7) / (span + size * 0.7)
            m = np.exp(-((u - c) / 0.06) ** 2) * 0.95 + np.exp(-((u - c + 0.10) / 0.02) ** 2) * 0.6
            place(cv, L(lay.p * m[..., None], lay.a * m), X, Y, op=op)
    # 油滴：从“腻”字底下冒出来，挂住，再滑落淡出
    dq = prog(_T[0], t0 + 0.70, t0 + 1.90)
    if 0 < dq < 1:
        by = y0 + len(word) * size * 1.06 - 20
        grow = eo(clamp(dq / 0.35))
        fall = eio(clamp((dq - 0.45) / 0.55)) ** 1.6
        r = 11 * grow
        cy = by + 10 + 22 * grow + 120 * fall
        th = np.linspace(0, 2 * math.pi, 40)
        pts = np.stack([x + r * np.sin(th) * np.sin(th / 2) ** 0.9 * 1.15, cy - r * 1.9 * np.cos(th)], -1)
        o2 = op * (1 - clamp((dq - 0.80) / 0.20))
        fill_poly(cv, pts, CREAM, o2, feather=0.8, glow=0.25)
        if fall < 0.3:
            draw_line(cv, [(x, by), (x, cy - r * 1.6)], 2.0 * grow, CREAM, op=o2 * (1 - fall / 0.3))


def zm_hair(cv, P, t, op):
    """炸毛：沿头顶轮廓一圈琥珀细线往外炸，带一点回弹抖动。"""
    bq = prog(t, T_ZHAMAO - 0.03, T_ZHAMAO + 0.32)
    if bq <= 0 or op <= 0:
        return
    fh = float(np.hypot(*(P[152] - P[10])))
    fw = float(np.hypot(*(P[454] - P[234])))
    cx = (P[234, 0] + P[454, 0]) / 2
    cy = P[10, 1] + 0.20 * fh
    rx, ry = 0.66 * fw, 0.56 * fh
    sc = fh / 430.0
    for (th, ln, dl, bend, ph) in zm_bristles():
        e = eback(clamp((bq - dl) / (1 - dl)), 1.9)
        wob = 1 + 0.12 * math.sin(ph + (t - T_ZHAMAO) * 11) * math.exp(-max(0, t - T_ZHAMAO - 0.25) * 2.0)
        Lk = ln * sc * e * wob
        if Lk < 3:
            continue
        ex, ey = math.cos(th), -math.sin(th)
        p0 = np.array([cx + rx * ex, cy + ry * ey], np.float32)
        nrm = np.array([ex * ry, ey * rx], np.float32); nrm /= np.linalg.norm(nrm) + 1e-6
        p0 = p0 + nrm * 10 * sc
        side = np.array([-nrm[1], nrm[0]], np.float32)
        lim = ZM_COL1 + 110                                          # 左边别伸进“油腻”那列字
        if nrm[0] < -0.05 and p0[0] + nrm[0] * Lk < lim:
            L2 = max(0.0, (p0[0] - lim) / -nrm[0])
            if L2 < 0.6 * Lk:
                continue
            Lk = L2
        p1 = p0 + nrm * Lk * 0.50 + side * bend * Lk * 0.30
        p2 = p0 + nrm * Lk + side * bend * Lk * 0.05
        draw_line(cv, [tuple(p0), tuple(p1), tuple(p2)], 3, AMBER, op=op, glow=0.3)


def scene_zm(cv, t):
    if t >= 136.30:
        return
    q_in = eo(prog(t, T0, T0 + 0.35))
    q_out = eio(prog(t, 135.80, 136.25))
    vw = zm_view(t)
    cx, cy, s = vw
    img = view(zm_frame(zm_src(t)), W, H, cx, cy, s)
    img = sharpen(img, 0.30)
    P = zm_pts(t, vw)
    k = zm_left_shade() * eo(prog(t, T_YOUNI - 0.30, T_YOUNI + 0.10))
    img = img * (1 - k) + NAVY * k
    o = q_in * (1 - q_out)
    cv[:] = cv * (1 - o) + img * o
    if o <= 0:
        return
    if P is not None:
        zm_hair(cv, P, t, o)
    _T[0] = t
    # 右列：油腻
    chars_v(cv, "油腻", ZM_COL1, 196, 150, CREAM, [T_YOUNI, T_YOUNI + 0.14], op=o, font=SERIF)
    zm_oil_word(cv, "油腻", ZM_COL1, 196, 150, T_YOUNI, o)
    # 左列：病根（小字）→ 炸毛（琥珀大字，砸下来）
    chars_v(cv, "病根", ZM_COL2, 196, 56, GREY_L, [T_BINGGEN, T_BINGGEN + 0.18], op=o, font=SANSB)
    hl = eo(prog(t, T_BINGGEN + 0.30, T_ZHAMAO - 0.05))                # 病根 → 往下牵一根细线，等着“炸毛”
    if hl > 0:
        draw_line(cv, [(ZM_COL2, 330), (ZM_COL2, 330 + 58 * hl)], 2.5, AMBER, op=o * 0.85)
    for i, ch in enumerate("炸毛"):
        oq, kk = stamp(t, T_ZHAMAO + 0.13 * i, 0.18, 0.32)
        if oq > 0:
            put_text(cv, ch, ZM_COL2, 470 + i * 162, 150, AMBER, SERIF, anchor="mm", op=oq * o, s_=kk, glow=0.35)


# =================================================================== ②③ 135.9–150.3 哭的程度 + 复合情绪（眼泪量杯）
CRY_BOX = (70, 116, 1152, 648)
DROP_C = (1395, 200, 790, 170)                       # 泪滴：中线 x、尖顶 y、底 y、圆半径
LVL = [0.28, 0.58, 0.88]
LVL_NAME = ["哽咽", "回想着落泪", "伤心大哭"]
LVL_T = [T_GY, T_HX, T_DK]
LAB_X = 1590
LAYERS = [("几分不可置信", 0.00, 0.30, T_JIFEN, np.array([0.80, 0.77, 0.70], np.float32)),
          ("少许期待", 0.30, 0.42, T_SHAOXU, np.array([0.98, 0.84, 0.52], np.float32)),
          ("最终落泪", 0.42, 0.90, T_ZUIZHONG, AMBER)]


@functools.lru_cache(maxsize=1)
def drop_geo():
    cx, ty, by, R = DROP_C
    cy = by - R
    hh = by - ty + 40
    w = 2 * R + 40
    yy, xx = np.mgrid[0:hh, 0:w].astype(np.float32)
    X = xx - w / 2; Y = yy + ty - 20
    # 泪滴：下半是圆，上半收成尖
    hw = np.where(Y >= cy, np.sqrt(np.maximum(R ** 2 - (Y - cy) ** 2, 0)),
                  R * np.clip((Y - ty) / (cy - ty), 0, 1) ** 1.35)
    sd = np.abs(X) - hw                                      # 粗略的有符号距离（横向）
    inside = np.clip(0.5 - sd, 0, 1) * (Y >= ty - 1) * (Y <= by + 1)
    ring = np.clip(1 - np.abs(sd) / 3.2, 0, 1) * (Y >= ty - 3) * (Y <= by + 3)
    # 底部圆弧的描边（横向距离在底部不准，补一圈）
    rr = np.sqrt(X ** 2 + (Y - cy) ** 2)
    ring = np.maximum(ring, np.clip(1 - np.abs(rr - R) / 3.2, 0, 1) * (Y >= cy))
    inside = np.where(Y >= cy, np.clip(0.5 - (rr - R), 0, 1), inside)
    return inside.astype(np.float32), ring.astype(np.float32), int(cx - w / 2), int(ty - 20), Y


def lvl_y(f):
    cx, ty, by, R = DROP_C
    return by - f * (by - ty)


def cry_level(t):
    """单一液面（第②段）。"""
    f = 0.0
    for k, tt in enumerate(LVL_T):
        q = eback(prog(t, tt, tt + 0.40), 1.2)
        f = lerp(f, LVL[k], q) if q > 0 else f
    q = eio(prog(t, T_KONGZHI, T_KONGZHI + 0.70))                    # 控制住：降回第一档
    f = lerp(f, LVL[0], q)
    f *= 1 - eio(prog(t, T_HAINENG - 0.05, T_HAINENG + 0.40))         # 复合情绪前倒空
    return f


def draw_drop(cv, t, op):
    inside, ring, X0, Y0, Y = drop_geo()
    hh, w = inside.shape
    xs = np.arange(w, dtype=np.float32)
    P = np.zeros((hh, w, 3), np.float32); A = np.zeros((hh, w), np.float32)
    # 玻璃底色
    A += inside * 0.35; P += inside[..., None] * np.array([0.08, 0.075, 0.07], np.float32) * 0.35
    def fill(f0, f1, col, wav):
        if f1 - f0 < 1e-3:
            return
        ytop = lvl_y(f1) + wav * np.sin(xs / 38 + t * 5.0)[None, :]
        ybot = lvl_y(f0) + (wav * np.sin(xs / 38 + t * 5.0)[None, :] if f0 > 0.001 else 0)
        m = np.clip(Y - ytop + 0.5, 0, 1) * np.clip(ybot - Y + 0.5, 0, 1) * inside
        # 液面一道亮边
        edge = np.exp(-((Y - ytop) / 2.5) ** 2) * inside
        nonlocal P, A
        P = P * (1 - m[..., None]) + m[..., None] * col * 0.92 + edge[..., None] * np.array([1, 0.95, 0.85], np.float32) * 0.5
        A = np.maximum(A, m * 0.95)
    if t < T_HAINENG + 0.4:
        f = cry_level(t)
        slosh = 5 * math.exp(-max(0, t - max([x for x in LVL_T + [T_KONGZHI] if x <= t] or [0])) * 2.5)
        fill(0, f, AMBER, 3 + slosh)
    else:
        for (nm, a, b, tt, col) in LAYERS:
            q = eo(prog(t, tt, tt + 0.45))
            if q > 0:
                fill(a, a + (b - a) * q, col, 3)
    P = P * (1 - ring[..., None]) + ring[..., None] * AMBER; A = np.maximum(A, ring)
    g = cv2.GaussianBlur(ring, (0, 0), 6) * 0.35
    P = P + AMBER * g[..., None] * (1 - A[..., None]); A = A + g * (1 - A)
    return L(P.astype(np.float32), A.astype(np.float32)), X0, Y0


def cry_content(t):
    """(片名, 源秒数) — 面板里该放什么。"""
    if t < T_GY:
        return "zm", 8.60
    if t < T_HX:
        return "gy", 1.0 + (t - T_GY)
    if t < T_DK:
        return "yt", 2.0 + (t - T_HX)
    if t < T_KONGZHI:
        return "dk", 0.40 + (t - T_DK)
    if t < T_HAINENG:
        return "gy", min(3.10, 0.6 + (t - T_KONGZHI))
    return "fh", clamp(t - FH_IN, 0, 4.00)


CAMS = {}


def cam_for(k, box):
    key = (k, box[2], box[3])
    if key not in CAMS:
        rng = {"zm": (4.6, 8.6), "gy": (0, 3.1), "yt": (1.8, 3.8), "dk": (0.3, 2.5), "fh": (0, 4.0)}[k]
        frac = {"zm": 0.70, "gy": 0.66, "yt": 0.62, "dk": 0.64, "fh": 0.70}[k]
        CAMS[key] = face_cam(k, rng[0], rng[1], box[2], box[3], face_frac=frac, dy=0.04)
    return CAMS[key]


def cry_box(t):
    """②③ 面板位置；④ 开始放大居中。"""
    q = eio(prog(t, T_DAN, T_DAN + 0.55))
    a = CRY_BOX; b = (190, 60, 1540, 790)
    return tuple(lerp(a[i], b[i], q) for i in range(4))


def scene_cry(cv, t):
    if t < 135.86 or t >= T_ZB_END:
        return
    op_p = 1.0 if t >= T_GY else 0.0                                    # 哽咽之前面板空着（炸毛片已退场）
    k, s = cry_content(t)
    if t >= T_DAN:
        k, s = "fh", 4.0
    box = cry_box(t)
    if op_p > 0:
        bw, bh = int(round(box[2])), int(round(box[3]))
        if t >= T_DAN:
            cam = zoom_cam(t, bw, bh)
        else:
            cam = cam_for(k, CRY_BOX)
        img = cam.img(clip(k, s) if t < T_DAN else clip_still("fh", 4.0))
        # 换片：0.14 秒叠化
        for tt, kk_prev, sp in [(T_HX, "gy", T_HX - T_GY + 1.0), (T_DK, "yt", 2.0 + T_DK - T_HX), (T_KONGZHI, "dk", 0.4 + T_KONGZHI - T_DK),
                                (T_HAINENG, "gy", 3.10)]:
            q = prog(t, tt, tt + 0.14)
            if 0 < q < 1:
                prev = cam_for(kk_prev, CRY_BOX).img(clip_still(kk_prev, round(sp, 2)))
                img = prev * (1 - q) + img * q
        sl = eo(prog(t, T_GY, T_GY + 0.30))
        flash = math.exp(-max(0, t - max([x for x in [T_GY, T_HX, T_DK, T_KONGZHI, T_HAINENG] if x <= t] or [0])) * 6)
        panel(cv, img, (box[0] - 120 * (1 - sl), box[1], box[2], box[3]), op=sl, amber=0.9 * flash)
        # 微表情：放大镜看他脸
        if T_WBQ <= t < T_HAINENG + 0.1:
            magnifier_wbq(cv, t, cam, box)
    # 泪滴
    op_d = eo(prog(t, T_KU, T_KU + 0.40)) * (1 - eio(prog(t, T_DAN, T_DAN + 0.35)))
    if op_d > 0:
        lay, X0, Y0 = draw_drop(cv, t, op_d)
        dy = -520 * (1 - eback(prog(t, T_KU, T_KU + 0.45), 1.4)) + 0
        dx = 300 * eio(prog(t, T_DAN, T_DAN + 0.35)) + (W / 2 - DROP_C[0]) * (1 - eio(prog(t, T_GY - 0.05, T_GY + 0.35)))
        place(cv, lay, X0 + dx, Y0 + dy, op=op_d)
        cry_labels(cv, t, dx, op_d)


def cry_labels(cv, t, dx, op):
    cx = DROP_C[0] + dx
    if t < T_HAINENG + 0.2:
        q = eo(prog(t, T_CHENGDU, T_CHENGDU + 0.35))
        cur = cry_level(t)
        fade = 1 - eio(prog(t, T_HAINENG - 0.05, T_HAINENG + 0.25))
        for k in range(3):
            qk = eo(prog(t, T_CHENGDU + 0.08 * k, T_CHENGDU + 0.08 * k + 0.35))
            if qk <= 0:
                continue
            y = lvl_y(LVL[k])
            lit = (LVL_T[k] <= t) and abs(cur - LVL[k]) < 0.06 and t < T_HAINENG
            col = AMBER if lit else GREY_L
            draw_line(cv, [(cx + drop_halfw(y) + 8, y), (LAB_X - 18 + dx, y)], 3, col, op * qk * fade)
            put_text(cv, LVL_NAME[k], LAB_X + dx + 30 * (1 - qk), y - 34, 56, col, SANSB, op=op * qk * fade,
                     glow=0.25 if lit else 0)
        # 控制住：泪滴里一个往下压的箭头；“幅度”：尖顶上方出胶囊
        qa = eo(prog(t, T_KONGZHI, T_KONGZHI + 0.45)) * fade
        if qa > 0:
            ya, yb = lvl_y(LVL[2]) + 10, lvl_y(LVL[0]) - 26
            yb_ = lerp(ya, yb, qa)
            draw_line(cv, [(cx, ya), (cx, yb_)], 6, CREAM, op * qa, glow=0.2)
            draw_line(cv, [(cx - 22, yb_ - 24), (cx, yb_), (cx + 22, yb_ - 24)], 6, CREAM, op * qa, glow=0.2)
        o, k_ = stamp(t, T_FUDU, 0.22, 0.25)
        if o > 0:
            pill(cv, "控制幅度", cx, DROP_C[1] - 70, lit=True, size=56, op=op * o * fade, sc=k_)
    else:
        o, k_ = stamp(t, T_FUHE, 0.24, 0.2)
        if o > 0:
            pill(cv, "复合情绪", cx, DROP_C[1] - 70, lit=True, size=60, op=op * o, sc=k_)
        for (nm, a, b, tt, col) in LAYERS:
            q = eo(prog(t, tt, tt + 0.40))
            if q <= 0:
                continue
            y = lvl_y((a + b) / 2)
            draw_line(cv, [(cx + drop_halfw(y) + 8, y), (LAB_X - 18 + dx, y)], 3, col, op * q)
            put_text(cv, nm, LAB_X + dx + 30 * (1 - q), y - 32, 52, col, SANSB, op=op * q)


def drop_halfw(y):
    cx, ty, by, R = DROP_C
    cy = by - R
    if y >= cy:
        return math.sqrt(max(R ** 2 - (y - cy) ** 2, 0))
    return R * clamp((y - ty) / (cy - ty)) ** 1.35


def magnifier_wbq(cv, t, cam, box):
    """“微表情”：放大镜贴到哽咽的嘴和眼睛中间，放大 2.2 倍。"""
    q = eback(prog(t, T_WBQ, T_WBQ + 0.35), 1.3) * (1 - eio(prog(t, T_HAINENG - 0.1, T_HAINENG + 0.1)))
    if q <= 0.01:
        return
    k, s = cry_content(t)
    P = T4.at(k, s)
    c_src = P[[13, 14, 61, 291, 2]].mean(0)                          # 嘴和鼻下之间
    pc = cam.pt(c_src, box[0], box[1])
    R = 150
    z = 2.0
    sub = Cam(c_src[0], c_src[1], cam.s * z, 2 * R, 2 * R).img(clip(k, s))
    m = rr_fill(2 * R, 2 * R, R)
    lens_c = (pc[0] + 260, pc[1] - 120)
    draw_line(cv, [pc, lens_c], 3, AMBER, op=q * 0.9)
    dot(cv, pc[0], pc[1], 7, AMBER, q)
    sz = q
    lay = L(sub * m[..., None], m)
    place_c(cv, lay, lens_c[0], lens_c[1], sz)
    ring = r1.rr_ring(2 * R, 2 * R, R, 5)
    place_c(cv, L(ring[..., None] * AMBER, ring), lens_c[0], lens_c[1], sz)
    pill(cv, "微表情", lens_c[0], lens_c[1] + R * sz + 40, lit=True, size=56, op=q)


# =================================================================== ④ 150.0–156.2 五官轮盘 → 嘴巴
FEAT = {"眉毛": [70, 63, 105, 66, 107, 336, 296, 334, 293, 300],
        "眼睛": [33, 133, 159, 145, 263, 362, 386, 374],
        "鼻子": [6, 197, 195, 5, 4, 98, 327, 2],
        "嘴巴": [61, 291, 0, 17, 13, 14, 40, 270, 91, 321]}
ROUL = ["眉毛", "鼻子", "嘴巴", "眉毛", "鼻子", "嘴巴"]
ROUL_D = [0.30, 0.36, 0.42, 0.52, 0.64, 0.82]
ROUL_T0 = T_ZUIBA - sum(ROUL_D)


def zoom_cam(t, bw, bh):
    """④：复合情绪最后一帧放大，脸占满面板。"""
    c0 = cam_for("fh", CRY_BOX)
    q = eio(prog(t, T_DAN, T_DAN + 0.55))
    cx, cy, fh = face_box("fh", 3.9, 4.0)
    s1 = bh * 0.86 / fh
    s = lerp(c0.s * bw / CRY_BOX[2], s1, q)
    zq = eio(prog(t, T_ZUIBA, T_ZUIBA + 0.40))
    P = T4.at("fh", 4.0)
    mc = P[FEAT["嘴巴"]].mean(0)
    s *= 1 + 0.35 * zq
    ccx = lerp(lerp(c0.cx, cx, q), mc[0], 0.6 * zq)
    ccy = lerp(lerp(c0.cy, cy + 0.03 * bh / s1, q), mc[1], 0.6 * zq)
    return Cam(ccx, ccy, s, bw, bh)


def feat_box(cam, name, ox, oy, pad=22):
    P = T4.at("fh", 4.0)
    pts = cam.pt(P[FEAT[name]], ox, oy)
    x0, y0 = pts.min(0) - pad; x1, y1 = pts.max(0) + pad
    return np.array([x0, y0, x1, y1], np.float32)


def scene_roulette(cv, t):
    if not (T_DAN <= t < T_ZB_END):
        return
    box = cry_box(t)
    bw, bh = int(round(box[2])), int(round(box[3]))
    cam = zoom_cam(t, bw, bh)
    ox, oy = box[0], box[1]
    # 眼神戏：框住眼睛 + ✓
    qe = prog(t, T_YSX - 0.05, T_YSX + 0.30)
    if qe > 0:
        b = feat_box(cam, "眼睛", ox, oy)
        dim = 1 - eio(prog(t, T_WUGUAN - 0.05, T_WUGUAN + 0.30))
        col = AMBER
        brk(cv, tuple(b), qe, col, 34, 5, op=dim, glow=0.3)
        o, k = stamp(t, T_YSX, 0.22, 0.25)
        pill(cv, "眼神 ✓", b[2] + 110, b[1] - 10, lit=True, size=56, op=o * dim, sc=k)
        o2, k2 = stamp(t, T_GOU, 0.22, 0.3)
        if o2 > 0:
            put_text(cv, "够了吗？", b[2] + 110, b[1] + 90, 72, CREAM, SERIF, anchor="mt", op=o2 * dim, s_=k2)
    # 轮盘：一个框在五官间滑动，越来越慢，停在嘴巴
    if t >= ROUL_T0 - 0.25:
        ts = np.cumsum([0] + ROUL_D) + ROUL_T0
        i = int(np.clip(np.searchsorted(ts, t, side="right") - 1, 0, len(ROUL)))
        if t < ROUL_T0:
            cur = feat_box(cam, ROUL[0], ox, oy); name = ROUL[0]; op = eo(prog(t, ROUL_T0 - 0.25, ROUL_T0))
        elif i >= len(ROUL):
            cur = feat_box(cam, "嘴巴", ox, oy); name = "嘴巴"; op = 1.0
        else:
            a = feat_box(cam, ROUL[i - 1] if i > 0 else ROUL[0], ox, oy)
            b = feat_box(cam, ROUL[i], ox, oy)
            q = eio(prog(t, ts[i], ts[i] + ROUL_D[i] * 0.75))
            cur = a * (1 - q) + b * q; name = ROUL[i] if q > 0.5 else (ROUL[i - 1] if i > 0 else ROUL[0]); op = 1.0
        landed = t >= T_ZUIBA
        col = AMBER if landed else CREAM
        brk(cv, tuple(cur), 1.0, col, 30 if not landed else 40, 5 if not landed else 7, op=op, glow=0.4 if landed else 0.15)
        if not landed:
            put_text(cv, name, (cur[0] + cur[2]) / 2, cur[3] + 18, 52, CREAM, SANSB, anchor="mt", op=op * 0.95)
        else:
            o, k = stamp(t, T_ZUIBA, 0.22, 0.35)
            put_text(cv, "嘴巴！", cur[2] + 40, (cur[1] + cur[3]) / 2 - 75, 140, AMBER, SERIF, op=o, s_=k, glow=0.4)


# =================================================================== ⑤ 156.3–164.5 嘴巴的微动作（放大镜）
MZ_BOX = (70, 116, 1152, 648)
LENS_C, LENS_R = (1545, 400), 230
LIP_OUT = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146, 61]
LIP_IN_UP = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308]
LIP_IN_LO = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308]
LIP_LOW = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291]


def mouth_content(t):
    if t < 159.90:
        return "gy", min(3.10, max(0.0, (t - GAP_AT) * 0.55))
    if t < 162.90:
        return "fh", 1.2 * (t - 159.90) / 3.0
    return "fh", min(4.0, 1.2 + (t - 162.90))


def scene_mouth(cv, t):
    if not (GAP_AT <= t < T_JIA + 0.10):
        return
    k, s = mouth_content(t)
    cam = cam_for(k, MZ_BOX)
    q_in = eo(prog(t, GAP_AT, GAP_AT + 0.40))
    q_out = eio(prog(t, T_JIA - 0.22, T_JIA + 0.08))
    img = cam.img(clip(k, s))
    qs = prog(t, 159.90, 160.04)
    if 0 < qs < 1:
        p0 = cam_for("gy", MZ_BOX).img(clip_still("gy", round(min(3.1, (159.90 - GAP_AT) * 0.55), 2)))
        img = p0 * (1 - qs) + img * qs
    op = q_in * (1 - q_out)
    yoff = 40 * (1 - q_in) + 80 * q_out
    box = (MZ_BOX[0], MZ_BOX[1] + yoff, MZ_BOX[2], MZ_BOX[3])
    panel(cv, img, box, op=op)
    # 放大镜
    P = T4.at(k, s)
    mc = P[LIP_OUT].mean(0)
    mw = float(np.ptp(P[LIP_OUT][:, 0]))
    z = (LENS_R * 2 * 0.62) / mw
    lc = Cam(mc[0], mc[1] - 0.06 * mw, z, 2 * LENS_R, 2 * LENS_R)
    sub = lc.img(clip(k, s))
    ql = eback(prog(t, GAP_AT + 0.15, GAP_AT + 0.55), 1.3) * (1 - q_out)
    if ql > 0.01:
        R = LENS_R
        # 嘴唇描线（抿住：整圈；倒吸：下唇加亮）
        m = rr_fill(2 * R, 2 * R, R)
        place_c(cv, L(sub * m[..., None], m), LENS_C[0], LENS_C[1] + yoff, ql, op)
        lo = eo(prog(t, T_MCQ - 0.1, T_MCQ + 0.4)) if t < 159.90 else eo(prog(t, T_WWZK - 0.1, T_WWZK + 0.4))
        if lo > 0:
            pts_out = lc.pt(P[LIP_OUT]); pts_out = (pts_out - R) * ql + np.array([LENS_C[0], LENS_C[1] + yoff])
            draw_line(cv, partial(pts_out, lo), 3, AMBER, op * 0.85, glow=0.3)
            if t >= 159.90:
                ql2 = eo(prog(t, T_XCQC - 0.05, T_XCQC + 0.30))
                if ql2 > 0:
                    pl = lc.pt(P[LIP_LOW]); pl = (pl - R) * ql + np.array([LENS_C[0], LENS_C[1] + yoff])
                    draw_line(cv, partial(pl, ql2), 7, AMBER, op, glow=0.6)
        ring = r1.rr_ring(2 * R, 2 * R, R, 5)
        place_c(cv, L(ring[..., None] * AMBER, ring), LENS_C[0], LENS_C[1] + yoff, ql, op)
        # 引线：面板上的嘴 → 放大镜
        pm = cam.pt(mc, box[0], box[1])
        ang = math.atan2(pm[1] - (LENS_C[1] + yoff), pm[0] - LENS_C[0])
        edge = (LENS_C[0] + math.cos(ang) * R * ql, LENS_C[1] + yoff + math.sin(ang) * R * ql)
        draw_line(cv, [pm, edge], 3, AMBER, op * 0.8 * ql)
        dot(cv, pm[0], pm[1], 7, AMBER, op * ql)
    # 标题胶囊 + 提示词
    if t < 159.90:
        o, k_ = stamp(t, T_MIN, 0.22, 0.2)
        if o > 0:
            pill(cv, "伤心 · 抿嘴", LENS_C[0], 105 + yoff, lit=True, size=56, op=o * op * (1 - eio(prog(t, 159.75, 159.95))), sc=k_)
        fr = eio(prog(t, T_MCQ, T_MCQ + 0.65))
        if fr > 0:
            text_wipe(cv, "嘴唇轻轻抿住", LENS_C[0] - 228, 690 + yoff, 76, AMBER, fr,
                      op=op * (1 - eio(prog(t, 159.75, 159.95))))
    else:
        o, k_ = stamp(t, T_DXY, 0.22, 0.2)
        if o > 0:
            pill(cv, "倒吸一口气", LENS_C[0], 105 + yoff, lit=True, size=56, op=o * op, sc=k_)
        f1 = eio(prog(t, T_ZC2, T_ZC2 + 1.05))
        if f1 > 0:
            text_wipe(cv, "嘴唇无声地微微张开，", LENS_C[0] - 300, 676 + yoff, 60, CREAM, f1, op=op)
        f2 = eio(prog(t, T_XCQC, T_XCQC + 0.45))
        if f2 > 0:
            text_wipe(cv, "下唇轻颤", LENS_C[0] - 300, 762 + yoff, 76, AMBER, f2, op=op)


# =================================================================== ⑥⑦ 164.3–177.5 舞台：线稿脸 → 微表情公式 → 反向限制 → 伪人
# 参照上一期没有素材时的插画段落（暗底 + 暖光锥 + 颗粒 + 发光线稿 + 衬线字逐字出），
# 以及上一期“伪人”那段的素材表现（素材铺满全屏、琥珀细线标注、竖排大字、三联竖条 + 抖动金线、暗浪淹没）。
SERIF_B = "/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc"
NAVY = np.array([0.036, 0.040, 0.056], np.float32)
LINE = np.array([0.94, 0.88, 0.77], np.float32)        # 线稿暖白
LIPC = np.array([0.78, 0.22, 0.17], np.float32)        # 插画唇色
WARM = np.array([0.95, 0.62, 0.28], np.float32)        # 光锥

ST_IN = (164.28, 164.62)                               # 舞台淡入
DRAW = (164.30, 165.10)                                # 线稿画出
FLY = (166.88, 167.42)                                 # 标签飞成公式
FB_OUT = (169.45, 169.95)                              # 公式退场
PUSH = (171.02, 171.58)                                # 线稿推近到素材位置
FT_IN = (171.30, 171.62)                               # 素材在线稿下面淡入
HEAD_MV = (171.18, 171.52)                             # “反向限制”挪到右上
TRI = (175.08, 175.46)                                 # 三联竖条
WAVE = (176.98, 177.46)                                # 规避掉：暗浪淹没

R1_T = [171.64, 171.78, 171.88, 172.12, 172.32]        # 不五官扭曲（逐字跟口播）
R2_T = [172.66, 172.84, 173.04, 173.18, 173.34, 173.48, 173.64]
R3_T = [173.96, 174.20, 174.42, 174.58, 174.76]
TITLE_T = [167.66, 167.82, 168.04, 168.24, 168.42]     # 微表情公式
FX_T = [170.54, 170.62, 170.70, 170.78]                # 反向限制


@functools.lru_cache(maxsize=1)
def stage_base():
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    r = np.sqrt(((xx - W / 2) / (W * 0.60)) ** 2 + ((yy - H * 0.45) / (H * 0.80)) ** 2)
    img = NAVY[None, None, :] * (1.30 - 0.60 * np.clip(r, 0, 1.4))[..., None]
    # 顶上打下来的暖光锥（带网点）
    hw = 70 + 0.40 * (yy + 60)
    d = np.abs(xx - W / 2) / hw
    cone = np.clip((1.0 - d) / 0.22, 0, 1) ** 1.5 * np.clip(1 - yy / (H * 1.25), 0, 1) ** 0.8
    g = 7.0
    fx = (xx % g) - g / 2; fy = (yy % g) - g / 2
    dd = np.sqrt(fx ** 2 + fy ** 2) / (g * 0.62)
    dots = np.clip((cone * 0.9 - dd) * 4 + 0.5, 0, 1)
    light = cone * 0.55 + dots * cone * 0.45
    img = img + WARM[None, None, :] * light[..., None] * 0.19
    return img.astype(np.float32)


@functools.lru_cache(maxsize=6)
def grain(i):
    rng = np.random.default_rng(100 + i)
    n = rng.standard_normal((H, W)).astype(np.float32)
    return cv2.GaussianBlur(n, (0, 0), 0.7) * 0.020


def stage_img(t):
    return stage_base() + grain(int(t * 12) % 6)[..., None]


# ------------------------------------------------------------------ 线稿脸（用夸张哭泣素材里他平静时的那一帧的人脸关键点画）
KQ_N = 0.30
JAW = [454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234]
TOP = [234, 127, 162, 21, 54, 103, 67, 109, 10, 338, 297, 332, 284, 251, 389, 356, 454]
BROWS = [([70, 63, 105, 66, 107], [46, 53, 52, 65, 55]), ([300, 293, 334, 296, 336], [276, 283, 282, 295, 285])]
EYE_R = [263, 466, 388, 387, 386, 385, 384, 398, 362, 382, 381, 380, 374, 373, 390, 249, 263]
NOSE_SIDE = [193, 122, 196, 3, 51, 45]
NOSE_BASE = [129, 98, 97, 2, 326, 327, 358]
MOUTH_LINE = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308]
KQ_A, KQ_Y0, KQ_S = 200.0, 201.0, 1.12                 # 素材铺满：源 (x-200, y-201)×1.12


@functools.lru_cache(maxsize=1)
def kq_neutral():
    return T4.at("kq", KQ_N).astype(np.float32)


@functools.lru_cache(maxsize=1)
def face_metrics():
    P = kq_neutral()
    c = (P[JAW + TOP].min(0) + P[JAW + TOP].max(0)) / 2
    fw = float(np.ptp(P[JAW][:, 0])); fh = float(P[152, 1] - P[10, 1])
    return c, fw, fh


def _bez(p0, p1, p2, n=14):
    u = np.linspace(0, 1, n)[:, None]
    return (1 - u) ** 2 * p0 + 2 * (1 - u) * u * p1 + u ** 2 * p2


def lineart(P, breath=0.0):
    """源坐标里的线稿：{名字: 折线}。breath>0 时肩膀/领口抬起（源像素）。"""
    c, fw, fh = face_metrics()
    out = {}
    out["jaw"] = P[JAW]
    top = P[TOP]
    cc = (P[JAW + TOP].min(0) + P[JAW + TOP].max(0)) / 2
    hair = cc + (top - cc) * np.array([1.13, 1.20]) + np.array([0, -0.03 * fh])
    hair[0] = P[234] + np.array([-0.02 * fw, -0.05 * fh]); hair[-1] = P[454] + np.array([0.02 * fw, -0.05 * fh])
    out["hair"] = hair
    for k, (a, b) in enumerate([(127, 93), (356, 323)]):                    # 耳朵
        p0, p2 = P[a], P[b]
        sgn = -1 if k == 0 else 1
        p1 = (p0 + p2) / 2 + np.array([sgn * 0.13 * fw, 0])
        out[f"ear{k}"] = _bez(p0, p1, p2)
    for k, (up, lo) in enumerate(BROWS):
        out[f"brow{k}"] = np.vstack([P[up], P[lo][::-1], P[up][:1]])
    out["eye0"] = P[r2.F.EYE_L]; out["eye1"] = P[EYE_R]
    out["nose_s"] = P[NOSE_SIDE]; out["nose_b"] = P[NOSE_BASE]
    out["lips"] = P[LIP_OUT]; out["mouth"] = P[MOUTH_LINE]
    chin = P[152]
    nl = np.array([c[0] - 0.22 * fw, P[136, 1]]); nr = np.array([c[0] + 0.22 * fw, P[365, 1]])
    ny = chin[1] + 0.26 * fh - breath
    out["neck0"] = np.array([nl, [nl[0] - 0.01 * fw, ny]]); out["neck1"] = np.array([nr, [nr[0] + 0.01 * fw, ny]])
    sy = chin[1] + 0.36 * fh - breath
    out["sh0"] = _bez(np.array([nl[0] - 0.01 * fw, ny]), np.array([c[0] - 0.55 * fw, ny + 0.02 * fh]), np.array([c[0] - 0.95 * fw, sy]))
    out["sh1"] = _bez(np.array([nr[0] + 0.01 * fw, ny]), np.array([c[0] + 0.55 * fw, ny + 0.02 * fh]), np.array([c[0] + 0.95 * fw, sy]))
    return out


ORDER = [("jaw", 0.00, 0.50), ("hair", 0.05, 0.60), ("ear0", 0.30, 0.55), ("ear1", 0.30, 0.55),
         ("brow0", 0.25, 0.55), ("brow1", 0.25, 0.55), ("eye0", 0.20, 0.50), ("eye1", 0.20, 0.50),
         ("nose_s", 0.32, 0.60), ("nose_b", 0.40, 0.65), ("lips", 0.38, 0.70), ("mouth", 0.45, 0.72),
         ("neck0", 0.50, 0.72), ("neck1", 0.50, 0.72), ("sh0", 0.62, 0.95), ("sh1", 0.62, 0.95)]
FEATS = ("brow0", "brow1", "eye0", "eye1", "nose_s", "nose_b", "lips", "mouth")


def fill_poly(cv, pts, col, op, feather=1.0, glow=0.0):
    pts = np.asarray(pts, np.float32)
    pad = int(6 + glow * 30)
    x0, y0 = np.floor(pts.min(0)).astype(int) - pad; x1, y1 = np.ceil(pts.max(0)).astype(int) + pad
    w, h = x1 - x0, y1 - y0
    if w <= 2 or h <= 2 or op <= 0.003:
        return
    m = np.zeros((h, w), np.float32)
    cv2.fillPoly(m, [np.int32((pts - [x0, y0]) * 8)], 1.0, cv2.LINE_AA, shift=3)
    if feather > 0:
        m = cv2.GaussianBlur(m, (0, 0), feather)
    if glow > 0:
        gm = cv2.GaussianBlur(m, (0, 0), 6 + glow * 10) * glow
        place(cv, L(np.ones((h, w, 3), np.float32) * col * gm[..., None], gm), x0, y0, op=op * 0.8)
    place(cv, L(np.ones((h, w, 3), np.float32) * col * m[..., None], m), x0, y0, op=op)


SKIN = np.array([0.20, 0.125, 0.088], np.float32)
HAIRC = np.array([0.055, 0.048, 0.044], np.float32)


def draw_face(cv, P, xf, t, draw=1.0, op=1.0, lit=None, breath=0.0, keep=None, amber_feats=0.0, wob=0.0,
              fills=0.0, fill_feats=True, body_op=1.0):
    """xf(pts)→画面坐标。draw 0..1 线稿画出进度；lit: {"eye","lip","brow"} 0..1 点亮；keep 只画这些部件；
    fills：脸/头发/脖子的底色；body_op：五官以外的线条透明度。"""
    lit = lit or {}
    paths = lineart(P, breath)
    if fills > 0:
        fo = op * fills
        n0, n1 = xf(paths["neck0"]), xf(paths["neck1"])
        fill_poly(cv, [n0[0], n0[1], n1[1], n1[0]], SKIN * 0.8, fo, 1.0)
        hair = xf(paths["hair"]); top = xf(P[TOP])
        fill_poly(cv, np.vstack([hair, top[::-1]]), HAIRC, fo, 1.5)
        fill_poly(cv, xf(np.vstack([P[JAW], P[TOP][1:]])), SKIN, fo, 1.5)
    for name, a, b in ORDER:
        if keep is not None and name not in keep:
            continue
        o_ = op if name in FEATS else op * body_op
        if o_ <= 0.003:
            continue
        q = clamp((draw - a) / (b - a)) if draw < 1 else 1.0
        if q <= 0:
            continue
        pts = xf(paths[name])
        if wob > 0 and name in FEATS:
            c = pts.mean(0)
            k = np.arange(len(pts))
            pts = c + (pts - c) * (1 + 0.10 * wob) + np.stack([np.sin(k * 1.9 + t * 11), np.cos(k * 1.3 + t * 9)], -1) * 4 * wob
        e = eo(q)
        kind = "eye" if name.startswith("eye") else "lip" if name in ("lips", "mouth") else "brow" if name.startswith("brow") else ""
        lv = lit.get(kind, 0.0) if kind else 0.0
        if name in FEATS:
            lv = max(lv, amber_feats)
        col = LINE * (1 - lv) + AMBER * lv
        if fill_feats and kind == "brow" and lv > 0 and q >= 1:
            fill_poly(cv, pts, AMBER, o_ * lv, 1.0, glow=0.5)
        if fill_feats and kind == "lip" and name == "lips" and q >= 1:
            fill_poly(cv, pts, LIPC * (1 - 0.25 * lv) + AMBER * 0.25 * lv, o_ * (0.55 + 0.40 * lv) * float(fill_feats), 1.2,
                      glow=0.4 * lv)
        draw_line(cv, partial(pts, e), 3.2 if name in FEATS else 2.8, col, o_ * (0.88 + 0.12 * lv), glow=0.25 + 0.35 * lv)
        if kind == "eye" and q >= 1:
            ic = 468 if name == "eye0" else 473
            ir = 469 if name == "eye0" else 474
            c0 = xf(P[[ic]])[0]
            rad = float(np.linalg.norm(xf(P[[ir]])[0] - c0)) * 1.05
            dot(cv, c0[0], c0[1], rad, LINE * (1 - lv) + AMBER * lv, op * (0.55 + 0.45 * lv))
            dot(cv, c0[0], c0[1], rad * 0.45, NAVY, op)
            dot(cv, c0[0] + rad * 0.35, c0[1] - rad * 0.35, max(1.5, rad * 0.18), LINE, op)


def mk_xf(s, c_out, P0=None):
    c, _, _ = face_metrics()
    c_out = np.asarray(c_out, np.float32)
    return lambda pts: (np.asarray(pts, np.float32) - c) * s + c_out


FOOT_C = None


def foot_xf_params():
    c, _, _ = face_metrics()
    return KQ_S, ((c[0] - KQ_A) * KQ_S, (c[1] - KQ_Y0) * KQ_S)


def kq_src(t):
    s = 2.2 + (t - 171.40)
    if s > 6.0:
        s = max(4.4, 6.0 - (t - 175.20) * 0.6)
    return max(2.2, s)


def kq_full(src):
    fr = clip("kq", src).copy()
    roi = fr[900:1065, 1540:1920].copy()                                 # 右下角水印抹掉（左上角那个在取景外）
    m = np.zeros(roi.shape[:2], np.uint8); m[22:122, 38:362] = 255
    fr[900:1065, 1540:1920] = cv2.inpaint(roi, m, 6, cv2.INPAINT_TELEA)
    M = np.float32([[KQ_S, 0, -KQ_A * KQ_S], [0, KQ_S, -KQ_Y0 * KQ_S]])
    img = cv2.warpAffine(fr, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT).astype(np.float32) / 255
    yy = np.arange(H, dtype=np.float32)
    k = 1 - np.clip((yy - 840) / 140, 0, 1) ** 1.2
    img = img * k[:, None, None] + NAVY * (1 - k)[:, None, None]
    return sharpen(img, 0.35)


def kq_xf(pts):
    return (np.asarray(pts, np.float32) - [KQ_A, KQ_Y0]) * KQ_S


# ------------------------------------------------------------------ 文字工具
@functools.lru_cache(maxsize=64)
def _w(s, size, font):
    return fnt(font, size).getlength(s)


def chars_h(cv, s, cx, y, size, col, times, op=1.0, font=SERIF_B, glow=0.0, dur=0.24, cols=None):
    """横排逐字出（淡入 + 上浮）。cx 为整行中心。"""
    x0 = cx - _w(s, size, font) / 2
    for i, ch in enumerate(s):
        q = eo(prog(_T[0], times[i], times[i] + dur))
        if q <= 0:
            continue
        c = cols[i] if cols else col
        put_text(cv, ch, x0 + _w(s[:i], size, font), y + 16 * (1 - q), size, c, font, op=op * q, glow=glow)


def chars_v(cv, s, x, y0, size, col, times, op=1.0, font=SERIF_B, glow=0.0, dur=0.22, cols=None, gapf=1.06):
    """竖排逐字出。x 为列中心。"""
    for i, ch in enumerate(s):
        q = eo(prog(_T[0], times[i], times[i] + dur))
        if q <= 0:
            continue
        c = cols[i] if cols else col
        put_text(cv, ch, x, y0 + i * size * gapf - 14 * (1 - q), size, c, font, anchor="mt", op=op * q, glow=glow)


_T = [0.0]


# ------------------------------------------------------------------ 公式：四个标签（A：贴着五官；B：排成一行）
COLS = [("眼神", "情绪 + 视线", True), ("嘴巴", "情绪 + 微动作", True), ("眉头", None, False), ("呼吸", None, False)]
ROW_Y, SUB_Y, BR_Y = 500, 590, 690
ROW_W = [300, 340, 210, 210]
ROW_GAP = 112


def row_x():
    tot = sum(ROW_W) + ROW_GAP * 3
    x = (W - tot) / 2; xs = []
    for w in ROW_W:
        xs.append(x + w / 2); x += w + ROW_GAP
    return xs


def draw_label(cv, i, cx, cy, size_k, op, sub_op, wipe=1.0, glow=0.0):
    word, sub, must = COLS[i]
    size = int(round((112 if must else 96) * size_k))
    col = AMBER if must else CREAM
    if wipe >= 1:
        put_text(cv, word, cx, cy, size, col, SERIF_B, anchor="mm", op=op, glow=glow)
    else:
        tw = _w(word, size, SERIF_B)
        text_wipe(cv, word, cx - tw / 2, cy - size * 0.62, size, col, wipe, SERIF_B, op=op * min(1.0, wipe * 4))
    if sub and sub_op > 0:
        put_text(cv, sub, cx, cy + size * 0.62 + 8, 52, GREY_L, SANSB, anchor="mt", op=op * sub_op)


def breath_at(t):
    return 7.0 * math.sin((t - T_HUXI) * 2 * math.pi / 1.6) * eo(prog(t, T_HUXI, T_HUXI + 0.4)) if t > T_HUXI else 0.0


PA_C, PA_S = (700, 372), 470.0                     # A 态：剪影在左，标签在右
PB_C = (1000, 440)                                  # 公式组装时：剪影挪到中间当背景
LAB_X = 1480
LAB_Y = {"brow": 175, "eye": 330, "mouth": 545, "chest": 760}
PUSH_P0 = np.array([0.0, 0.10], np.float32)         # 推近时对准的点（头中部）
PUSH_S = 3600.0


def portrait_cs(t):
    """剪影侧脸的位置/大小/透明度：A 态 → 公式背景虚影 → 推近铺满（素材从剪影里透出来）。"""
    fly = eio(prog(t, *FLY))
    c = np.array(PA_C, np.float32) * (1 - fly) + np.array(PB_C, np.float32) * fly
    s = PA_S
    ghost = lerp(1.0, 0.22, eio(prog(t, FLY[0] - 0.02, FLY[0] + 0.40)))
    ghost = lerp(ghost, 1.0, eio(prog(t, 170.80, 171.10)))
    pq = prog(t, *PUSH)
    push = pq ** 2.2 if pq < 1 else 1.0                                  # 越推越快
    if push > 0:
        p0 = c + PUSH_P0 * s
        s = math.exp(lerp(math.log(PA_S), math.log(PUSH_S), push))
        p = p0 * (1 - push) + np.array([W / 2, H / 2], np.float32) * push
        c = p - PUSH_P0 * s
    return c, s, ghost, push


def sil_mask(t):
    import portrait as PT
    c, s, _, _ = portrait_cs(t)
    pts = PT.profile_poly(PT.profile_xf(c, s))
    m = np.zeros((H, W), np.float32)
    cv2.fillPoly(m, [np.int32(np.clip(pts, -4000, 6000) * 8)], 1.0, cv2.LINE_AA, shift=3)
    return cv2.GaussianBlur(m, (0, 0), 1.2)


def formula_part(cv, t):
    """164.3–171.7：线稿脸 + 公式 + “反向限制”。"""
    _T[0] = t
    import portrait as PT
    br = breath_at(t)
    c, sc, ghost, push = portrait_cs(t)
    xf = PT.profile_xf(c, sc)
    lit = {"eye": eo(prog(t, 164.86, 165.12)), "lip": eo(prog(t, 164.96, 165.22)), "brow": eo(prog(t, T_MEI - 0.10, T_MEI + 0.22))}
    hq = eo(prog(t, T_HUXI, T_HUXI + 0.45)) * (1 - eio(prog(t, FLY[0], FLY[0] + 0.3)))
    if t < PUSH[1] + 0.02:
        PT.draw_A(cv, t, {"c": c, "s": sc, "op": ghost, "draw": prog(t, *DRAW), "lit": lit, "breath": br if push <= 0 else 0.0,
                          "breath_line": hq, "disc_op": 1 - eio(prog(t, PUSH[0], PUSH[0] + 0.25)),
                          "feat_op": 1 - eio(prog(t, PUSH[0], PUSH[0] + 0.15))})
    # 四个标签：A 态从五官引线拉到右边（眉头/眼神/嘴巴/呼吸 从上到下），B 态飞成一行
    times = [(164.86, 165.18), (164.98, 165.30), (T_MEI, T_MEI + 0.33), (T_HUXI, T_HUXI + 0.33)]
    xs = row_x()
    out_q = eio(prog(t, *FB_OUT))
    ancA = PT.anchors_profile(PT.profile_xf(PA_C, PA_S), PA_S, br)
    for i in range(4):
        a0, a1 = times[i]
        q = prog(t, a0, a1)
        if q <= 0:
            continue
        key = ["eye", "mouth", "brow", "chest"][i]
        lx, ly = LAB_X, LAB_Y[key]
        fp = ancA[key]; le = (lx - 150, ly)
        fi = eio(prog(t, FLY[0] + 0.05 * i, FLY[1] + 0.05 * i))
        lq = eo(q) * (1 - eio(prog(t, FLY[0] - 0.12, FLY[0] + 0.12)))
        if lq > 0:
            draw_line(cv, partial([fp, le], lq), 2.2, LINE, 0.75 * lq, glow=0.15)
            dot(cv, fp[0], fp[1], 5, AMBER, lq)
        tx = lerp(lx, xs[i], fi); ty = lerp(ly, ROW_Y, fi) - 60 * out_q
        sk = lerp(0.82, 1.0, fi)
        must = COLS[i][2]
        pulse = 0.35 * eo(prog(t, 168.55, 168.75)) * (1 - eo(prog(t, 168.9, 169.3))) if must else 0.0
        draw_label(cv, i, tx, ty, sk, op=1 - out_q, sub_op=eo(prog(t, a0 + 0.15, a1 + 0.15)),
                   wipe=eio(prog(t, a0 + 0.12, a1 + 0.12)) if fi <= 0 else 1.0, glow=0.15 + pulse)
    # 加号
    for i in range(1, 4):
        q = eo(prog(t, FLY[1] - 0.10 + 0.06 * i, FLY[1] + 0.14 + 0.06 * i))
        if q > 0:
            x = (xs[i - 1] + ROW_W[i - 1] / 2 + xs[i] - ROW_W[i] / 2) / 2
            put_text(cv, "+", x, ROW_Y - 60 * out_q, 84, GREY_L, SERIF_B, anchor="mm", op=q * (1 - out_q), s_=1.2 - 0.2 * q)
    # 标题：一个完整的 / 微表情公式
    if t >= 166.88:
        q = eio(prog(t, 166.92, 167.30))
        tw = _w("一个完整的", 52, SANSB)
        text_wipe(cv, "一个完整的", W / 2 - tw / 2, 198 - 60 * out_q, 52, GREY_L, q, SANSB, op=1 - out_q)
        chars_h(cv, "微表情公式", W / 2, 262 - 60 * out_q, 124, CREAM, TITLE_T, op=1 - out_q, glow=0.12)
    # 必写 / 按需：底下两道括线
    for (i0, i1, tt, lab, col, wdt) in [(0, 1, 168.55, "必写", AMBER, 4), (2, 3, 168.85, "按需", GREY_L, 2.5)]:
        q = eio(prog(t, tt, tt + 0.32))
        if q <= 0:
            continue
        x0 = xs[i0] - ROW_W[i0] / 2 + 10; x1 = xs[i1] + ROW_W[i1] / 2 - 10; xm = (x0 + x1) / 2
        y = BR_Y - 60 * out_q
        pts = [(x0, y - 16), (x0, y), (xm - 22, y), (xm, y + 20), (xm + 22, y), (x1, y), (x1, y - 16)]
        mid = len(pts) // 2
        left = partial(pts[:mid + 1][::-1], q)[::-1]; right = partial(pts[mid:], q)
        o = 1 - out_q
        draw_line(cv, left, wdt, col, 0.95 * o, glow=0.35 if col is AMBER else 0)
        draw_line(cv, right, wdt, col, 0.95 * o, glow=0.35 if col is AMBER else 0)
        oq, k = stamp(t, tt + 0.18, 0.22, 0.25)
        put_text(cv, lab, xm, y + 34, 60 if col is AMBER else 54, col, SERIF_B if col is AMBER else SANSB, anchor="mt",
                 op=oq * o, s_=k, glow=0.25 if col is AMBER else 0)
    # 再补一句 / 反向限制（先在中间，随后挪到右上当标题）
    if t >= 169.90:
        o = eo(prog(t, 169.94, 170.24)) * (1 - eo(prog(t, 170.62, 170.88)))
        if o > 0:
            tw = _w("再补一句", 56, SANSB)
            text_wipe(cv, "再补一句", W / 2 - tw / 2, 418, 56, GREY_L, eio(prog(t, 169.94, 170.30)), SANSB, op=o)
        if t < HEAD_MV[0]:
            chars_h(cv, "反向限制", W / 2, 500, 150, RED, FX_T, glow=0.25)


HEAD_C = (1690, 92)


def rules_part(cv, t):
    """171.3–175.5：素材铺满 + 右侧竖排三条 + 琥珀细线标注。"""
    _T[0] = t
    src = kq_src(t)
    P = T4.at("kq", src)
    # 右侧压暗，给竖排字留底
    g = eo(prog(t, FT_IN[0], FT_IN[1])) * (1 - eio(prog(t, *TRI)))
    if g > 0:
        xx = np.arange(W, dtype=np.float32)
        k = np.clip((xx - 1260) / 520, 0, 1) ** 1.3 * 0.80 * g
        cv *= (1 - k)[None, :, None]
    # 1 五官扭曲：五官线稿留在脸上，变琥珀色并扭动
    f_op = 1 - eio(prog(t, 172.45, 172.80))
    if PUSH[1] - 0.02 <= t < 172.85:
        Pn = kq_neutral()
        Pm = P
        draw_face(cv, Pm, kq_xf, t, draw=prog(t, 171.58, 172.05), op=f_op, keep=FEATS, amber_feats=1.0,
                  wob=eo(prog(t, 171.70, 172.0)), fill_feats=False)
    # 2 下巴成 U 字型：横线扫到下半张脸，沿下唇描出 U
    if 172.60 <= t < 174.25:
        o = 1 - eio(prog(t, 173.85, 174.20))
        lip = kq_xf(P[LIP_OUT])
        ytop = float(lip[:, 1].min()) - 30
        sq = eio(prog(t, 172.62, 172.98))
        yl = lerp(-10, ytop, sq)
        cv[:max(0, int(yl))] *= 1 - 0.40 * o
        draw_line(cv, [(0, yl), (W, yl)], 2.5, AMBER, 0.85 * o, glow=0.4)
        u = kq_xf(P[LIP_LOW])
        cu = u.mean(0)
        u = cu + (u - cu) * 1.10 + np.array([0, 16])
        uq = eio(prog(t, 172.92, 173.40))
        draw_line(cv, partial(u, uq), 6, AMBER, o, glow=0.55)
        for end, d in [(u[0], -1), (u[-1], 1)]:                              # 两端虚线往上收
            dashed(cv, end, end + np.array([d * 10, -70]), eo(prog(t, 173.30, 173.55)), AMBER, 3, op=o * 0.8)
        put_text(cv, "U", u[-1][0] + 34, u[-1][1] - 40, 84, AMBER, SERIF_B, op=o * eo(prog(t, 173.34, 173.58)), glow=0.3)
    # 3 面部变红：脸上一层红慢慢烧起来
    rq = eo(prog(t, R3_T[0], R3_T[0] + 0.5)) * (1 - eio(prog(t, 175.0, 175.35)))
    if rq > 0:
        oval = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176,
                149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
        pts = kq_xf(P[oval])
        x0, y0 = np.floor(pts.min(0)).astype(int) - 40; x1, y1 = np.ceil(pts.max(0)).astype(int) + 40
        x0, y0 = max(0, x0), max(0, y0); x1, y1 = min(W, x1), min(H, y1)
        m = np.zeros((y1 - y0, x1 - x0), np.float32)
        cv2.fillPoly(m, [np.int32((pts - [x0, y0]) * 8)], 1.0, cv2.LINE_AA, shift=3)
        m = cv2.GaussianBlur(m, (0, 0), 18)
        k = (0.34 + 0.06 * math.sin((t - R3_T[0]) * 6)) * rq * m[..., None]
        reg = cv[y0:y1, x0:x1]
        cv[y0:y1, x0:x1] = reg * (1 - k) + (reg * np.array([1.25, 0.55, 0.45]) + RED * 0.25) * k
    # 右侧：标题 + 三列竖排
    co = 1 - eio(prog(t, TRI[0] - 0.05, TRI[0] + 0.25))
    if co <= 0:
        return
    hq = eio(prog(t, *HEAD_MV))
    if hq > 0:
        x = lerp(W / 2, HEAD_C[0], hq); y = lerp(500, HEAD_C[1], hq); sz = 150
        sk = lerp(1.0, 70 / 150, hq)
        lay, pad = text("反向限制", sz, tuple(float(c) for c in RED), SERIF_B, glow=0.25)
        place_c(cv, lay, x, y + (lay.h - 2 * pad) * 0.5 * sk * 0, sk, co if hq >= 1 else 1.0)
        if hq >= 1:
            draw_line(cv, [(HEAD_C[0] - 175, HEAD_C[1] + 58), (HEAD_C[0] + 175, HEAD_C[1] + 58)], 2, RED, 0.7 * co)
    dims = [1 - 0.45 * eo(prog(t, R2_T[0], R2_T[0] + 0.3)), 1 - 0.45 * eo(prog(t, R3_T[0], R3_T[0] + 0.3)), 1.0]
    for j, (s_, tt, x) in enumerate([("不五官扭曲", R1_T, 1830), ("下巴不成U字型", R2_T, 1712), ("面部不变红", R3_T, 1594)]):
        cols = [RED if ch == "不" else CREAM for ch in s_]
        chars_v(cv, s_, x, 182, 78, CREAM, tt, op=co * dims[j], cols=cols)


# ------------------------------------------------------------------ 伪人：三联竖条 + 抖动金线 + 暗浪
STRIP_W = 636


@functools.lru_cache(maxsize=4)
def strip_cam(k):
    if k == "qr":
        return face_cam("qr", 4.3, 7.0, STRIP_W, H, face_frac=0.60, dy=0.10)
    return face_cam("zm", 7.5, 8.6, STRIP_W, H, face_frac=0.60, dy=0.10)


def weiren_part(cv, t):
    _T[0] = t
    q = prog(t, *TRI)
    if q <= 0:
        return
    # 中间：他的脸往中间挪
    e = eio(q)
    shift = int(round((W / 2 - foot_xf_params()[1][0]) * e))
    if shift:
        cv[:] = np.roll(cv, shift, axis=1)
        cv[:, :shift] = cv[:, shift:shift + 1]
    # 两侧竖条：左边从上滑下，右边从下滑上
    for side, k, src in [(0, "qr", clamp(4.5 + (t - TRI[0]), 4.3, 7.0)), (1, "zm", clamp(7.6 + (t - TRI[0]) * 0.45, 7.5, 8.6))]:
        img = sharpen(strip_cam(k).img(clip(k, src)), 0.5)
        x0 = 0 if side == 0 else W - STRIP_W
        dy = (-H if side == 0 else H) * (1 - eo(prog(t, TRI[0] + 0.06 * side, TRI[1] + 0.06 * side)))
        y0 = int(round(dy))
        a, b = max(0, y0), min(H, y0 + H)
        if b > a:
            cv[a:b, x0:x0 + STRIP_W] = img[a - y0:b - y0]
    for xg in (STRIP_W, W - STRIP_W):                                       # 竖条间的暗缝
        cv[:, xg - 4:xg + 4] *= 0.15
    # 抖动金线横穿眼睛
    lq = eo(prog(t, TRI[1] - 0.05, TRI[1] + 0.35))
    if lq > 0:
        xs_ = np.linspace(0, W, 240)
        y = 300 + 6 * np.sin(xs_ / 23 + t * 31) + 4 * np.sin(xs_ / 7.3 - t * 47) * (0.5 + 0.5 * math.sin(t * 13))
        draw_line(cv, partial(np.stack([xs_, y], -1), lq), 2.5, AMBER, 0.9, glow=0.5)
    # 经典的 / 伪人
    if t >= T_WEIREN - 0.45:
        g = eo(prog(t, T_WEIREN - 0.3, T_WEIREN))
        yy = np.arange(H, dtype=np.float32)
        k = np.clip((yy - 520) / 300, 0, 1) * 0.55 * g
        cv[:, STRIP_W:W - STRIP_W] *= (1 - k)[:, None, None]
        put_text(cv, "经典的", W / 2 - 150, 600, 52, GREY_L, SANSB, op=eo(prog(t, 175.34, 175.60)))
        o, sk = stamp(t, T_WEIREN, 0.24, 0.25)
        put_text(cv, "伪人", W / 2, 668, 170, CREAM, SERIF_B, anchor="mt", op=o, s_=sk, glow=0.2)


def wave_part(cv, t):
    q = prog(t, *WAVE)
    if q <= 0:
        return cv
    base = lerp(H + 60, -90, eio(q))
    xs_ = np.arange(W, dtype=np.float32)
    yw = base + 22 * np.sin(xs_ / 150 + t * 3.0) + 10 * np.sin(xs_ / 61 - t * 5.0)
    yy = np.arange(H, dtype=np.float32)[:, None]
    m = np.clip(yy - yw[None, :] + 1, 0, 1)
    sea = stage_img(t) * 0.8
    cv = cv * (1 - m[..., None]) + sea * m[..., None]
    pts = np.stack([xs_[::8], yw[::8]], -1)
    draw_line(cv, pts, 3, AMBER, 0.9 * (1 - eio(prog(t, WAVE[1] - 0.1, WAVE[1] + 0.1))), glow=0.5)
    return cv


def scene_stage(cv, t):
    if not (ST_IN[0] <= t < T_ZHEXIE + 0.40):
        return cv
    so = eio(prog(t, *ST_IN))
    if t < PUSH[1] + 0.02:
        cv = cv * (1 - so) + stage_img(t) * so
    if t < 172.0 and t < PUSH[1] + 0.02:
        formula_part(cv, t)
    if t >= PUSH[0] + 0.10:                                                # 素材从剪影里透出来，剪影推满画面
        if t >= PUSH[1]:
            cv = kq_full(kq_src(t))
        else:
            fo = eio(prog(t, PUSH[0] + 0.10, PUSH[0] + 0.40))
            k = (sil_mask(t) * fo)[..., None]
            cv = cv * (1 - k) + kq_full(kq_src(t)) * k
        cv = np.ascontiguousarray(cv, np.float32)
    if FT_IN[0] - 0.4 <= t < TRI[1] + 0.1:
        rules_part(cv, t)
    weiren_part(cv, t)
    cv = wave_part(cv, t)
    return cv


# =================================================================== ⑧ 177.46–180.42 SKILL.md 纸张
PAPER_COL = np.array([236, 226, 192], np.float32) / 255
INK_D = np.array([30, 25, 20], np.float32) / 255
INK_G = np.array([92, 84, 72], np.float32) / 255
HL = np.array([242, 160, 52], np.float32) / 255
SK_IN = (T_ZHEXIE, T_ZHEXIE + 0.30)
SK_DOC = [("title", "专业演员级演技SKILL.md", None), ("step", "第 3 步：设计表演", None),
          ("item", "眼神 = 情绪 + 视线（必写）", T_SKILL), ("item", "嘴巴 = 情绪 + 微动作（必写）", T_SKILL + 0.22),
          ("item", "眉头、呼吸按需补充", None), ("item", "情绪分量：一丝 → 几分 → 完全", None),
          ("step", "反向限制", T_GUIDING), ("item", "不五官扭曲，下巴不成 U 字型，面部不变红", T_GUIDING + 0.25)]
SK_STYLE = {"title": (SERIF, 104, INK_D, 160), "step": (SERIF, 76, INK_D, 112), "item": (SANS, 60, INK_G, 88)}
SK_X, SK_Y = 170, 56


@functools.lru_cache(maxsize=1)
def paper_tex():
    rng = np.random.default_rng(7)
    lo = cv2.GaussianBlur(rng.standard_normal((H, W)).astype(np.float32), (0, 0), 45) * 9.0
    mid = cv2.GaussianBlur(rng.standard_normal((H, W)).astype(np.float32), (0, 0), 6) * 1.2
    fine = cv2.GaussianBlur(rng.standard_normal((H, W)).astype(np.float32), (0, 0), 0.8) * 0.5
    n = (lo + mid + fine) * 0.022
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    vig = 1 - 0.10 * (((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2)
    return np.clip(PAPER_COL[None, None, :] * (1 + n)[..., None] * vig[..., None], 0, 1).astype(np.float32)


def _ragged(w, h, seed, amp=4.0):
    rng = np.random.default_rng(seed)
    x = np.arange(w, dtype=np.float32)
    def edge(a):
        v = np.cumsum(rng.standard_normal(w)).astype(np.float32)
        v = cv2.GaussianBlur((v - v.mean()).reshape(1, -1), (0, 0), 6).ravel()
        return v / (np.abs(v).max() + 1e-6) * a
    top, bot = edge(amp), edge(amp)
    yy = np.arange(h, dtype=np.float32)[:, None]
    m = np.clip(yy - (top[None, :] + amp), 0, 1) * np.clip((h - amp + bot[None, :]) - yy, 0, 1)
    ends = np.clip(x / 10, 0, 1) * np.clip((w - x) / 10, 0, 1)
    tex = 0.86 + 0.14 * cv2.GaussianBlur(rng.random((h, w)).astype(np.float32), (0, 0), 1.2)
    return (m * ends[None, :] * tex).astype(np.float32)


@functools.lru_cache(maxsize=1)
def paper_doc():
    S = 2
    rows, y = [], SK_Y
    for kind, s_, th in SK_DOC:
        font, size, col, lh = SK_STYLE[kind]
        f = fnt(font, size * S)
        x = SK_X + (30 if kind == "item" else 0)
        txt = ("· " + s_) if kind == "item" else s_
        tw = int(f.getlength(txt) / S) + 8
        im = Image.new("L", ((tw + 20) * S, int(size * 1.5) * S), 0)
        ImageDraw.Draw(im).text((4 * S, int(size * 0.18) * S), txt, font=f, fill=255)
        a = np.asarray(im.resize((tw + 20, int(size * 1.5)), Image.LANCZOS), np.float32) / 255
        rng = np.random.default_rng(len(rows) + 3)
        a = a * (0.80 + 0.20 * cv2.GaussianBlur(rng.random(a.shape).astype(np.float32), (0, 0), 0.9))
        rows.append(dict(kind=kind, x=x, y=y, a=a, col=col, tw=tw, size=size, t=th))
        y += lh
    hls = []
    for k, r in enumerate(rows):
        if r["t"] is None:
            continue
        hh = int(r["size"] * 1.18)
        hls.append(dict(x=r["x"] - 14, y=r["y"] + int(r["size"] * 0.30), w=r["tw"] + 22, h=hh, t=r["t"], seed=31 + k,
                        m=_ragged(r["tw"] + 22, hh, 31 + k, 4.5)))
    t_ = rows[0]
    hls.append(dict(x=t_["x"] - 6, y=t_["y"] + int(t_["size"] * 1.22), w=t_["tw"] + 8, h=14, t=T_ZHEXIE + 0.35, seed=11,
                    m=_ragged(t_["tw"] + 8, 14, 11, 3.0)))
    return rows, hls


def paper_frame(t):
    cv = paper_tex().copy()
    rows, hls = paper_doc()
    for h_ in hls:
        q = eio(prog(t, h_["t"], h_["t"] + 0.30))
        if q <= 0:
            continue
        m = h_["m"].copy(); w = int(h_["w"] * q)
        m[:, w:] = 0
        y0, x0 = h_["y"], h_["x"]
        cv[y0:y0 + m.shape[0], x0:x0 + m.shape[1]] *= 1 - m[..., None] * (1 - HL) * 0.92
    for r in rows:
        a = r["a"]
        y0, x0 = r["y"], r["x"]
        hh, ww = a.shape
        cv[y0:y0 + hh, x0:x0 + ww] = cv[y0:y0 + hh, x0:x0 + ww] * (1 - a[..., None]) + r["col"] * a[..., None]
    z = 1 + 0.025 * eio(prog(t, SK_IN[0], T1))
    c = (SK_X, SK_Y)
    M = np.float32([[z, 0, c[0] * (1 - z)], [0, z, c[1] * (1 - z)]])
    return cv2.warpAffine(cv, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101)


def scene_paper(cv, t):
    qi = prog(t, *SK_IN)
    if qi <= 0:
        return cv
    pf = paper_frame(t)
    e = eo(qi)
    dy = H * (1 - e)
    v = H * ((1 - eo(min(1, qi + 0.02))) - (1 - e))
    blur = int(min(80, abs(v) * 1.6))
    if blur > 2:
        k = np.ones((blur, 1), np.float32) / blur
        pf = cv2.filter2D(pf, -1, k, borderType=cv2.BORDER_REPLICATE)
    out = cv
    y0 = int(round(dy))
    if y0 >= H:
        return out
    out[y0:] = pf[:H - y0]
    sh = np.exp(-np.arange(min(60, y0), dtype=np.float32) / 18)[::-1] * 0.45
    if len(sh):
        out[y0 - len(sh):y0] *= (1 - sh)[:, None, None]
    return out


# =================================================================== 主合成
def vo_time(o):
    """输出时间（从 0 起）→ 口播时间；黑屏区间返回 None。"""
    t = T0 + o
    if t < GAP_AT:
        return t
    if t < GAP_AT + GAP:
        return None
    return t - GAP


def frame_vo(t):
    cv = background(t).copy()
    scene_zm(cv, t)
    scene_cry(cv, t)
    scene_roulette(cv, t)
    scene_mouth(cv, t)
    cv = scene_stage(cv, t)
    cv = scene_paper(cv, t)
    return (np.clip(cv, 0, 1) * 255 + 0.5).astype(np.uint8)


def frame_out(o):
    t = vo_time(o)
    if t is None:
        return np.zeros((H, W, 3), np.uint8)
    if T_ZB_END <= t < GAP_AT:                                        # “嘴巴！”念完到插入点之间：直接黑
        return np.zeros((H, W, 3), np.uint8)
    return frame_vo(t)


def render_range(a, b, out):
    enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                            "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "15",
                            "-pix_fmt", "yuv420p", "-r", str(FPS), out], stdin=subprocess.PIPE)
    for k in range(a, b):
        enc.stdin.write(frame_out(k / FPS).tobytes())
    enc.stdin.close(); enc.wait()


def make_wav():
    """口播 T0–T1，在 GAP_AT 插入 GAP 秒静音。"""
    sr = 44100
    vo = os.path.join(ROOT, "我的部分音频.wav")
    a = np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{T0}", "-t", f"{T1 - T0}", "-i", vo,
                                      "-f", "f32le", "-ac", "2", "-ar", str(sr), "-"], capture_output=True, check=True).stdout,
                      np.float32).reshape(-1, 2).copy()
    k = int(round((GAP_AT - T0) * sr)); n = int(0.008 * sr)
    a[k - n:k] *= np.linspace(1, 0, n, dtype=np.float32)[:, None]
    a[k:k + n] *= np.linspace(0, 1, n, dtype=np.float32)[:, None]
    out = np.vstack([a[:k], np.zeros((int(round(GAP * sr)), 2), np.float32), a[k:]])
    path = os.path.join(SEG, "检查", "口播_插5秒黑屏.wav")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ac", "2", "-ar", str(sr), "-i", "-", "-c:a", "pcm_s16le", path],
                   input=out.tobytes(), check=True)
    return path


def main():
    chk = os.path.join(SEG, "检查"); os.makedirs(chk, exist_ok=True)
    name = "第1版"
    if "--still" in sys.argv:
        for v in sys.argv[sys.argv.index("--still") + 1:]:
            t = float(v)
            Image.fromarray(frame_vo(t)).save(os.path.join(chk, f"still_{t:06.2f}.png"))
        return
    if "--chunk" in sys.argv:
        i, n = int(sys.argv[-2]), int(sys.argv[-1])
        render_range(NFR * i // n, NFR * (i + 1) // n, os.path.join(chk, f"chunk_{i}.mp4"))
        return
    n = 4
    procs = [subprocess.Popen([sys.executable, __file__, "--chunk", str(i), str(n)], stderr=subprocess.DEVNULL)
             for i in range(n)]
    for p in procs:
        p.wait()
    lst = os.path.join(chk, "chunks.txt")
    open(lst, "w").write("".join(f"file 'chunk_{i}.mp4'\n" for i in range(n)))
    out = os.path.join(SEG, f"{name}.mp4")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", out], check=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", out, "-i", make_wav(), "-map", "0:v", "-map", "1:a", "-c:v", "copy",
                    "-c:a", "aac", "-b:a", "192k", "-shortest", os.path.join(SEG, f"{name}_口播预览.mp4")], check=True)
    print("done", out)


if __name__ == "__main__":
    main()
