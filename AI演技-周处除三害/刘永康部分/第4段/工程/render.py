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
SERIF_B = "/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc"
NAVY = np.array([0.036, 0.040, 0.056], np.float32)
T0, T1 = 131.90, 180.42
GAP_AT, GAP = 156.42, 5.0                      # “答案是嘴巴！”之后留 5 秒黑屏
NFR = int(round((T1 - T0 + GAP) * FPS))

def draw_line(cv, pts, width=4, color=AMBER, op=1.0, glow=0.0):
    """r1.draw_line 的稳定版：图层左上角取整后再算线的坐标，保留亚像素位置（原版会丢掉 0–1 像素，线逐帧抖）。"""
    pts = np.array(pts, np.float32)
    if len(pts) < 2 or op <= 0.003:
        return
    pad = int(width * 3 + 20 + glow * 30)
    x0, y0 = np.floor(pts.min(0) - pad); x1, y1 = pts.max(0) + pad
    w, h = int(x1 - x0) + 1, int(y1 - y0) + 1
    if w <= 1 or h <= 1 or w * h > 4e7:
        return
    q = 4
    m = np.zeros((h, w), np.uint8)
    p = np.round((pts - [x0, y0]) * (1 << q)).astype(np.int32)
    cv2.polylines(m, [p], False, 255, max(1, int(round(width))), cv2.LINE_AA, shift=q)
    a = m.astype(np.float32) / 255
    A = a.copy(); P = a[..., None] * np.asarray(color, np.float32)
    if glow > 0:
        g = cv2.GaussianBlur(a, (0, 0), width * 2.5 + 4) * glow
        P = P + np.asarray(color, np.float32) * g[..., None] * (1 - A)[..., None]; A = A + g * (1 - A)
    place(cv, L(P.astype(np.float32), A.astype(np.float32)), int(x0), int(y0), op=op)


def smooth_pts(pts, n=6):
    """五官折线 → Catmull-Rom 平滑曲线。"""
    P = np.asarray(pts, np.float32)
    P = np.vstack([P[:1], P, P[-1:]])
    out = []
    for i in range(1, len(P) - 2):
        p0, p1, p2, p3 = P[i - 1], P[i], P[i + 1], P[i + 2]
        for u in np.linspace(0, 1, n, endpoint=False):
            u2, u3 = u * u, u * u * u
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * u + (2 * p0 - 5 * p1 + 4 * p2 - p3) * u2 + (-p0 + 3 * p1 - 3 * p2 + p3) * u3))
    out.append(P[-2])
    return np.array(out, np.float32)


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


# =================================================================== ②③④⑤ 135.9–164.5 素材段（上一期的素材表现：铺满 + 压暗一侧 + 琥珀细线 + 衬线字）
LIP_OUT = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146, 61]
LIP_IN_UP = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308]
LIP_IN_LO = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308]
LIP_LOW = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291]
EYE_L_IDX = [33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7, 33]   # 画面左边那只眼
EYE_R_IDX = [263, 466, 388, 387, 386, 385, 384, 398, 362, 382, 381, 380, 374, 373, 390, 249, 263]


def fcam(k, cx, cy, s):
    iw, ih = T4.CLIPS[k][2], T4.CLIPS[k][3]
    s = max(s, W / iw, H / ih)
    hw, hh = W / (2 * s), H / (2 * s)
    return Cam(clamp(cx, hw, iw - hw), clamp(cy, hh, ih - hh), s, W, H)


@functools.lru_cache(maxsize=8)
def side_shade(side, x0, x1, kmax):
    """一侧压暗的系数（0..kmax）：side='L' 从左边压到 x1 渐无；'R' 从 x0 往右越来越暗。"""
    xx = np.arange(W, dtype=np.float32)
    if side == "L":
        k = np.clip((x1 - xx) / (x1 - x0), 0, 1) ** 1.2 * kmax
    else:
        k = np.clip((xx - x0) / (x1 - x0), 0, 1) ** 1.2 * kmax
    return k[None, :, None]


def shade(img, side, x0, x1, kmax, q=1.0):
    if q <= 0:
        return img
    k = side_shade(side, x0, x1, kmax) * q
    return img * (1 - k) + NAVY * k


def full(cv, img, op):
    if op >= 1:
        cv[:] = img
    elif op > 0:
        cv[:] = cv * (1 - op) + img * op


def bez(p0, p1, p2, n=40):
    u = np.linspace(0, 1, n)[:, None]
    p0, p1, p2 = (np.asarray(p, np.float32) for p in (p0, p1, p2))
    return (1 - u) ** 2 * p0 + 2 * (1 - u) * u * p1 + u ** 2 * p2


def path_len(pts):
    pts = np.asarray(pts, np.float32)
    return np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])


def path_at(pts, d):
    pts = np.asarray(pts, np.float32)
    cl = path_len(pts)
    d = clamp(d, 0, cl[-1])
    i = int(np.clip(np.searchsorted(cl, d) - 1, 0, len(pts) - 2))
    u = (d - cl[i]) / max(cl[i + 1] - cl[i], 1e-6)
    return pts[i] * (1 - u) + pts[i + 1] * u


def path_cut(pts, d0, d1):
    """路径上 d0..d1 这一段。"""
    pts = np.asarray(pts, np.float32)
    cl = path_len(pts)
    out = [path_at(pts, d0)]
    for j in range(len(pts)):
        if d0 < cl[j] < d1:
            out.append(pts[j])
    out.append(path_at(pts, d1))
    return np.array(out)


def flow(cv, pts, phase, op, col=AMBER, w=2.5, dash=0.22, glow=0.3):
    """沿曲线流动的一段段细线（气流）。phase 增大 → 往终点流。越靠近终点越淡。"""
    pts = np.asarray(pts, np.float32)
    n = len(pts)
    for j in range(n - 1):
        u = j / (n - 1)
        v = (u - phase) % 0.5
        if v < dash * 0.5:
            a = math.sin(math.pi * u) ** 0.7 * (1 - u * 0.4)
            draw_line(cv, [pts[j], pts[j + 1]], w, col, op=op * a, glow=glow)


def chars_col(cv, s, x, y0, size, col, t0, step, op=1.0, font=SERIF_B, glow=0.0, gapf=1.06):
    """竖排逐字出：第 i 个字在 t0 + i*step 出。返回列底 y。"""
    chars_v(cv, s, x, y0, size, col, [t0 + i * step for i in range(len(s))], op=op, font=font, glow=glow, gapf=gapf)
    n = sum(1 for i in range(len(s)) if _T[0] >= t0 + i * step)                 # 已经出来的字（引号跟着走）
    return y0 + max(n, 1) * size * gapf


def quote_marks(cv, x, y0, y1, w, q, op):
    """竖排提示词外的一对直角引号：右上 ┐、左下 └。"""
    if q <= 0:
        return
    a = 30 * eo(q)
    x0, x1 = x - w / 2 - 14, x + w / 2 + 14
    draw_line(cv, [(x1 - a, y0 - 14), (x1, y0 - 14), (x1, y0 - 14 + a)], 3, AMBER, op=op * q)
    draw_line(cv, [(x0, y1 + 6 - a), (x0, y1 + 6), (x0 + a, y1 + 6)], 3, AMBER, op=op * q)


# ------------------------------------------------------------------ ② 哭的程度：泪滴落地 → 三级台阶
STEP_X = [90, 230, 400, 570, 740]
STEP_Y = [820, 700, 540, 380]
LVL_NAME = ["哽咽", "回想着落泪", "伤心大哭"]
LVL_T = [T_GY, T_HX, T_DK]
TEAR_X = 960
STAIR = np.array([(90, 820), (230, 820), (230, 700), (400, 700), (400, 540), (570, 540), (570, 380), (740, 380)], np.float32)
STAIR_CL = path_len(STAIR)
TREAD_D = [STAIR_CL[2] + 85, STAIR_CL[4] + 85, STAIR_CL[6] + 85]       # 三级台阶中点（沿路径的长度）
CEIL_Y = 625


def cry_clip(t):
    if t < T_HX:
        return "gy", 1.0 + (t - T_GY), T_GY
    if t < T_DK:
        return "yt", 2.0 + (t - T_HX), T_HX
    if t < T_KONGZHI:
        return "dk", 0.40 + (t - T_DK), T_DK
    return "gy", min(3.10, 0.6 + (t - T_KONGZHI)), T_KONGZHI


def cry_cam(t, k, t_in):
    cx, cy, fh = face_box(k, *{"gy": (0, 3.1), "yt": (1.8, 3.8), "dk": (0.3, 2.5)}[k])
    s = 1.02 + 0.05 * eo(prog(t, t_in, t_in + 1.6))
    c = fcam(k, 0, cy, s)                                   # cx 取最小：人物尽量靠右，左边留给台阶
    zq = eio(prog(t, T_WBQ - 0.06, T_WBQ + 0.40))           # 微表情：推近到眼睛和嘴之间
    if zq > 0:
        P = T4.at(k, clamp(t - t_in + 0.6, 0, 3.1))
        m = (P[[33, 263, 61, 291]].mean(0))
        c = fcam(k, lerp(c.cx, m[0] - 120, zq), lerp(c.cy, m[1], zq), lerp(c.s, 1.75, zq))
    return c


def marker_d(t):
    """台阶上的光点（沿路径的长度）。"""
    pts = [(T_GY, TREAD_D[0]), (T_HX, TREAD_D[1]), (T_DK, TREAD_D[2]), (T_KONGZHI, TREAD_D[0])]
    d = TREAD_D[0]
    for i, (tt, dd) in enumerate(pts):
        if t >= tt:
            prev = pts[i - 1][1] if i > 0 else TREAD_D[0]
            d = lerp(prev, dd, eio(prog(t, tt, tt + (0.45 if i == 3 else 0.30))))
    return d


def stairs(cv, t, op):
    # 泪滴：“哭”出现，落地，摔成一条线
    q0 = prog(t, T_KU - 0.04, T_KU + 0.22)
    land = T_KU + 0.62
    if q0 > 0 and t < land + 0.05:
        g = clamp((t - T_KU - 0.12) / (land - T_KU - 0.12))
        y = lerp(200, STEP_Y[0] - 70, g * g)
        r = 40 * eback(q0, 1.6)
        th = np.linspace(0, 2 * math.pi, 48)
        st = 1 + 0.25 * g * g
        pts = np.stack([TEAR_X + r * np.sin(th) * np.sin(th / 2) ** 0.9 * 1.1 / st ** 0.5, y + r * 1.75 * st * -np.cos(th)], -1)
        draw_line(cv, list(map(tuple, pts)), 3.5, AMBER, op=op, glow=0.45)
    sp = eo(prog(t, land, land + 0.40))                       # 落地摔开成底线
    if sp > 0:
        a = lerp(TEAR_X, STEP_X[0], sp)
        b = lerp(TEAR_X + 60 * sp, STEP_X[1], eio(prog(t, T_CHENGDU - 0.1, T_CHENGDU + 0.45)))
        base_hi = 1 - eo(prog(t, T_CHENGDU, T_CHENGDU + 0.3))
        draw_line(cv, [(a, STEP_Y[0]), (b, STEP_Y[0])], 3.5, AMBER, op=op * (0.55 + 0.45 * base_hi), glow=0.3)
        rq = prog(t, land, land + 0.5)                         # 一圈小水波
        if 0 < rq < 1:
            for k_ in (1, 2):
                rr = 55 * k_ * eo(rq)
                draw_line(cv, list(map(tuple, bez((TEAR_X - rr, STEP_Y[0]), (TEAR_X, STEP_Y[0] - 22 * (1 - rq)), (TEAR_X + rr, STEP_Y[0]), 16))),
                          2, AMBER, op=op * (1 - rq) * 0.8)
    # 台阶长出来
    dq = eio(prog(t, T_CHENGDU, T_CHENGDU + 0.65))
    if dq <= 0:
        return
    dmax = STAIR_CL[1] + (STAIR_CL[-1] - STAIR_CL[1]) * dq
    has_m = t >= T_GY - 0.02
    md = marker_d(t) if has_m else 0.0
    ceil_q = eio(prog(t, T_KONGZHI, T_KONGZHI + 0.45))
    # 暗的整条 + 亮的到光点为止
    draw_line(cv, list(map(tuple, path_cut(STAIR, 0, dmax))), 3, CREAM, op=op * 0.38)
    if has_m:
        mq = eo(prog(t, T_GY - 0.02, T_GY + 0.25))
        draw_line(cv, list(map(tuple, path_cut(STAIR, 0, min(md, dmax)))), 4.5, AMBER, op=op * mq, glow=0.45)
        p = path_at(STAIR, md)
        dot(cv, p[0], p[1] - 0.5, 9 + 3 * math.sin(t * 9), AMBER, op * mq)
        dot(cv, p[0], p[1] - 0.5, 4, CREAM, op * mq)
    # 台阶下面的字
    cur = int(np.argmin([abs(md - d) for d in TREAD_D])) if has_m else -1
    for i, name in enumerate(LVL_NAME):
        lq = eo(prog(t, T_CHENGDU + 0.15 + 0.16 * i, T_CHENGDU + 0.45 + 0.16 * i))
        if lq <= 0:
            continue
        x = STEP_X[i + 1] + 14; y = STEP_Y[i + 1] + 16
        lit = has_m and i == cur and abs(md - TREAD_D[i]) < 20
        dimc = 1 - 0.55 * ceil_q * (i > 0)
        o, k_ = stamp(t, LVL_T[i], 0.20, 0.18) if lit else (1.0, 1.0)
        put_text(cv, name, x, y, 58 if lit else 52, AMBER if lit else GREY_L, SERIF_B, op=op * lq * dimc * (o if lit else 1),
                 s_=k_, glow=0.3 if lit else 0)
    # 控制住：一条虚线从上面压下来，压在第一级上面
    if ceil_q > 0:
        y = lerp(STEP_Y[3] - 60, CEIL_Y, ceil_q)
        dashed(cv, (STEP_X[0] - 10, y), (STEP_X[4] + 20, y), 1.0, AMBER, 3, op=op * ceil_q, glow=0.25, phase=t * 0.6)
        aq = eo(prog(t, T_FUDU - 0.04, T_FUDU + 0.35))            # 幅度：底线到虚线之间一根双箭头
        if aq > 0:
            x = 160; y0, y1 = STEP_Y[0] - 6, CEIL_Y + 6
            ym = (y0 + y1) / 2; hl = (y0 - y1) / 2 * aq
            draw_line(cv, [(x, ym - hl), (x, ym + hl)], 3, AMBER, op=op * aq)
            for yy, sg in ((ym - hl, 1), (ym + hl, -1)):
                draw_line(cv, [(x - 10, yy + 14 * sg), (x, yy), (x + 10, yy + 14 * sg)], 3, AMBER, op=op * aq)
            o, k_ = stamp(t, T_FUDU, 0.22, 0.22)
            put_text(cv, "控制幅度", STEP_X[0], CEIL_Y - 84, 64, AMBER, SERIF_B, op=op * o, s_=k_, glow=0.3)


def cry_part(cv, t):
    """135.9–144.5：泪滴 → 台阶；哽咽/回想着落泪/伤心大哭 素材铺满，人物在右；控制幅度；微表情。"""
    op_st = 1 - eio(prog(t, T_WBQ - 0.20, T_WBQ + 0.10))
    if t >= T_GY - 0.06:
        k, s, t_in = cry_clip(t)
        cam = cry_cam(t, k, t_in)
        img = sharpen(cam.img(clip(k, s)), 0.25)
        for tt in (T_HX, T_DK, T_KONGZHI):                              # 换片：0.14 秒叠化
            q = prog(t, tt, tt + 0.14)
            if t >= tt and q < 1:
                k0, s0, ti0 = cry_clip(tt - 1e-3)
                img = cry_cam(tt - 1e-3, k0, ti0).img(clip_still(k0, round(s0, 2))) * (1 - q) + img * q
        zq = eio(prog(t, T_WBQ - 0.06, T_WBQ + 0.40))
        img = shade(img, "L", 0, 1080, 0.93, 1 - 0.45 * zq)
        fo = eo(prog(t, T_GY - 0.06, T_GY + 0.22))
        full(cv, img, fo * (1 - eio(prog(t, T_HAINENG - 0.02, T_HAINENG + 0.22))))
        # 微表情：细线描出嘴唇和眼睛，左边大字
        if zq > 0 and t < T_HAINENG + 0.2:
            oq = 1 - eio(prog(t, T_HAINENG - 0.10, T_HAINENG + 0.15))
            P = cam.pt(T4.at(k, s))
            dq = eio(prog(t, T_WBQ + 0.10, T_WBQ + 0.50))
            for idx in (LIP_OUT, EYE_L_IDX, EYE_R_IDX):
                draw_line(cv, list(map(tuple, partial(smooth_pts(P[idx]), dq))), 3, AMBER, op=oq * 0.9, glow=0.35)
            o, k_ = stamp(t, T_WBQ + 0.05, 0.22, 0.25)
            put_text(cv, "微表情", 110, 330, 140, AMBER, SERIF, op=o * oq, s_=k_, glow=0.35)
    if op_st > 0:
        stairs(cv, t, op_st)
    # 开场：右边竖排“写哭”，“程度”
    if t < T_GY + 0.3:
        _T[0] = t
        o = 1 - eio(prog(t, T_GY - 0.12, T_GY + 0.15))
        chars_v(cv, "写哭", 1420, 180, 150, CREAM, [136.20, T_KU], op=o, font=SERIF)
        chars_v(cv, "程度", 1230, 340, 150, AMBER, [T_CHENGDU, T_CHENGDU + 0.24], op=o, font=SERIF, glow=0.3)


# ------------------------------------------------------------------ ③ 复合情绪：三根细线从字牵到眼睛
CX_LAB = [("几分不可置信", T_JIFEN, CREAM), ("少许期待", T_SHAOXU, CREAM), ("最终伤心落泪", T_ZUIZHONG, AMBER)]
CX_Y = [330, 450, 570]


def fh_src(t):
    return clamp(t - FH_IN, 0, 4.0)


def fh_img(src):
    return clip("fh", src) if src < 3.99 else clip_still("fh", 4.0)


def fh_cam(t):
    """复合情绪 → 眼神戏推近 → 嘴巴。"""
    s = lerp(1.50, 1.58, eio(prog(t, T_HAINENG, T_DAN)))
    cx, cy = 640.0, 360.0
    q = eio(prog(t, T_DAN, T_DAN + 0.65))
    s = lerp(s, 2.55, q); cx = lerp(cx, 690.0, q); cy = lerp(cy, 340.0, q)
    zq = eio(prog(t, T_ZUIBA, T_ZUIBA + 0.40))
    if zq > 0:
        s = lerp(s, 3.6, zq); cx = lerp(cx, 650.0, zq); cy = lerp(cy, 420.0, zq)
    return fcam("fh", cx, cy, s)


def eye_pt(P):
    return P[[33, 133, 159, 145]].mean(0)


def fuhe_part(cv, t):
    """144.4–150.0：复合情绪。"""
    op = eo(prog(t, T_HAINENG - 0.02, T_HAINENG + 0.22))
    src = fh_src(t)
    cam = fh_cam(t)
    img = sharpen(cam.img(fh_img(src)), 0.25)
    img = shade(img, "L", 0, 1000, 0.93)
    full(cv, img, op)
    if t >= T_DAN + 0.25:
        return cam, src
    o_all = 1 - eio(prog(t, T_DAN - 0.10, T_DAN + 0.20))
    P = cam.pt(T4.at("fh", src))
    E = eye_pt(P)
    fr = eio(prog(t, T_FUHE, T_FUHE + 0.50))
    if fr > 0:
        text_wipe(cv, "复合情绪", 110, 120, 104, CREAM, fr, SERIF, op=o_all)
        hl = eo(prog(t, T_FUHE + 0.25, T_FUHE + 0.65))
        draw_line(cv, [(112, 262), (112 + 420 * hl, 262)], 3, AMBER, op=o_all * 0.9)
    for i, (s_, tt, col) in enumerate(CX_LAB):
        q = eio(prog(t, tt, tt + 0.40))
        if q <= 0:
            continue
        later = [CX_LAB[j][1] for j in range(i + 1, 3)]
        dim = 1 - 0.40 * (eo(prog(t, later[0], later[0] + 0.3)) if later else 0)
        size = 64 if col is AMBER else 56
        text_wipe(cv, s_, 110, CX_Y[i], size, col, q, SERIF_B, op=o_all * dim)
        x0 = 110 + _w(s_, size, SERIF_B) + 22; y0 = CX_Y[i] + size * 0.62
        lq = eio(prog(t, tt + 0.18, tt + 0.62))
        if lq > 0:
            ctrl = ((x0 + E[0]) / 2, y0)
            pts = bez((x0, y0), ctrl, (E[0] - 18, E[1]), 36)
            draw_line(cv, list(map(tuple, partial(pts, lq))), 2.5, AMBER if col is AMBER else CREAM, op=o_all * dim * 0.9,
                      glow=0.3 if col is AMBER else 0.1)
            dot(cv, x0, y0, 5, AMBER, o_all * dim)
    # 三根线汇在眼睛上：一圈小光
    if t >= T_JIFEN + 0.6:
        ring = eo(prog(t, T_JIFEN + 0.6, T_JIFEN + 0.9))
        pulse = 1 + 0.25 * math.exp(-max(0, t - T_ZUIZHONG - 0.6) * 5) * (t > T_ZUIZHONG + 0.6)
        r = 30 * pulse
        th = np.linspace(0, 2 * math.pi, 40)
        draw_line(cv, list(map(tuple, np.stack([E[0] + r * np.cos(th), E[1] + r * 0.62 * np.sin(th)], -1))), 2.5, AMBER,
                  op=o_all * ring * 0.9, glow=0.4)
    return cam, src


# ------------------------------------------------------------------ ④ 光有眼神戏够了吗 → 五官从上往下数 → 嘴巴！
FACE_ROWS = [("眉毛", [105, 66, 107, 55, 65, 52], 152.56), ("眼睛", [33, 133, 159, 145], 153.10),
             ("鼻子", [4, 5, 195], 153.66), ("嘴巴", [61, 291, 13, 14, 0, 17], T_ZUIBA)]
ROW_LX = 120


def scan_y(t, ys):
    """扫描线的 y：眉 → 眼 → 鼻，然后在鼻和嘴之间磨蹭，最后落到嘴上。"""
    if t < FACE_ROWS[1][2]:
        return lerp(ys[0] - 60, ys[0], eo(prog(t, FACE_ROWS[0][2] - 0.25, FACE_ROWS[0][2])))
    if t < FACE_ROWS[2][2]:
        return lerp(ys[0], ys[1], eio(prog(t, FACE_ROWS[1][2] - 0.22, FACE_ROWS[1][2])))
    if t < T_ZUIBA - 0.30:
        y = lerp(ys[1], ys[2], eio(prog(t, FACE_ROWS[2][2] - 0.22, FACE_ROWS[2][2])))
        # 往下磨蹭：越来越慢
        u = prog(t, FACE_ROWS[2][2] + 0.2, T_ZUIBA - 0.30)
        return y + (ys[3] - ys[2]) * 0.55 * (1 - (1 - u) ** 2.2)
    return lerp(ys[2] + (ys[3] - ys[2]) * 0.55, ys[3], eback(prog(t, T_ZUIBA - 0.30, T_ZUIBA), 1.4))


def eyes_part(cv, t, cam, src):
    if t < T_DAN or t >= T_ZB_END:
        return
    P = cam.pt(T4.at("fh", src))
    E = eye_pt(P)
    # 眼神戏：一道光从左边射进眼睛
    bq = eio(prog(t, T_YSX - 0.05, T_YSX + 0.35))
    bo = 1 - eio(prog(t, T_WUGUAN - 0.10, T_WUGUAN + 0.25))
    if bq > 0 and bo > 0:
        x1 = lerp(0, E[0] - 16, bq)
        for w_, a_ in ((10, 0.18), (4, 0.55), (2, 1.0)):
            draw_line(cv, [(0, E[1]), (x1, E[1])], w_, AMBER if w_ > 2 else CREAM, op=bo * a_, glow=0.5 if w_ == 10 else 0.2)
        if bq >= 1:
            dot(cv, E[0], E[1], 10 + 2 * math.sin(t * 10), AMBER, bo * 0.85)
        fr = eio(prog(t, T_YSX, T_YSX + 0.40))
        text_wipe(cv, "眼神戏", ROW_LX, E[1] - 120, 72, CREAM, fr, SERIF_B, op=bo)
        o, k_ = stamp(t, T_GOU, 0.24, 0.22)
        if o > 0:
            put_text(cv, "够了吗？", ROW_LX, E[1] + 44, 120, CREAM, SERIF, op=o * bo, s_=k_)
    # 五官从上往下数
    if t >= FACE_ROWS[0][2] - 0.3:
        ys = [float(P[idx][:, 1].mean()) for _, idx, _ in FACE_ROWS]
        sy = scan_y(t, ys)
        landed = t >= T_ZUIBA
        so = eo(prog(t, FACE_ROWS[0][2] - 0.3, FACE_ROWS[0][2])) * (1 - eio(prog(t, T_ZUIBA + 0.05, T_ZUIBA + 0.35)))
        if so > 0:
            draw_line(cv, [(ROW_LX + 150, sy), (W - 60, sy)], 2, AMBER, op=so * 0.55, glow=0.25)
        for i, (name, idx, tt) in enumerate(FACE_ROWS):
            q = eo(prog(t, tt - 0.05, tt + 0.25))
            if q <= 0:
                continue
            fp = P[idx].mean(0)
            y = ys[i]
            mouth = name == "嘴巴"
            if mouth:
                o, k_ = stamp(t, T_ZUIBA, 0.22, 0.35)
                put_text(cv, "嘴巴！", ROW_LX, y - 92, 150, AMBER, SERIF, op=o, s_=k_, glow=0.45)
                lq = eio(prog(t, T_ZUIBA + 0.05, T_ZUIBA + 0.40))
                draw_line(cv, list(map(tuple, partial(smooth_pts(P[LIP_OUT]), lq))), 4, AMBER, op=0.95, glow=0.5)
                continue
            fade = 1 - 0.55 * eo(prog(t, tt + 0.35, tt + 0.6))
            fade *= 1 - eio(prog(t, T_ZUIBA, T_ZUIBA + 0.3))
            col = AMBER if t < tt + 0.45 else GREY_L
            put_text(cv, name, ROW_LX, y - 34, 60, col, SERIF_B, op=q * fade)
            lx0 = ROW_LX + 140
            lx1 = lerp(lx0, fp[0] - 26, eio(prog(t, tt, tt + 0.30)))
            draw_line(cv, [(lx0, y), (lx1, y)], 2, col, op=q * fade * 0.8)
            dot(cv, lx1, y, 5, col, q * fade)


def scene_cry(cv, t):
    if t < 135.70 or t >= T_ZB_END:
        return
    if t < T_HAINENG + 0.25:
        cry_part(cv, t)
    if t >= T_HAINENG - 0.05:
        cam, src = fuhe_part(cv, t)
        eyes_part(cv, t, cam, src)


def scene_roulette(cv, t):
    return                                                  # 合进 scene_cry 的 eyes_part 了


# ------------------------------------------------------------------ ⑤ 156.4–164.5 嘴巴的微动作：嘴部特写铺满 + 右侧竖排提示词
MC_X, MC_Y = 760, 560                                       # 嘴在画面上的位置
COL_A, COL_B, COL_C = 1800, 1640, 1500
T_SHX = 156.62                                              # “伤心”
T_JX1, T_JX2 = 157.72, 161.22                              # “就写”


def mouth_cam(k, s, t, t_in, s0, s1):
    P = T4.at(k, s)
    m = P[[61, 291, 13, 14]].mean(0)
    sc = lerp(s0, s1, eo(prog(t, t_in, t_in + 2.5)))
    return fcam(k, m[0] + (W / 2 - MC_X) / sc, m[1] + (H / 2 - MC_Y) / sc, sc)


def scene_mouth(cv, t):
    if not (GAP_AT <= t < T_JIA + 0.10):
        return
    q_in = eo(prog(t, GAP_AT, GAP_AT + 0.40))
    q_out = eio(prog(t, T_JIA - 0.40, T_JIA - 0.16))                 # 赶在金色圆盘长出来之前退干净
    A = t < 159.90
    if A:
        k, s = "gy", min(3.10, max(0.0, (t - GAP_AT) * 0.55))
        cam = mouth_cam(k, 1.6, t, GAP_AT, 1.80, 1.95)
    else:
        k, s = "fh", min(4.0, 1.2 * (t - 159.90) / 3.0) if t < 162.90 else min(4.0, 1.2 + (t - 162.90))
        cam = mouth_cam(k, 1.0, t, 159.90, 2.90, 3.10)
    img = sharpen(cam.img(clip(k, s)), 0.35)
    qs = prog(t, 159.90, 160.12)
    if not A and qs < 1:                                              # 换片叠化（含第一帧，免得闪一下）
        s0 = round(min(3.1, (159.90 - GAP_AT) * 0.55), 2)
        p0 = mouth_cam("gy", 1.6, 159.899, GAP_AT, 1.80, 1.95).img(clip_still("gy", s0))
        img = shade(p0, "R", 1150, 1560, 0.88) * (1 - qs) + shade(img, "R", 1150, 1560, 0.88) * qs
    else:
        img = shade(img, "R", 1150, 1560, 0.88)
    op = q_in * (1 - q_out)
    full(cv, img, op)
    P = cam.pt(T4.at(k, s))
    _T[0] = t
    if A:
        oa = op * (1 - eio(prog(t, 159.70, 159.95)))
        # 抿嘴：唇缝一道金线
        lq = eio(prog(t, T_MCQ - 0.05, T_MCQ + 0.50))
        if lq > 0:
            draw_line(cv, list(map(tuple, partial(smooth_pts(P[LIP_IN_UP]), lq))), 4, AMBER, op=oa, glow=0.45)
            draw_line(cv, list(map(tuple, partial(smooth_pts(P[LIP_OUT]), lq))), 2, CREAM, op=oa * 0.45)
        chars_col(cv, "伤心", COL_A, 140, 52, GREY_L, T_SHX, 0.12, op=oa, font=SANSB)
        for i, ch in enumerate("抿嘴"):
            o, k_ = stamp(t, T_MIN + 0.10 * i, 0.20, 0.25)
            if o > 0:
                put_text(cv, ch, COL_A, 262 + i * 148, 140, AMBER, SERIF, anchor="mt", op=o * oa, s_=k_, glow=0.35)
        chars_col(cv, "就写", COL_B, 128, 52, GREY_L, T_JX1, 0.12, op=oa, font=SANSB)
        yb = chars_col(cv, "嘴唇轻轻抿住", COL_B, 290, 80, CREAM, T_MCQ, 0.22, op=oa, font=SERIF_B)
        quote_marks(cv, COL_B, 290, yb, 80, prog(t, T_MCQ, T_MCQ + 0.6), oa)
    else:
        ob = op
        # 倒吸一口气：几缕气流吸进嘴里
        fq = eo(prog(t, T_DXY - 0.25, T_DXY + 0.15)) * (1 - eio(prog(t, T_ZC2 + 0.3, T_ZC2 + 0.9)))
        if fq > 0:
            mc = P[[13, 14]].mean(0)
            tip = (P[61][0] + 6, (P[13][1] + P[14][1]) / 2)              # 画面左边那个嘴角
            for j, (y0, bend) in enumerate(((-210, -150), (-40, -20), (150, 120))):
                p0 = (70, mc[1] + y0); p2 = tip
                pts = bez(p0, ((p0[0] + p2[0]) / 2, mc[1] + bend), p2, 60)
                col = CREAM if j == 1 else AMBER
                draw_line(cv, list(map(tuple, pts)), 1.6, col, op=ob * fq * 0.30)
                flow(cv, pts, (t - T_DXY) * 0.85 + j * 0.19, ob * fq, col, 3.5, dash=0.30, glow=0.45)
        # 微微张开 → 下唇轻颤
        lq = eio(prog(t, T_WWZK - 0.05, T_WWZK + 0.45))
        if lq > 0:
            draw_line(cv, list(map(tuple, partial(smooth_pts(P[LIP_OUT]), lq))), 2, CREAM, op=ob * 0.55)
        tq = eo(prog(t, T_XCQC - 0.05, T_XCQC + 0.25))
        if tq > 0:
            jit = np.array([0, 3.5 * math.sin(t * 2 * math.pi * 9)], np.float32)
            draw_line(cv, list(map(tuple, partial(smooth_pts(P[LIP_LOW]) + jit, tq))), 5, AMBER, op=ob, glow=0.55)
        chars_col(cv, "倒吸一口气", COL_A, 140, 110, AMBER, 160.18, 0.15, op=ob, font=SERIF, glow=0.3)
        chars_col(cv, "就写", COL_B, 128, 52, GREY_L, T_JX2, 0.12, op=ob, font=SANSB)
        yb = chars_col(cv, "嘴唇无声地微微张开", COL_B, 276, 64, CREAM, T_ZC2, 0.18, op=ob, font=SERIF_B)
        yc = chars_col(cv, "下唇轻颤", COL_C, 276, 84, AMBER, T_XCQC, 0.18, op=ob, font=SERIF_B, glow=0.25)
        qm = prog(t, T_ZC2, T_ZC2 + 0.6)
        if qm > 0:
            x0, x1 = COL_C - 42 - 14, COL_B + 32 + 14
            y1 = yb if t < T_XCQC else max(yb, yc)
            a = 30 * eo(qm)
            draw_line(cv, [(x1 - a, 262), (x1, 262), (x1, 262 + a)], 3, AMBER, op=ob * qm)
            xl = x0 if t >= T_XCQC else COL_B - 32 - 14
            draw_line(cv, [(xl, y1 + 6 - a), (xl, y1 + 6), (xl + a, y1 + 6)], 3, AMBER, op=ob * qm)


# =================================================================== ⑥⑦ 164.3–177.5 舞台：线稿脸 → 微表情公式 → 反向限制 → 伪人
# 参照上一期没有素材时的插画段落（暗底 + 暖光锥 + 颗粒 + 发光线稿 + 衬线字逐字出），
# 以及上一期“伪人”那段的素材表现（素材铺满全屏、琥珀细线标注、竖排大字、三联竖条 + 抖动金线、暗浪淹没）。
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
            # 扭曲感：慢一点的整体起伏（原来逐点高频抖，看着跳）
            pts = c + (pts - c) * (1 + 0.08 * wob * (0.6 + 0.4 * math.sin(t * 7.0))) + \
                np.stack([np.sin(k * 0.9 + t * 5.0), np.cos(k * 0.7 + t * 4.2)], -1) * 2.2 * wob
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
        draw_line(cv, partial(smooth_pts(pts) if len(pts) > 3 else pts, e), 3.2 if name in FEATS else 2.8, col,
                  o_ * (0.88 + 0.12 * lv), glow=0.25 + 0.35 * lv)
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
        u = kq_xf(smooth_pts(P[LIP_LOW]))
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
    cv = stage_img(t).copy()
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
    name = "第2版"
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
