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
ZM_BOX = (120, 120, 1040, 700)                       # 炸毛片面板
ZM_OFF = 8.00 - (T_ZHAMAO - T0)                      # 念“炸毛”时正好到嘶吼最高点（源 8.0 秒）
WORD_X = 1420                                        # 右侧大字中线


def zm_src(t):
    return min(t - T0 + ZM_OFF, 8.60)


@functools.lru_cache(maxsize=1)
def zm_cam():
    return face_cam("zm", 4.6, 8.6, ZM_BOX[2], ZM_BOX[3], face_frac=0.70, dy=0.06)


@functools.lru_cache(maxsize=1)
def bristles():
    """面板四周一圈“炸起来的毛”：(起点, 方向, 长度, 延迟)。"""
    rng = np.random.default_rng(5)
    x, y, w, h = ZM_BOX
    out = []
    per = 2 * (w + h)
    n = 120
    for i in range(n):
        u = (i + rng.random() * 0.6) / n * per
        if u < w:
            p, d = (x + u, y), (0, -1)
        elif u < w + h:
            p, d = (x + w, y + u - w), (1, 0)
        elif u < 2 * w + h:
            p, d = (x + w - (u - w - h), y + h), (0, 1)
        else:
            p, d = (x, y + h - (u - 2 * w - h)), (-1, 0)
        ang = rng.normal(0, 0.35)
        c, s_ = math.cos(ang), math.sin(ang)
        d = (d[0] * c - d[1] * s_, d[0] * s_ + d[1] * c)
        ln = 22 + 70 * rng.random() ** 1.6
        if p[1] + d[1] * ln > 860 and 300 < p[0] < 1620:            # 底边的毛别伸进字幕区
            ln = max(8, (860 - p[1]) / max(d[1], 0.1))
        out.append((p, d, ln, rng.random() * 0.08, rng.random() * 6.28))
    return out


def scene_zm(cv, t):
    if t >= 136.40:
        return
    q_in = eo(prog(t, T0, T0 + 0.35))
    q_out = eio(prog(t, 135.86, 136.30))
    pop = 1 + 0.025 * math.exp(-max(0, t - T_ZHAMAO) * 9) * (t >= T_ZHAMAO)
    cam = zm_cam()
    img = sharpen(cam.img(clip("zm", zm_src(t))), 0.35)
    # 油腻：一道油光从左上斜扫到右下
    sq = prog(t, T_YOUNI, T_YOUNI + 0.75)
    if 0 < sq < 1:
        yy, xx = np.mgrid[0:img.shape[0], 0:img.shape[1]].astype(np.float32)
        u = (xx + yy * 0.6) / (img.shape[1] + img.shape[0] * 0.6)
        c = lerp(-0.15, 1.15, eio(sq))
        band = np.exp(-((u - c) / 0.045) ** 2) * 0.55 + np.exp(-((u - c + 0.07) / 0.02) ** 2) * 0.25
        img = img + band[..., None] * (np.array([1.0, 0.93, 0.75], np.float32) - img)
    dimk = 1 - 0.35 * eio(prog(t, 135.86, 136.2))
    x, y, w, h = ZM_BOX
    box = (x - 260 * q_out, y, w, h)
    panel(cv, img * dimk, box, op=q_in * (1 - q_out), amber=0.0, s=(0.94 + 0.06 * q_in) * pop)
    # 炸毛：面板四周的毛炸起来
    bq = prog(t, T_ZHAMAO - 0.02, T_ZHAMAO + 0.30)
    if bq > 0 and q_out < 1:
        for (p, d, ln, dl, ph) in bristles():
            e = eback(clamp((bq - dl) / (1 - dl)), 1.8)
            wob = 1 + 0.10 * math.sin(ph + (t - T_ZHAMAO) * 9) * math.exp(-max(0, t - T_ZHAMAO - 0.3) * 1.5)
            L_ = ln * e * wob
            if L_ < 2:
                continue
            p0 = (p[0] - 260 * q_out, p[1])
            draw_line(cv, [p0, (p0[0] + d[0] * L_, p0[1] + d[1] * L_)], 3, AMBER, op=1 - q_out, glow=0.25)
    # 右侧：油腻 ← 病根 ← 炸毛
    op_w = 1 - eio(prog(t, 135.86, 136.20))
    o, k = stamp(t, T_YOUNI, 0.24, 0.22)
    if o > 0:
        put_text(cv, "油腻", WORD_X, 300, 150, CREAM, SERIF, anchor="mm", op=o * op_w, s_=k)
    o2 = eo(prog(t, T_BINGGEN, T_BINGGEN + 0.3))
    if o2 > 0:
        dashed(cv, (WORD_X, 400), (WORD_X, 470), o2, GREY_L, 4, op=op_w * 0.8)
        pill(cv, "病根", WORD_X, 470 + 0, lit=False, size=52, op=o2 * op_w)
        dashed(cv, (WORD_X, 510), (WORD_X, 560), o2, GREY_L, 4, op=op_w * 0.8)
        if t < T_ZHAMAO:                                               # 先空着一个框
            brk(cv, (WORD_X - 170, 575, WORD_X + 170, 735), o2, GREY_L, 30, 3, op=op_w * 0.8, glow=0)
    o3, k3 = stamp(t, T_ZHAMAO, 0.20, 0.30)
    if o3 > 0:
        put_text(cv, "炸毛", WORD_X, 655, 150, AMBER, SERIF, anchor="mm", op=o3 * op_w, s_=k3, glow=0.35)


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


# =================================================================== ⑥ 164.5–171.6 微表情公式
CARDS = [("眼神", "情绪 + 视线", 430, T_JIA + 0.06), ("嘴巴", "情绪 + 微动作", 430, T_JIA + 0.20),
         ("眉头", "", 270, T_MEI), ("呼吸", "", 270, T_HUXI)]
CARD_H, PLUS_W = 300, 76
CARD_Y = 330


def card_xs():
    tot = sum(c[2] for c in CARDS) + PLUS_W * (len(CARDS) - 1)
    x = (W - tot) / 2; xs = []
    for c in CARDS:
        xs.append(x); x += c[2] + PLUS_W
    return xs


@functools.lru_cache(maxsize=8)
def card_layer(i, lit):
    title, sub, w, _ = CARDS[i]
    h = CARD_H
    m = rr_fill(w, h, 26)
    P = np.zeros((h, w, 3), np.float32) + np.array([0.105, 0.10, 0.095], np.float32)
    P = P * m[..., None]; A = m * 0.94
    ring = r1.rr_ring(w, h, 26, 4 if lit else 3)
    col = AMBER if lit else GREY_L
    P = P * (1 - ring[..., None]) + ring[..., None] * col; A = np.maximum(A, ring)
    lay = L(P.astype(np.float32), A.astype(np.float32))
    tl, pad = text(title, 100 if lit else 92, tuple(float(c) for c in (AMBER if lit else CREAM)), SERIF, shadow=0)
    x0 = int(w / 2 - (tl.w - 2 * pad) / 2 - pad); y0 = int(h / 2 - (95 if sub else 62) - pad)
    _blit(lay, tl, x0, y0)
    if sub:
        sl, pd = text(sub, 52, tuple(float(c) for c in CREAM), SANSB, shadow=0)
        _blit(lay, sl, int(w / 2 - (sl.w - 2 * pd) / 2 - pd), int(h / 2 + 40 - pd))
    return lay


def _blit(dst, src, x, y):
    h, w = src.a.shape
    X0, Y0 = max(0, x), max(0, y); X1, Y1 = min(dst.a.shape[1], x + w), min(dst.a.shape[0], y + h)
    if X1 <= X0 or Y1 <= Y0:
        return
    sp = src.p[Y0 - y:Y1 - y, X0 - x:X1 - x]; sa = src.a[Y0 - y:Y1 - y, X0 - x:X1 - x]
    dst.p[Y0:Y1, X0:X1] = sp + dst.p[Y0:Y1, X0:X1] * (1 - sa[..., None])
    dst.a[Y0:Y1, X0:X1] = sa + dst.a[Y0:Y1, X0:X1] * (1 - sa)


@functools.lru_cache(maxsize=4)
def seal_layer(s="必写", size=176, col=tuple(RED)):
    S = 2
    im = Image.new("RGBA", (size * S, size * S), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    c = tuple(int(v * 255) for v in col)
    d.ellipse((6 * S, 6 * S, (size - 6) * S, (size - 6) * S), outline=c + (235,), width=7 * S)
    d.ellipse((17 * S, 17 * S, (size - 17) * S, (size - 17) * S), outline=c + (200,), width=2 * S)
    f = fnt(SERIF, int(size * 0.38) * S)
    d.text((size * S / 2, size * S / 2), s, font=f, fill=c + (240,), anchor="mm")
    lay = rgba(im.resize((size, size), Image.LANCZOS))
    rng = np.random.default_rng(3)                                          # 印泥不均匀
    n = cv2.GaussianBlur(rng.random((size, size)).astype(np.float32), (0, 0), 1.5)
    k = np.clip(0.75 + 0.5 * n, 0, 1)
    return L(lay.p * k[..., None], lay.a * k)


def formula_group(cv, t, sc=1.0, dy=0.0, op=1.0):
    xs = card_xs()
    cxw = W / 2
    def X(x):
        return cxw + (x - cxw) * sc
    def Y(y):
        return 120 + (y - 120) * sc + dy
    for i, (title, sub, w, ti) in enumerate(CARDS):
        q = prog(t, ti, ti + 0.40)
        if q <= 0:
            continue
        e = eback(q, 1.6)
        lit = i < 2
        lay = card_layer(i, lit)
        cx = xs[i] + w / 2; cy = CARD_Y + CARD_H / 2 - 70 * (1 - e)
        breath = 1 + (0.025 * math.sin((t - T_HUXI) * 2 * math.pi / 1.7) if i == 3 and t > T_HUXI + 0.4 else 0)
        place_c(cv, lay, X(cx), Y(cy), sc * (1.04 - 0.04 * e) * breath, op * eo(q))
        if i > 0:
            put_text(cv, "+", X(xs[i] - PLUS_W / 2), Y(CARD_Y + CARD_H / 2), int(90 * sc) if sc < 0.99 else 90, AMBER, SERIF,
                     anchor="mm", op=op * eo(q))
    # 微表情公式：标题 + 下方大括号
    fq = eio(prog(t, T_GONGSHI - 0.05, T_GONGSHI + 0.55))
    if fq > 0:
        if sc > 0.99:
            text_wipe(cv, "微表情公式", W / 2 - 330, 110 + dy, 132, CREAM, fq, op=op)
        x0, x1 = xs[0], xs[-1] + CARDS[-1][2]
        yb = CARD_Y + CARD_H + 40
        pts = [(x0, yb - 18), (x0, yb), ((x0 + x1) / 2 - 20, yb), ((x0 + x1) / 2, yb + 20), ((x0 + x1) / 2 + 20, yb), (x1, yb), (x1, yb - 18)]
        pts = [(X(p[0]), Y(p[1])) for p in pts]
        draw_line(cv, partial(pts, fq), 4, AMBER, op * 0.9, glow=0.3)
    # 必写：两枚印章
    for i, tt in enumerate([T_BIXIE, T_BIXIE + 0.16]):
        o, k = stamp(t, tt, 0.18, 0.45)
        if o > 0:
            cx = xs[i] + CARDS[i][2] - 6; cy = CARD_Y - 18
            place_rot(cv, seal_layer("必写", 176), X(cx), Y(cy), sc * k, -10, op * o)
    o, k = stamp(t, T_BIXIE + 0.40, 0.22, 0.2)
    if o > 0:
        cx = (xs[2] + xs[3] + CARDS[3][2]) / 2
        pill(cv, "按需补充", X(cx), Y(CARD_Y + CARD_H + 95), lit=False, size=52, op=op * o, sc=k * sc)


def scene_formula(cv, t):
    if not (T_JIA - 0.05 <= t < 171.9):
        return
    up = eio(prog(t, T_ZUIHAO, T_ZUIHAO + 0.55))
    out = eio(prog(t, 171.05, 171.45))
    formula_group(cv, t, sc=lerp(1.0, 0.52, up), dy=lerp(0, -95, up) - 300 * out, op=1 - out)
    # 反向限制：先在中间砸下来，然后挪到右上当标题
    o, k = stamp(t, T_FXXZ, 0.22, 0.35)
    if o > 0 and t < 171.9:
        mv = eio(prog(t, 171.25, 171.62))
        x = lerp(W / 2, RULE_X + 260, mv); y = lerp(640, 178, mv)
        if mv < 1:
            lay, pad = text("反向限制", 150, tuple(float(c) for c in RED), SERIF, glow=0.3)
            place_c(cv, lay, x, y, k * lerp(1.0, 0.42, mv), o)
            if mv < 0.05:
                pill(cv, "再补一句", W / 2, 520, lit=False, size=52, op=o * (1 - mv * 20))


# =================================================================== ⑦⑧ 171.4–177.6 伪人表情 + 反向限制
QR_BOX = (60, 110, 1100, 730)
RULE_X = 1230
RULES = ["五官扭曲", "下巴成 U 字型", "面部变红"]
RULE_Y = [330, 480, 630]


def qr_src(t):
    return clamp(t - 167.10, 4.3, 7.0)


@functools.lru_cache(maxsize=1)
def qr_cam():
    return face_cam("qr", 4.3, 7.0, QR_BOX[2], QR_BOX[3], face_frac=0.78, dy=0.02)


@functools.lru_cache(maxsize=1)
def red_x_icon(size=64):
    S = 2
    im = Image.new("RGBA", (size * S, size * S), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    c = tuple(int(v * 255) for v in RED)
    d.ellipse((2 * S, 2 * S, (size - 2) * S, (size - 2) * S), fill=c + (235,))
    w = 6 * S; a, b = size * 0.32 * S, size * 0.68 * S
    d.line((a, a, b, b), fill=(30, 20, 16, 255), width=w); d.line((a, b, b, a), fill=(30, 20, 16, 255), width=w)
    return rgba(im.resize((size, size), Image.LANCZOS))


def scene_weiren(cv, t):
    if not (171.45 <= t < T_ZHEXIE + 0.40):
        return
    q_in = eo(prog(t, 171.45, 171.85))
    s = qr_src(t)
    cam = qr_cam()
    img = sharpen(cam.img(clip("qr", s)), 0.5)
    P = T4.at("qr", s)
    ox, oy = QR_BOX[0] - 200 * (1 - q_in), QR_BOX[1]
    # 面部变红：脸上一层红
    rq = eo(prog(t, T_RULE[2], T_RULE[2] + 0.35))
    gone = eio(prog(t, T_GUIBI, T_GUIBI + 0.40))
    if rq > 0:
        oval = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176,
                149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
        m = np.zeros(img.shape[:2], np.float32)
        cv2.fillPoly(m, [np.int32(cam.pt(P[oval]) * 8)], 1.0, cv2.LINE_AA, shift=3)
        m = cv2.GaussianBlur(m, (0, 0), 14)
        pulse = 0.30 + 0.08 * math.sin((t - T_RULE[2]) * 7)
        img = img * (1 - m[..., None] * rq * pulse) + RED * m[..., None] * rq * pulse
    if gone > 0:                                                         # 规避掉：褪成灰
        g = img.mean(2, keepdims=True)
        img = img * (1 - gone * 0.8) + g * 0.55 * gone * 0.8
    panel(cv, img, (ox, oy, QR_BOX[2], QR_BOX[3]), op=q_in * (1 - eio(prog(t, T_ZHEXIE, T_ZHEXIE + 0.3))))
    po = q_in * (1 - gone)
    # 五官扭曲：五官描线，带一点扭动
    q1 = eo(prog(t, T_RULE[0], T_RULE[0] + 0.40))
    if q1 > 0:
        dim = 1 - 0.45 * eio(prog(t, T_RULE[1], T_RULE[1] + 0.3))
        for part in [r2.F.EYE_L, r2.F.EYE_R, r2.F.BROW_L, r2.F.BROW_R, LIP_OUT]:
            pts = cam.pt(P[part], ox, oy)
            c = pts.mean(0)
            wob = np.sin(np.arange(len(pts)) * 1.7 + t * 9)[:, None] * 5
            pts = c + (pts - c) * 1.18 + wob
            draw_line(cv, partial(pts, q1), 4, RED, po * dim, glow=0.35)
    # 下巴成 U 字型：沿下唇到下巴画一个 U
    q2 = eo(prog(t, T_RULE[1], T_RULE[1] + 0.45))
    if q2 > 0:
        dim = 1 - 0.45 * eio(prog(t, T_RULE[2], T_RULE[2] + 0.3))
        u = cam.pt(P[LIP_LOW], ox, oy)
        c = u.mean(0)
        u = c + (u - c) * 1.12 + np.array([0, 22])
        draw_line(cv, partial(u, q2), 8, RED, po * dim, glow=0.5)
        put_text(cv, "U", u[-1][0] + 30, u[-1][1] - 30, 90, RED, SERIF, op=po * q2 * dim, glow=0.3)
    # 伪人：盖章
    o, k = stamp(t, T_WEIREN, 0.20, 0.45)
    if o > 0:
        place_rot(cv, seal_layer("伪人", 230), ox + 170, oy + 160, k, 10, o * (1 - eio(prog(t, T_ZHEXIE, T_ZHEXIE + 0.3))))
    # 规避掉：一个大叉划过面板
    xq = eio(prog(t, T_GUIBI, T_GUIBI + 0.35))
    if xq > 0:
        x0, y0, x1, y1 = ox + 120, oy + 90, ox + QR_BOX[2] - 120, oy + QR_BOX[3] - 90
        op_x = 1 - eio(prog(t, T_ZHEXIE, T_ZHEXIE + 0.3))
        draw_line(cv, partial([(x0, y0), (x1, y1)], clamp(xq * 2)), 14, RED, op_x, glow=0.4)
        if xq > 0.5:
            draw_line(cv, partial([(x1, y0), (x0, y1)], clamp(xq * 2 - 1)), 14, RED, op_x, glow=0.4)
    # 右侧：反向限制清单
    hq = 1.0 if t >= 171.62 else 0.0
    op_l = 1 - eio(prog(t, T_ZHEXIE, T_ZHEXIE + 0.3))
    if hq > 0:
        lay, pad = text("反向限制", 150, tuple(float(c) for c in RED), SERIF, glow=0.3)
        place_c(cv, lay, RULE_X + 260, 178, 0.42 + 0.0 * hq, op_l)
        draw_line(cv, [(RULE_X, 232), (RULE_X + 560 * hq, 232)], 3, RED, op_l * 0.7)
    for i, tt in enumerate(T_RULE):
        o, k = stamp(t, tt, 0.22, 0.25)
        if o <= 0:
            continue
        y = RULE_Y[i]
        place_c(cv, red_x_icon(), RULE_X + 32, y + 38, k, o * op_l)
        put_text(cv, RULES[i], RULE_X + 84, y, 64, CREAM, SANSB, op=o * op_l)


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
    scene_formula(cv, t)
    scene_weiren(cv, t)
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
