"""第2段（口播 0:23.00–1:24.60）渲染工程：1920×1080 / 60fps，无声。

用法：
  python3 render.py                 # 4 进程并行渲染全段，拼接，生成口播预览
  python3 render.py --still 30.5    # 渲染口播时间 30.5 秒那一帧到 ../检查/
时间一律用“口播时间”（音频 0 秒 = 0），第 2 段第 0 帧 = 23.00 秒。
复用第 1 段的合成/文字工具（../../第1段/工程/render.py）。
"""
import os, sys, math, functools, subprocess, contextlib
import numpy as np, cv2
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
SEG = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import importlib.util
_spec = importlib.util.spec_from_file_location("r1", os.path.join(HERE, "..", "..", "第1段", "工程", "render.py"))
r1 = importlib.util.module_from_spec(_spec); sys.modules["r1"] = r1; _spec.loader.exec_module(r1)
import ink as I
import face as F
from r1 import (W, H, FPS, L, place, place_c, put_text, draw_panel, cover, rr_fill, rr_ring, fnt, text,
                    draw_line, shadow_alpha, clamp, prog, eo, eio, eback, lerp, AMBER, CREAM, GREY, SERIF, SANS,
                    SANSB, Reader)

ROOT, SRC = r1.ROOT, r1.SRC
T0, T1 = 23.0, 84.6
NFR = int(round((T1 - T0) * FPS))
INK3 = I.INK.astype(np.float32)
INKC = tuple(float(c) for c in I.INK)
BRNC = tuple(float(c) for c in I.BRN)
RED = np.array([226, 92, 62], np.float32) / 255
CD_PRE = "crop=iw:ih*0.76:0:0,crop=ih*16/9:ih"
CRY_PRE = "crop=iw*0.62:ih*0.77:iw*0.17:ih*0.09"        # 水印从右下跳到左上，居中裁掉两处
P_CD = os.path.join(SRC, "倒计时原片/倒计时原片-60帧不跳帧.mp4")      # 用户提供的 4K 60 帧原片（旧版是 30 帧重复帧、有闪帧）
P_QM = os.path.join(SRC, "他轻蔑、戏谑地开始倒数，越喊越大声.mp4")
P_CRY = os.path.join(SRC, "夸张哭泣视频制作.mp4")
P_BG = os.path.join(SRC, "动态灰场背景.mp4")

# ------------------------------------------------------------------ 卡点（口播时间，已按音频逐字核对）
T_DIYI, T_XIANG, T_LIJIE = 23.06, 23.64, 24.52
T_CHEN = 25.05
T_DAOSHU = 27.95
T_CHADIAN, T_BAOCHOU = 28.92, 31.77
T_SHAWAN, T_SUOYOU, T_XINAO = 32.46, 33.80, 35.36
T_ZHECAI, T_DAKAI, T_HAOXIN, T_10MIAO = 35.75, 36.30, 37.58, 38.38
T_RUGUO, T_XIECHENG = 39.29, 40.97
CD_IN, CD_LEN = 26.20, 14.83          # 口播 26.20 = 倒计时原片 0.00，1 倍速放完（十到一一个不少）
QM_IN, QM_LEN = 41.03, 5.04           # 原片放完（41.03）直接接 AI 复刻片，也是 1 倍速（可直接铺它的原声）
WIPE0, WIPE1 = 40.92, 41.42           # 扫描线衔接
T_AIZHI, T_KEBAN, T_JIANGYING = 44.45, 45.83, 46.31
T_FANGUAN = 47.34
T_YINWEI, T_SHENPAN, T_ZHENGYI = 52.81, 54.71, 55.77
T_ZHEJIU, T_KAIPAI, T_DONGJI = 56.45, 57.76, 59.40
T_Q = [61.63, 62.44, 62.96]; T_JIFEN = 63.14
T_DAN = 63.76
TYPE2 = [(66.05, "哭"), (66.38, "得"), (66.48, "很"), (66.66, "大"), (66.80, "声")]
T_SEND, T_AIJIU, T_MAX = 66.97, 67.74, 69.00
T_KEZAN, T_NAXIANG = 69.38, 71.04
T_QBLANK = [70.47, 71.04, 71.85]
T_AI, T_WUSUO, T_AIYA = 72.12, 73.45, 74.28
T_DIU, T_PIANDUAN, T_ZHENGJI = 75.32, 76.11, 76.77
T_RANG, T_STEPS = 77.67, [78.64, 79.72, 81.11]
T_ZHEYE, T_YANJI, T_QIAN = 81.82, 83.03, 83.89

# ------------------------------------------------------------------ 素材读取
RD = {}


def RR(name):
    if name not in RD:
        RD[name] = Reader(*{
            "bg": (P_BG, W, H, ""), "bg2": (P_BG, W, H, ""),
            "cd": (P_CD, W, H, CD_PRE),
            "qm": (P_QM, 1280, 720, ""),
            "cry": (P_CRY, 1190, 832, CRY_PRE),
        }[name])
    return RD[name]


def f32(img):
    return img.astype(np.float32) / 255


def background(t):
    """灰场背景循环：周期 23 秒，接缝处 1 秒交叉淡化（第 1 段末帧 = 背景 23 秒处，接得上）。"""
    u = t % 23.0
    if u >= 1.0:
        return f32(RR("bg").get(u))
    a = f32(RR("bg2").get(u + 23.0)); b = f32(RR("bg").get(u))
    return a * (1 - u) + b * u


@functools.lru_cache(maxsize=8)
def cd_still(src):
    """与 Reader 同一套滤镜取单帧（保证和播放时第一帧一致）。"""
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{src:.4f}", "-i", P_CD, "-vf",
                          CD_PRE + f",scale={W}:{H}:flags=lanczos", "-frames:v", "1", "-f", "rawvideo",
                          "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(H, W, 3).copy()


# ------------------------------------------------------------------ PV（墨线网点）
PAPER_IMG = np.ones((H, W, 3), np.float32) * I.PAPER.astype(np.float32)
VIG = (I.paper_vignette(H, W) * 0.7).astype(np.float32)[..., None]


@functools.lru_cache(maxsize=4)
def pv_person(src):
    img = cd_still(src)
    m = I.person_mask(img).astype(np.float32)
    o = I.ink(img, line_k=1.5, tone=(0.18, 0.40), cell=7.0)
    e = cv2.morphologyEx((m > 0.5).astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((6, 6))).astype(np.float32)
    e = cv2.GaussianBlur(e, (0, 0), 0.8)
    o = o * (1 - e[..., None]) + INK3 * e[..., None]
    A = np.clip(m + e, 0, 1)
    return L((o * A[..., None]).astype(np.float32), A.astype(np.float32))


def pv_canvas(src, dx=0.0, s=1.0, extra=None, after=None):
    cv = PAPER_IMG.copy()
    place(cv, pv_person(src), dx, 0, s)
    if extra:
        extra(cv)
    cv = cv * (1 - VIG) + I.AMB.astype(np.float32) * VIG
    if after:                                          # 文字画在网点暗角上面，不被网点吃掉
        after(cv)
    return cv


@functools.lru_cache(maxsize=1)
def ink_noise():
    n = np.random.default_rng(3).random((H // 8, W // 8)).astype(np.float32)
    return cv2.resize(cv2.GaussianBlur(n, (0, 0), 2), (W, H)) * 260


@functools.lru_cache(maxsize=1)
def radial(cx=930, cy=430):
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    return np.sqrt((xx - cx) ** 2 + ((yy - cy) / 0.8) ** 2)


def ink_spread(p):
    """p: 0→1，从眼睛往外长出的区域（带毛边）。"""
    R = lerp(-150, 2300, p)
    m = np.clip((R - radial() + ink_noise() - 130) / 40, 0, 1)
    return m[..., None]


def scale_layer(tilt):
    """墨线天平（与草图一致）。tilt>0：左盘（琥珀）下沉。"""
    return _scale_layer(round(float(tilt), 3))


@functools.lru_cache(maxsize=64)
def _scale_layer(tilt, size=0.72):
    S = 2; w, h = int(1180 * size), int(760 * size)
    im = Image.new("RGBA", (w * S, h * S), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    ink = (26, 20, 16, 255); amb = (232, 150, 60, 255)
    k = S * size
    cx = w * S / 2; top = 90 * k; lw = int(12 * k)
    d.line((cx, top, cx, h * S - 60 * k), fill=ink, width=lw)
    d.polygon([(cx - 150 * k, h * S - 40 * k), (cx + 150 * k, h * S - 40 * k), (cx, h * S - 120 * k)], fill=ink)
    a = math.radians(-12 * tilt); bl = 360 * k
    lx, ly = cx - bl * math.cos(a), top - bl * math.sin(a)
    rx, ry = cx + bl * math.cos(a), top + bl * math.sin(a)
    d.line((lx, ly, rx, ry), fill=ink, width=lw)
    d.ellipse((cx - 26 * k, top - 26 * k, cx + 26 * k, top + 26 * k), fill=amb, outline=ink, width=lw // 2)
    for (px, py, col) in [(lx, ly, amb), (rx, ry, ink)]:
        pw, drop = 150 * k, 250 * k
        d.line((px, py, px - pw, py + drop), fill=ink, width=lw // 2)
        d.line((px, py, px + pw, py + drop), fill=ink, width=lw // 2)
        d.chord((px - pw - 20 * k, py + drop - 70 * k, px + pw + 20 * k, py + drop + 70 * k), 0, 180,
                fill=col, outline=ink, width=lw // 2)
    a_ = np.asarray(im.resize((w, h), Image.LANCZOS), np.float32) / 255
    return L(a_[..., :3] * a_[..., 3:4], a_[..., 3].copy())


# ------------------------------------------------------------------ 小部件
def rgba(im):
    a = np.asarray(im, np.float32) / 255
    return L(a[..., :3] * a[..., 3:4], a[..., 3].copy())


@functools.lru_cache(maxsize=32)
def tag(s, lit, size=52):
    S = 2; f = fnt(SANSB, size * S); tw = f.getlength(s) / S
    w, h = int(tw + size * 0.9), int(size * 1.55)
    im = Image.new("RGBA", (w * S, h * S), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    d.rounded_rectangle((0, 0, w * S - 1, h * S - 1), h * S // 2, fill=(240, 168, 72, 245) if lit else (52, 50, 47, 235))
    d.text((w * S / 2, h * S / 2), s, font=f, fill=(30, 24, 18, 255) if lit else (230, 223, 211, 255), anchor="mm")
    return rgba(im.resize((w, h), Image.LANCZOS))


def scaled(lay, sx, sy=None):
    sy = sx if sy is None else sy
    w, h = max(1, int(round(lay.w * sx))), max(1, int(round(lay.h * sy)))
    return L(cv2.resize(lay.p, (w, h), interpolation=cv2.INTER_AREA), cv2.resize(lay.a, (w, h), interpolation=cv2.INTER_AREA))


def full_grad(kind, strength):
    return _full_grad(kind, round(strength, 3))


@functools.lru_cache(maxsize=64)
def _full_grad(kind, strength):
    if kind == "R":
        x = np.arange(W, dtype=np.float32); a = np.clip(1 - (W - x) / 780, 0, 1) ** 1.6
        A = np.repeat(a[None, :], H, 0)
    else:  # 顶部
        y = np.arange(H, dtype=np.float32); a = np.clip(1 - y / 230, 0, 1) ** 1.5
        A = np.repeat(a[:, None], W, 1)
    A = (A * strength).astype(np.float32)
    return L(np.zeros((H, W, 3), np.float32), A)


def stamp(t, t0, dur=0.22, k=0.18):
    """盖章式出现：返回 (op, scale)。"""
    p = prog(t, t0, t0 + dur)
    return eo(p), 1 + k * (1 - eo(p))


def text_wipe(cv, s, x, y, size, color, frac, path=SERIF, op=1.0, shadow=0.55):
    """从左到右写出来（软边）。"""
    if frac <= 0:
        return
    lay, pad = text(s, size, tuple(float(c) for c in color), path, False, 0.04, 0.0, shadow)
    if frac < 1:
        tw = lay.w - 2 * pad
        xx = np.arange(lay.w, dtype=np.float32)
        edge = pad + tw * frac
        m = np.clip((edge - xx) / 24 + 0.5, 0, 1)[None, :]
        lay = L(lay.p * m[..., None], lay.a * m)
    place(cv, lay, x - pad, y - pad, op=op)


# ------------------------------------------------------------------ 通用：旋转贴图 / 局部画布 / 折线
@contextlib.contextmanager
def canvas_size(w, h):
    """临时把第1段工具的画布尺寸换成 w×h（在卡片、纸页自己的坐标里画字画线）。"""
    old = r1.W, r1.H
    r1.W, r1.H = w, h
    try:
        yield
    finally:
        r1.W, r1.H = old


def place_rot(cv, lay, cx, cy, s=1.0, ang=0.0, op=1.0):
    """以 (cx,cy) 为中心缩放 s、旋转 ang 度（逆时针为正）贴上去。"""
    if lay is None or op <= 0.003 or s <= 0.01:
        return
    if s < 0.8:                                          # 先面积缩小，避免细字闪烁
        lay = scaled(lay, s); s = 1.0
    if abs(ang) < 0.05:
        place_c(cv, lay, cx, cy, s, op); return
    h, w = lay.h, lay.w
    a = math.radians(ang); c, sn = abs(math.cos(a)) * s, abs(math.sin(a)) * s
    bw, bh = w * c + h * sn, w * sn + h * c
    X0, Y0 = max(0, int(math.floor(cx - bw / 2)) - 2), max(0, int(math.floor(cy - bh / 2)) - 2)
    X1, Y1 = min(r1.W, int(math.ceil(cx + bw / 2)) + 2), min(r1.H, int(math.ceil(cy + bh / 2)) + 2)
    if X1 <= X0 or Y1 <= Y0:
        return
    M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, s)
    M[0, 2] += cx - X0 - w / 2; M[1, 2] += cy - Y0 - h / 2
    P = cv2.warpAffine(lay.p, M, (X1 - X0, Y1 - Y0), flags=cv2.INTER_LINEAR)
    A = cv2.warpAffine(lay.a, M, (X1 - X0, Y1 - Y0), flags=cv2.INTER_LINEAR)
    reg = cv[Y0:Y1, X0:X1]
    reg *= (1 - A * op)[..., None]
    reg += P * op


def partial(pts, q):
    """折线按长度画出前 q（0..1）。"""
    pts = np.asarray(pts, np.float32)
    if q >= 1:
        return pts
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cum = np.concatenate([[0], np.cumsum(seg)])
    L_ = cum[-1] * q
    k = int(np.searchsorted(cum, L_, side="right"))
    if k <= 0:
        return pts[:1]
    if k >= len(pts):
        return pts
    f = (L_ - cum[k - 1]) / max(seg[k - 1], 1e-6)
    return np.vstack([pts[:k], pts[k - 1] + (pts[k] - pts[k - 1]) * f])


def brk(cv, box, p, col, L_=34, w=4, op=1.0, glow=0.3):
    """四角框（可选颜色）。"""
    if p <= 0 or op <= 0:
        return
    x0, y0, x1, y1 = box
    l = L_ * eo(p)
    for (px, py, sx, sy) in [(x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1)]:
        draw_line(cv, [(px + sx * l, py), (px, py), (px, py + sy * l)], w, col, op, glow=glow)


def view(img_u8, tw, th, cx, cy, s):
    """以源图 (cx,cy) 为中心、缩放 s 取 tw×th 的画面（float32）。"""
    tw, th = int(round(tw)), int(round(th))
    img = img_u8
    if s < 0.9:
        ih, iw = img.shape[:2]
        img = cv2.resize(img, (max(2, int(round(iw * s))), max(2, int(round(ih * s)))), interpolation=cv2.INTER_AREA)
        cx, cy, s = cx * img.shape[1] / iw, cy * img.shape[0] / ih, 1.0
    M = np.float32([[s, 0, tw / 2 - cx * s], [0, s, th / 2 - cy * s]])
    return cv2.warpAffine(img, M, (tw, th), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32) / 255


def clamp_center(cx, cy, s, tw, th, iw, ih):
    hw, hh = tw / (2 * s), th / (2 * s)
    return clamp(cx, hw, iw - hw), clamp(cy, hh, ih - hh)


@functools.lru_cache(maxsize=32)
def face_center(clip, s0, s1):
    pts, fps = F.load()[clip]
    i0, i1 = int(s0 * fps), max(int(s0 * fps) + 1, int(s1 * fps))
    sub = pts[i0:i1]
    sub = sub[~np.isnan(sub[:, 0, 0])]
    c = (sub.min(1) + sub.max(1)) / 2
    return float(np.median(c[:, 0])), float(np.median(c[:, 1]))


GREY_L = np.array([0.80, 0.78, 0.75], np.float32)


# ------------------------------------------------------------------ 标题
def beat_title(cv, t):
    """23.00–26.20：金线分开成纸边 → PV 插画标题 → 墨从眼睛化开露出原片。"""
    if t >= 26.20:
        return cv
    op_paper = eio(prog(t, 23.00, 23.40))
    out = cv
    if op_paper > 0:
        art = pv_canvas(0.0)
        dev = eo(prog(t, 23.10, 23.60))
        art = PAPER_IMG * (1 - dev) + art * dev
        if t >= 25.20:                                 # 墨化开 → 原片（同一帧）
            m = ink_spread(eio(prog(t, 25.20, 26.10)))
            rim = (m * (1 - m) * 3.2)
            real = f32(cd_still(0.0))
            art = art * (1 - m) + real * m
            art = art * (1 - rim * 0.55)
        # 标题字（画在纸上，纸没打开的地方看不到）
        tf = 1 - eio(prog(t, 25.10, 25.40))
        for s, t0, x, y, size in [("第一招", T_DIYI, 1500, 120, 96), ("像演员一样", T_XIANG, 150, 170, 88),
                                  ("理解动机", T_LIJIE, 1640, 110, 180)]:
            o, k = stamp(t, t0)
            if o > 0 and tf > 0:
                put_text(art, s, x, y, size, INKC, SERIF, vertical=True, op=o * tf, s_=k, shadow=0)
        # 纸从中线上下打开
        half = 540 * op_paper
        y0, y1 = int(round(540 - half)), int(round(540 + half))
        out = cv.copy()
        if y1 > y0:
            out[y0:y1] = art[y0:y1]
        # 两道纸边（接第1段的金线）
        if t < 23.95:
            lo = 1 - prog(t, 23.55, 23.95)
            xs = lerp(1056, -40, eo(prog(t, 23.00, 23.20)))
            for yy in (540 - half, 540 + half):
                draw_line(out, [(xs, yy), (W + 40, yy)], 4, AMBER, lo, glow=0.9 * lo)
    return out


# ------------------------------------------------------------------ 原片倒计时（线性 1 倍速，不跳数，方便后期铺原声）
CHAIN = [("差点被弄死", T_CHADIAN), ("回来报仇", T_BAOCHOU), ("全员被洗脑", T_XINAO), ("“好心”给10秒", T_10MIAO)]
BIGWORDS = [("倒数", T_DAOSHU, 29.40), ("报仇", T_BAOCHOU, 32.40), ("洗脑", T_XINAO, 36.25)]


def cd_src(t):
    return clamp(t - CD_IN, 0.0, CD_LEN)


def chain_layout(n, y=54, x=90):
    pos = []
    for i in range(n):
        lay = tag(CHAIN[i][0], i == n - 1)
        pos.append((x, y, lay.w, lay.h))
        x += lay.w + 84
    return pos


def draw_chain(cv, t, op=1.0):
    n = sum(1 for _, t0 in CHAIN if t >= t0 - 0.02)
    if n == 0 or op <= 0:
        return
    pos = chain_layout(n)
    for i in range(n):
        x, y, w, h = pos[i]
        lay = tag(CHAIN[i][0], i == n - 1)
        pi = eo(prog(t, CHAIN[i][1] - 0.02, CHAIN[i][1] + 0.26))
        s = 0.85 + 0.15 * pi; o = op * pi
        place(cv, lay, x + w * (1 - s) / 2, y + h * (1 - s) / 2, s, o)
        if i < n - 1:
            ao = o * eo(prog(t, CHAIN[i + 1][1] - 0.02, CHAIN[i + 1][1] + 0.26))
            put_text(cv, "→", x + w + 14, y + 6, 56, tuple(AMBER), SANSB, op=ao, shadow=0.6)


def ring_timer(cv, t, cx=1560, cy=470, R0=190):
    p = eo(prog(t, T_10MIAO, T_10MIAO + 0.40))
    if p <= 0:
        return
    left = 1 - 0.12 * prog(t, T_10MIAO + 0.40, 40.2)
    op = p * (1 - eio(prog(t, 39.30, 39.62)))
    S = 2; im = Image.new("RGBA", (R0 * 2 * S + 40, R0 * 2 * S + 40), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    c = R0 * S + 20
    d.ellipse((c - R0 * S, c - R0 * S, c + R0 * S, c + R0 * S), outline=(255, 255, 255, 60), width=10 * S)
    d.arc((c - R0 * S, c - R0 * S, c + R0 * S, c + R0 * S), -90, -90 + 360 * p * left, fill=(240, 168, 72, 255), width=14 * S)
    lay = rgba(im.resize((R0 * 2 + 20, R0 * 2 + 20), Image.LANCZOS))
    place_c(cv, lay, cx, cy, s=0.92 + 0.08 * p, op=op)
    put_text(cv, "10", cx, cy - 20, 190, tuple(CREAM), SERIF, anchor="mm", op=op)
    put_text(cv, "秒钟逃命", cx, cy + 300, 76, tuple(AMBER), SERIF, anchor="mm", op=op * eo(prog(t, 38.98, 39.20)))


def beat_story(cv, t):
    """26.20–41.52：倒计时原片从头到尾 1 倍速播完（十到一一个不少）；39.3 起画面干净，只留原片。"""
    if t < CD_IN or t >= WIPE1:
        return cv
    cv = f32(RR("cd").get(min(cd_src(t), CD_LEN - 0.02)))
    clean = 1 - eio(prog(t, 39.30, 39.60))
    if T_CHADIAN - 0.1 <= t < 39.60:
        place(cv, full_grad("T", 0.55 * clean * eo(prog(t, T_CHADIAN - 0.1, T_CHADIAN + 0.2))), 0, 0)
    words = []
    for s, t0, t1 in BIGWORDS:
        if t0 - 0.05 <= t < t1:
            o, k = stamp(t, t0); o *= 1 - prog(t, t1 - 0.25, t1)
            words.append((s, o, k, True))
    if T_HAOXIN - 0.05 <= t < T_10MIAO:
        o, k = stamp(t, T_HAOXIN); o *= 1 - prog(t, T_10MIAO - 0.22, T_10MIAO)
        words.append(("“好心”", o, k, False))
    gr = max([w[1] for w in words] + [0.0])
    if T_10MIAO <= t < 39.62:
        gr = max(gr, eo(prog(t, T_10MIAO, T_10MIAO + 0.3)) * (1 - prog(t, 39.30, 39.62)))
    if gr > 0:
        place(cv, full_grad("R", 0.72 * gr), 0, 0)
    for s, o, k, vert in words:
        if vert:
            put_text(cv, s, 1640, 210, 160, tuple(AMBER), SERIF, vertical=True, op=o, s_=k, glow=0.3)
        else:
            put_text(cv, s, 1600, 470, 150, tuple(AMBER), SERIF, anchor="mm", op=o, s_=k, glow=0.3)
    ring_timer(cv, t)
    draw_chain(cv, t, op=clean)
    return cv


# ------------------------------------------------------------------ AI 复刻片（全屏 1 倍速）+ 扫描线衔接
QM_FULL = (640.0, 360.0, 1.5)          # 全屏取景：源中心、缩放


def qm_full_src(t):
    return clamp(t - QM_IN, 0.0, QM_LEN)


def qm_full_img(t):
    img = view(RR("qm").get(qm_full_src(t)), W, H, *QM_FULL)
    d = 0.55 * eio(prog(t, T_JIANGYING, T_JIANGYING + 0.7))          # “僵硬”之后定格慢慢褪色
    if d > 0:
        img = img * (1 - d) + img.mean(2, keepdims=True) * d
    return img


def wipe_y(t):
    return lerp(-30, H + 30, eio(prog(t, WIPE0, WIPE1)))


def beat_qm(cv, t):
    """41.02–47.34：琥珀扫描线从上往下扫过，原片 → AI 复刻（构图一致，像同一镜头被“重写”）。"""
    if t < WIPE0 or t >= T_FANGUAN:
        return cv
    img = qm_full_img(t)
    if t < WIPE1:
        ly = wipe_y(t)
        yy = np.arange(H, dtype=np.float32)
        m = np.clip((ly - yy) / 26 + 0.5, 0, 1)[:, None, None]
        cv = cv * (1 - m) + img * m
        draw_line(cv, [(-10, ly), (W + 10, ly)], 3, AMBER, 0.9, glow=0.8)
    else:
        cv = img
    # 刻板 / 僵硬（灰色竖排，放在脸右侧）
    o1, k1 = stamp(t, T_KEBAN, 0.24, 0.25); o2, k2 = stamp(t, T_JIANGYING, 0.24, 0.25)
    if max(o1, o2) > 0:
        place(cv, full_grad("R", 0.6 * max(o1, o2)), 0, 0)
        put_text(cv, "刻板", 1500, 200, 150, tuple(GREY_L), SERIF, vertical=True, op=o1, s_=k1)
        put_text(cv, "僵硬", 1690, 380, 150, tuple(GREY_L), SERIF, vertical=True, op=o2, s_=k2)
    return cv


def corner_tag(cv, t):
    """右上角小标签：原片 →（扫描线经过时）AI 复刻；47.34 起飞到对比面板左上角。"""
    if t < CD_IN or t >= T_FANGUAN + 0.46:
        return
    ai = t >= WIPE0 and wipe_y(t) > 84
    lay = tag("AI 复刻" if ai else "原片", not ai)
    x, y = W - 60 - lay.w, 44
    op = eo(prog(t, CD_IN + 0.05, CD_IN + 0.4))
    if ai and t >= T_FANGUAN:
        q = eio(prog(t, T_FANGUAN, T_FANGUAN + 0.46))
        x, y = lerp(x, RIGHT[0] + 26, q), lerp(y, RIGHT[1] + 26, q)
    place(cv, lay, x, y, op=op)


# ------------------------------------------------------------------ 原片 vs AI 复刻：聚焦表情，跟脸的小标记
LEFT = (60, 100, 880, 780); RIGHT = (980, 100, 880, 780)          # 底边 880，避开字幕带
CMP = [("胜券在握", 48.82, 0.10, "mouth"), ("狡黠", 50.00, 5.33, "eyes"),
       ("愤怒", 50.95, 12.01, "brows"), ("漫不经心", 51.59, 8.87, "mouth")]
PRE_SRC, FREEZE_SRC = 1.93, 10.27
QM_RESTART = 47.72
S_CD, S_QM = 0.81, 1.46               # 两边脸差不多大
PARTS = {"mouth": [F.LIPS], "eyes": [F.EYE_L, F.EYE_R], "brows": [F.BROW_L, F.BROW_R]}


def cmp_left(t):
    k, s0, t0 = None, PRE_SRC, T_FANGUAN
    for i, (_, tk, sk, _) in enumerate(CMP):
        if t >= tk:
            k, s0, t0 = i, sk, tk
    src = s0 + (t - t0)
    if k == 3:
        src = min(src, FREEZE_SRC)
    return k, src, s0


def cmp_qm_src(t):
    return QM_LEN if t < QM_RESTART else min((t - QM_RESTART) * 0.95, QM_LEN)


def marker(cv, P, part, t0, t, lit, label, rect, op=1.0):
    """P：当前帧关键点（已换算到屏幕坐标）。框 + 轮廓描线 + 小标签。"""
    if op <= 0:
        return
    polys = [P[idx] for idx in PARTS[part]]
    allp = np.concatenate(polys)
    pad = 30 if part != "brows" else 34
    x0, y0 = allp.min(0) - pad; x1, y1 = allp.max(0) + pad
    p = prog(t, t0 + 0.03, t0 + 0.30)
    col = AMBER if lit else GREY_L
    k = 1 + 0.22 * (1 - eo(p)); cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    box = (cx - (cx - x0) * k, cy - (cy - y0) * k, cx + (x1 - cx) * k, cy + (y1 - cy) * k)
    brk(cv, box, p, col, 30, 4, op * eo(p) * 0.95, glow=0.3 if lit else 0.0)
    q = eio(prog(t, t0 + 0.10, t0 + 0.50))
    if q > 0:
        for poly in polys:
            draw_line(cv, partial(poly, q), 3, col, op * 0.85, glow=0.25 if lit else 0.0)
    lay = tag(label, lit, 52)
    if part == "mouth":
        ty = y1 + 18
    else:
        ty = y0 - lay.h - 18
    tx = clamp((x0 + x1) / 2 - lay.w / 2, rect[0] + 16, rect[0] + rect[2] - 16 - lay.w)
    ty = clamp(ty, rect[1] + 16, rect[1] + rect[3] - 16 - lay.h)
    o, sc = stamp(t, t0 + 0.08, 0.22, 0.15)
    place(cv, lay, tx + lay.w * (1 - sc) / 2, ty + lay.h * (1 - sc) / 2, sc, o * op)


def beat_compare(cv, t):
    """47.34–53.40：左原片右 AI，脸放大；每个词切到对应表情，标记跟着五官走；52.81 原片放大成全屏定格。"""
    if t < T_FANGUAN or t >= 53.40:
        return cv
    k, src, s0 = cmp_left(t)
    full = eio(prog(t, T_YINWEI, T_YINWEI + 0.50))
    if full >= 1:
        return f32(RR("cd").get(src))
    mk_op = 1 - eio(prog(t, T_YINWEI, T_YINWEI + 0.22))
    # ---- 右：AI 复刻（从全屏收进面板，脸几乎不动，四周往里收）
    mv = eio(prog(t, T_FANGUAN, T_FANGUAN + 0.46))
    out = eio(prog(t, T_YINWEI, T_YINWEI + 0.45))
    qcx, qcy = face_center("qm", 0.0, QM_LEN)
    qcx, qcy = clamp_center(qcx, qcy, S_QM, RIGHT[2], RIGHT[3], 1280, 720)
    rx, ry, rw, rh = rect_lerp((0, 0, W, H), RIGHT, mv)
    rx += 1000 * out
    vcx, vcy, vs = lerp(QM_FULL[0], qcx, mv), lerp(QM_FULL[1], qcy, mv), lerp(QM_FULL[2], S_QM, mv)
    qs = cmp_qm_src(t)
    rimg = view(RR("qm").get(qs), rw, rh, vcx, vcy, vs)
    if QM_RESTART <= t < QM_RESTART + 0.14:                     # 定格 → 重新播放，短交叉淡化
        a = prog(t, QM_RESTART, QM_RESTART + 0.14)
        rimg = view(RR("qm").get(QM_LEN), rw, rh, vcx, vcy, vs) * (1 - a) + rimg * a
    d = 0.55 * (1 - eio(prog(t, T_FANGUAN, T_FANGUAN + 0.5)))   # 褪色恢复
    if d > 0:
        rimg = rimg * (1 - d) + rimg.mean(2, keepdims=True) * d
    draw_panel(cv, rimg, rx, ry, r=int(22 * mv), border=0.25 * mv, shadow=0.5 * mv, op=1.0)
    # ---- 左：原片
    sl = eo(prog(t, T_FANGUAN + 0.06, T_FANGUAN + 0.50))
    lcx, lcy = face_center("cd", s0, s0 + 1.2)
    lcx, lcy = clamp_center(lcx, lcy - 20, S_CD, LEFT[2], LEFT[3], W, H)
    x, y, w, h = rect_lerp(LEFT, (0, 0, W, H), full)
    x += -1000 * (1 - sl)
    push = 1 + 0.035 * prog(t, CMP[k][1] if k is not None else T_FANGUAN, (CMP[k][1] if k is not None else T_FANGUAN) + 1.4)
    vcx2, vcy2, vs2 = lerp(lcx, 960, full), lerp(lcy, 540, full), lerp(S_CD * push, 1.0, full)
    vcx2, vcy2 = clamp_center(vcx2, vcy2, vs2, w, h, W, H)
    fr8 = RR("cd").get(src)
    limg = view(fr8, w, h, vcx2, vcy2, vs2)
    draw_panel(cv, limg, x, y, r=int(22 * (1 - full)), amber=0.9 * (1 - full) * sl, border=0, op=1.0,
               shadow=0.55 * (1 - full))
    # ---- 面板左上角标签
    if sl > 0:
        place(cv, tag("原片", True), x + 26, y + 26, op=sl * mk_op)
    if mv >= 1:
        place(cv, tag("AI 复刻", False), rx + 26, ry + 26, op=1 - out)
    # ---- 表情标记
    if k is not None and mk_op > 0:
        word, t0, _, part = CMP[k]
        lp = F.at("cd", src)
        if lp is not None:
            P = (lp - [vcx2, vcy2]) * vs2 + [x + w / 2, y + h / 2]
            marker(cv, P, part, t0, t, True, word, (x, y, w, h), mk_op * sl)
        qp = F.at("qm", qs)
        if qp is not None:
            P = (qp - [vcx, vcy]) * vs + [rx + rw / 2, ry + rh / 2]
            marker(cv, P, part, t0, t, False, "只有轻蔑", (rx, ry, rw, rh), mk_op * (1 - out))
    return cv


def rect_lerp(a, b, q):
    return tuple(lerp(x, y, q) for x, y in zip(a, b))


# ------------------------------------------------------------------ 审判（PV 插画）
def beat_judge(cv, t):
    """53.40–57.30：原片定格 → 墨从眼睛长出变成插画 → 人物左移，身后画出天平 → 拉远成一张纸。"""
    if t < 53.40 or t >= 57.30:
        return cv
    SRC_F = FREEZE_SRC
    real = f32(cd_still(SRC_F))
    dx = -380 * eio(prog(t, 54.30, 54.80))
    sp = prog(t, 53.45, 54.30)

    def extra(c):
        po = eo(prog(t, 54.45, 54.95))
        if po > 0:
            til = eback(prog(t, T_ZHENGYI, T_ZHENGYI + 0.55), 1.4) if t >= T_ZHENGYI else 0.0
            place_c(c, scale_layer(til), 1240, 430 - 24 * (1 - po), op=po)

    def after(c):
        o, k = stamp(t, T_SHENPAN, 0.24, 0.2)
        if o > 0:
            put_text(c, "审判", 1650, 110, 190, INKC, SERIF, vertical=True, op=o, s_=k, shadow=0)
        o, k = stamp(t, T_ZHENGYI + 0.12, 0.24, 0.2)
        if o > 0:
            put_text(c, "正义", 950, 640, 96, BRNC, SERIF, op=o, s_=k, shadow=0)

    art = pv_canvas(SRC_F, dx, 1.0, extra, after)
    if sp < 1:
        m = ink_spread(eio(sp))
        rim = m * (1 - m) * 3.2
        art = real * (1 - m) + art * m
        art = art * (1 - rim * 0.55)
    z = eio(prog(t, T_ZHEJIU, 57.10))
    if z <= 0:
        return art
    s = lerp(1.0, PG[2] / W, z)
    w, h = int(round(W * s)), int(round(H * s))
    sig = 1.2 * min(1.0, z * 3)
    if sig > 0.05:
        art = cv2.GaussianBlur(art, (0, 0), sig)                         # 缩小时网点不闪
    small = cv2.resize(art, (w, h), interpolation=cv2.INTER_AREA)
    flip = eio(prog(t, 57.10, 57.30))
    if flip > 0:
        small = cv2.resize(small, (max(2, int(w * (1 - flip))), h), interpolation=cv2.INTER_AREA)
    cx, cy = 960, lerp(540, PG[1] + PG[3] / 2, z)
    sa, pad = shadow_alpha(small.shape[1], h, 14)
    place(cv, L(np.zeros(sa.shape + (3,), np.float32), sa * 0.55 * z), cx - small.shape[1] / 2 - pad, cy - h / 2 - pad + 18)
    r = int(14 * z)
    m = rr_fill(small.shape[1], h, r) if r > 0 else np.ones((h, small.shape[1]), np.float32)
    place(cv, L(small * m[..., None], m), cx - small.shape[1] / 2, cy - h / 2)
    return cv


# ------------------------------------------------------------------ 剧本纸（放大：1560×840，底边 880）
PG = (180, 40, 1560, 840)
QS = ["① 什么反应？", "② 为什么？", "③ 演到几分？"]
Q_Y = [478, 598, 718]; QF = 86
GX, GY, GW = 820, 800, 620          # 刻度尺（页面坐标）
LINE1 = ("陈桂林：", "时间差不多咯", "。")
STAMP_C = (1250, 215)


@functools.lru_cache(maxsize=2)
def page_base(label):
    w, h = PG[2], PG[3]; S = 2
    im = Image.new("RGBA", (w * S, h * S), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    d.rounded_rectangle((0, 0, w * S - 1, h * S - 1), 16 * S, fill=(246, 239, 224, 255))
    d.text((80 * S, 50 * S), "剧本｜倒计时那场戏", font=fnt(SANS, 54 * S), fill=(150, 130, 105, 255))
    d.text((80 * S, 150 * S), "".join(LINE1), font=fnt(SANS, 66 * S), fill=(60, 52, 44, 255))
    d.text((80 * S, 245 * S), "（开始倒数）十——九——八——", font=fnt(SANS, 66 * S), fill=(60, 52, 44, 255))
    d.line((80 * S, 352 * S, (w - 80) * S, 352 * S), fill=(214, 196, 168, 255), width=2 * S)
    if label:
        d.text((80 * S, 382 * S), "开拍前想清楚：", font=fnt(SANSB, 58 * S), fill=(160, 100, 30, 255))
    return rgba(im.resize((w, h), Image.LANCZOS))


@functools.lru_cache(maxsize=1)
def page_label():
    S = 2; f = fnt(SANSB, 58 * S); w = int(f.getlength("开拍前想清楚：") / S) + 10
    im = Image.new("RGBA", (w * S, 90 * S), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    d.text((4 * S, 4 * S), "开拍前想清楚：", font=f, fill=(160, 100, 30, 255))
    return rgba(im.resize((w, 90), Image.LANCZOS))


@functools.lru_cache(maxsize=1)
def stamp_layer():
    """“情绪动机”印章（红褐色方框，盖在剧本上）。"""
    S = 2; f = fnt(SERIF, 92 * S); tw = f.getlength("情绪动机") / S
    w, h = int(tw + 80), 150
    im = Image.new("RGBA", (w * S, h * S), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    col = (196, 72, 44, 235)
    d.rounded_rectangle((6 * S, 6 * S, (w - 6) * S, (h - 6) * S), 14 * S, outline=col, width=7 * S)
    d.text((w * S / 2, h * S / 2), "情绪动机", font=f, fill=col, anchor="mm")
    a = np.asarray(im.resize((w, h), Image.LANCZOS), np.float32) / 255
    n = np.random.default_rng(7).random((h, w)).astype(np.float32)         # 印泥不均匀
    a[..., 3] *= np.clip(0.78 + 0.35 * cv2.GaussianBlur(n, (0, 0), 1.2), 0, 1)
    return L(a[..., :3] * a[..., 3:4], a[..., 3].copy())


@functools.lru_cache(maxsize=1)
def pen_layer():
    """小钢笔（笔尖在左下角）。"""
    S = 2; w, h = 120, 120
    im = Image.new("RGBA", (w * S, h * S), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    a = math.radians(-45)
    def R(x, y):
        return (8 * S + (x * math.cos(a) - y * math.sin(a)) * S, (h - 8) * S + (x * math.sin(a) + y * math.cos(a)) * S)
    d.polygon([R(0, 0), R(22, -9), R(22, 9)], fill=(60, 50, 40, 255))
    d.polygon([R(22, -11), R(140, -11), R(140, 11), R(22, 11)], fill=(52, 46, 42, 255))
    d.polygon([R(30, -11), R(46, -11), R(46, 11), R(30, 11)], fill=(240, 168, 72, 255))
    return rgba(im.resize((w, h), Image.LANCZOS))


def draw_gauge(cv, ox, oy, val, op):
    col = np.array([120, 100, 80], np.float32) / 255
    x0, y0 = ox + GX, oy + GY
    draw_line(cv, [(x0, y0), (x0 + GW, y0)], 5, col, op)
    for k in range(11):
        x = x0 + GW * k / 10
        hh = 18 if k in (0, 5, 10) else 11
        draw_line(cv, [(x, y0 - hh), (x, y0 + hh)], 3, col, op)
    x = x0 + GW * clamp(val, 0, 10) / 10
    pts = np.array([[x, y0 - 20], [x - 24, y0 - 60], [x + 24, y0 - 60]], np.float32)
    tri = np.zeros((80, 70), np.float32)
    cv2.fillPoly(tri, [((pts - [x - 35, y0 - 70]) * 16).astype(np.int32)], 1.0, cv2.LINE_AA, shift=4)
    place(cv, L(tri[..., None] * AMBER, tri), x - 35, y0 - 70, op=op)
    put_text(cv, "6 分", x, y0 - 148, 64, BRNC, SANSB, anchor="mt", op=op, shadow=0)      # 指针回弹，读数固定 6


def page_img(t, mode):
    """在页面自己的坐标里画出当前状态，返回 Layer。mode: 'write'（开拍前）/ 'exit' / 'blank'（答案空着）。"""
    base = page_base(mode != "write")
    pg = base.p.copy()
    with canvas_size(PG[2], PG[3]):
        f66 = fnt(SANS, 66)
        hx0 = 80 + f66.getlength(LINE1[0]); hx1 = hx0 + f66.getlength(LINE1[1])
        hl = 1.0 if mode != "write" else eio(prog(t, 57.62, 58.05))           # 荧光笔划过“时间差不多咯”
        if hl > 0:
            xe = lerp(hx0 - 6, hx1 + 6, hl)
            bw_ = max(1, int(xe - hx0 + 6))
            band = L(np.ones((70, bw_, 3), np.float32) * np.array([250, 196, 96], np.float32) / 255 * 0.42,
                     np.full((70, bw_), 0.42, np.float32))
            place(pg, band, hx0 - 6, 160)
        if mode == "write":
            lab = eo(prog(t, T_KAIPAI, T_KAIPAI + 0.3))
            if lab > 0:
                text_wipe(pg, "开拍前想清楚：", 80, 382, 58, (160 / 255, 100 / 255, 30 / 255), eio(lab), SANSB, shadow=0)
            for i, q in enumerate(QS):
                fr = eio(prog(t, T_Q[i], T_Q[i] + 0.42))
                text_wipe(pg, q, 80, Q_Y[i], QF, INKC, fr, SERIF, shadow=0)
                if 0 < fr < 1 or (fr >= 1 and t < T_Q[i] + 0.55):          # 笔尖跟着写
                    ex = 80 + fnt(SERIF, QF).getlength(q) * fr
                    po = 1 - prog(t, T_Q[i] + 0.42, T_Q[i] + 0.55)
                    pl = pen_layer()
                    place(pg, pl, ex - 8, Q_Y[i] + QF * 1.05 - pl.h + 8, op=po)
            g = eo(prog(t, T_JIFEN, T_JIFEN + 0.25))
            if g > 0:
                draw_gauge(pg, 0, 0, 6.0 * eback(prog(t, T_JIFEN + 0.05, T_JIFEN + 0.62), 2.4), g)
        else:
            for i, q in enumerate(QS):
                put_text(pg, q, 80, Q_Y[i], QF, INKC, SERIF, shadow=0)
            if mode == "exit":
                draw_gauge(pg, 0, 0, 6.0, 1.0)
            else:
                f = fnt(SERIF, QF)
                for i, q in enumerate(QS):
                    bx = 80 + f.getlength(q) + 40
                    draw_line(pg, [(bx, Q_Y[i] + QF + 8), (bx + 300, Q_Y[i] + QF + 8)], 4, I.BRN.astype(np.float32) / 255)
                    p = prog(t, T_QBLANK[i], T_QBLANK[i] + 0.30)
                    if p > 0:
                        bob = 4 * math.sin((t - T_QBLANK[i]) * 3.0 + i)
                        put_text(pg, "？", bx + 150, Q_Y[i] + QF / 2 - 4 + bob, 100, tuple(AMBER * 0.85), SERIF,
                                 anchor="mm", op=eo(p), s_=lerp(1.7, 1.0, eback(p, 1.6)), shadow=0)
        # 印章
        if t >= T_DONGJI:
            p = prog(t, T_DONGJI, T_DONGJI + 0.20)
            place_rot(pg, stamp_layer(), *STAMP_C, s=lerp(1.45, 1.0, eo(p)), ang=7, op=eo(p) if mode == "write" else 1.0)
    return L(pg, base.a)


def page_place(cv, lay, cx, cy, s=1.0, ang=0.0, op=1.0, shadow=0.55):
    if op <= 0.003:
        return
    if shadow > 0 and abs(ang) < 0.05 and s > 0.6:
        sa, pad = shadow_alpha(PG[2], PG[3], 16)
        sh = L(np.zeros(sa.shape + (3,), np.float32), sa * shadow)
        place_c(cv, sh, cx, cy + 18 * s, s, op)
    elif shadow > 0:
        sa, pad = shadow_alpha(PG[2], PG[3], 16)
        place_rot(cv, L(np.zeros(sa.shape + (3,), np.float32), sa * shadow), cx, cy + 14 * s, s, ang, op)
    place_rot(cv, lay, cx, cy, s, ang, op)


PCX, PCY = PG[0] + PG[2] / 2, PG[1] + PG[3] / 2


def beat_page(cv, t):
    """57.30–64.10：剧本页翻过来 → 荧光笔、钢笔逐条写问题、盖“情绪动机”章、刻度尺回弹到 6 分；63.76 滑出。"""
    if t < 57.30 or t >= 64.03:
        return
    flip = eio(prog(t, 57.30, 57.50))
    outp = eio(prog(t, T_DAN, T_DAN + 0.26))
    if flip < 1:
        lay = scaled(page_base(False), max(flip, 0.002), 1.0)
        place(cv, lay, PCX - lay.w / 2, PG[1])
        return
    push = 1 + 0.025 * eio(prog(t, 57.5, T_DAN))
    # 盖章时纸轻轻一震
    sh = 0.0
    if T_DONGJI + 0.16 <= t < T_DONGJI + 0.5:
        u = t - T_DONGJI - 0.16
        sh = 5 * math.sin(u * 40) * math.exp(-u * 12)
    lay = page_img(t, "write" if outp <= 0 else "exit")
    page_place(cv, lay, PCX - 520 * outp, PCY + sh, push, 0.0, 1 - outp)


# ------------------------------------------------------------------ 对话窗口（放大：1780×850，底边 880）
CH = (70, 30, 1780, 850)
IN_Y, IN_H = CH[3] - 160, 120


@functools.lru_cache(maxsize=2)
def chat_base():
    x0, y0, w, h = CH; S = 2
    im = Image.new("RGBA", (w * S, h * S), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    d.rounded_rectangle((0, 0, w * S - 1, h * S - 1), 28 * S, fill=(30, 29, 28, 250), outline=(72, 68, 62, 255), width=2 * S)
    d.rounded_rectangle((0, 0, w * S - 1, 92 * S), 28 * S, fill=(40, 38, 36, 255))
    d.rectangle((2 * S, 64 * S, w * S - 3, 92 * S), fill=(40, 38, 36, 255))
    for i, c in enumerate([(236, 106, 94), (244, 190, 80), (98, 196, 98)]):
        d.ellipse(((32 + i * 40) * S, 32 * S, (58 + i * 40) * S, 58 * S), fill=c + (255,))
    d.text((w * S / 2, 46 * S), "和 AI 对话", font=fnt(SANS, 44 * S), fill=(200, 194, 186, 255), anchor="mm")
    return rgba(im.resize((w, h), Image.LANCZOS))


@functools.lru_cache(maxsize=2)
def input_layer(glow):
    w, h = CH[2] - 80, IN_H; S = 2
    im = Image.new("RGBA", (w * S, h * S), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    d.rounded_rectangle((0, 0, w * S - 1, h * S - 1), 24 * S, fill=(44, 42, 40, 255),
                        outline=(240, 168, 72, 255) if glow else (84, 80, 74, 255), width=3 * S)
    return rgba(im.resize((w, h), Image.LANCZOS))


def chat_at(cv, X, Y, op, s=1.0, inp=1.0, glow=0.0):
    """窗口左上角 (X,Y)，s 绕窗口中心缩放。"""
    if op <= 0.003:
        return
    cx, cy = X + CH[2] / 2, Y + CH[3] / 2
    sa, pad = shadow_alpha(CH[2], CH[3], 28)
    place_c(cv, L(np.zeros(sa.shape + (3,), np.float32), sa * 0.55), cx, cy + 18 * s, s, op)
    place_c(cv, chat_base(), cx, cy, s, op)
    if inp > 0.003:
        il = input_layer(False)
        ix, iy = X + 40, Y + IN_Y
        place(cv, il, cx + (ix - cx) * s, cy + (iy - cy) * s, s, op * inp)
        if glow > 0.003:
            place(cv, input_layer(True), cx + (ix - cx) * s, cy + (iy - cy) * s, s, op * inp * glow)


@functools.lru_cache(maxsize=8)
def bubble(s):
    S = 2; f = fnt(SANS, 72 * S); tw = f.getlength(s) / S
    w, h = int(tw + 110), 132
    im = Image.new("RGBA", (w * S, h * S), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    d.rounded_rectangle((0, 0, w * S - 1, h * S - 1), 36 * S, fill=(240, 168, 72, 255))
    d.text((55 * S, h * S / 2), s, font=f, fill=(30, 24, 18, 255), anchor="lm")
    return rgba(im.resize((w, h), Image.LANCZOS))


@functools.lru_cache(maxsize=4)
def avatar(r=46):
    S = 2; im = Image.new("RGBA", (r * 2 * S, r * 2 * S), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    d.ellipse((0, 0, r * 2 * S - 1, r * 2 * S - 1), fill=(240, 168, 72, 255))
    d.text((r * S, r * S), "AI", font=fnt(SANSB, int(r * 0.9) * S), fill=(30, 24, 18, 255), anchor="mm")
    return rgba(im.resize((r * 2, r * 2), Image.LANCZOS))


@functools.lru_cache(maxsize=4)
def ring_layer(r, bw):
    S = 2; im = Image.new("RGBA", (r * 2 * S + 8, r * 2 * S + 8), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    d.ellipse((4, 4, r * 2 * S + 3, r * 2 * S + 3), outline=(240, 168, 72, 255), width=bw * S)
    return rgba(im.resize((r * 2 + 4, r * 2 + 4), Image.LANCZOS))


def dots(cv, x, y, t, op, n=3, r=9, gap=34):
    for i in range(n):
        ph = 0.5 + 0.5 * math.sin(t * 7 - i * 0.9)
        d = 2 * r
        place(cv, L(np.ones((d, d, 3), np.float32) * AMBER * (0.4 + 0.6 * ph), rr_fill(d, d, r) * (0.4 + 0.6 * ph)),
              x + i * gap, y, op=op)


def beat_chat1(cv, t):
    """64.02–69.78：对话窗口，打“哭得很大声”发出去 → AI 回一段哭到最大值的视频 → 表演幅度条拉满。"""
    if t < 64.02 or t >= 69.80:
        return
    pin = eo(prog(t, 64.02, 64.42)); pout = eio(prog(t, T_KEZAN, T_KEZAN + 0.30))
    X, Y = CH[0] + 520 * pout, CH[1] + 60 * (1 - pin)
    op = pin * (1 - pout)
    sent = eio(prog(t, T_SEND, T_SEND + 0.25))
    inp = 1 - eio(prog(t, T_SEND + 0.15, T_SEND + 0.45))          # 发出去后输入框淡出，给视频卡让位
    chat_at(cv, X, Y, op, inp=inp)
    typed = "".join(ch for tc, ch in TYPE2 if t >= tc)
    if 64.40 <= t < TYPE2[0][0] and (t - 64.40) % 0.9 < 0.5:
        place(cv, L(np.ones((70, 4, 3), np.float32) * 0.94, np.ones((70, 4), np.float32)), X + 84, Y + IN_Y + 28, op=op)
    if t < T_SEND + 0.25 and typed:
        tx, ty = X + 84, Y + IN_Y + 22
        put_text(cv, typed, tx, ty, 64, (0.94, 0.92, 0.87), SANS, op=op * (1 - sent), shadow=0)
        cw = fnt(SANS, 64).getlength(typed)
        place(cv, L(np.ones((70, 4, 3), np.float32) * 0.94, np.ones((70, 4), np.float32)), tx + cw + 8, ty + 6,
              op=op * (1 - sent))
    if sent > 0:
        b = bubble("哭得很大声")
        s = 0.85 + 0.15 * eback(sent)
        place(cv, b, X + CH[2] - 60 - b.w * s, Y + 120 + (IN_Y - 120) * (1 - sent) * 0.35, s, op * clamp(sent * 2))
    if T_SEND + 0.25 <= t:
        place(cv, avatar(46), X + 50, Y + 290, op=op * eo(prog(t, T_SEND + 0.25, T_SEND + 0.45)))
    if T_SEND + 0.30 <= t < T_AIJIU:
        dots(cv, X + 170, Y + 326, t - T_SEND, op)
    cin = eo(prog(t, T_AIJIU, T_AIJIU + 0.30))
    if cin > 0:
        fr = RR("cry").get(1.85 + max(0.0, t - T_AIJIU))
        cw_, ch_ = 880, 495
        img = cover(fr, cw_, ch_)
        s = 0.94 + 0.06 * cin
        draw_panel(cv, cv2.resize(img, (int(cw_ * s), int(ch_ * s))), X + 160 + cw_ * (1 - s) / 2, Y + 282 + ch_ * (1 - s) / 2,
                   r=20, border=0.2, shadow=0.3, op=op * cin)
    mo = eo(prog(t, T_AIJIU + 0.1, T_AIJIU + 0.4))
    if mo > 0:
        gx, gy = X + 1120, Y + 282
        put_text(cv, "演到几分", gx, gy - 6, 64, tuple(CREAM), SANSB, op=op * mo)
        lvl = 10 * eio(prog(t, 67.95, T_MAX))
        for k in range(10):
            on = clamp(lvl - k)
            col = AMBER if k < 8 else RED
            bw_, bh_ = 330, 30
            seg = np.full((bh_, bw_, 3), 0.22, np.float32) * (1 - on) + col * on
            m = rr_fill(bw_, bh_, 7)
            place(cv, L(seg * m[..., None], m), gx, gy + 456 - k * 42, op=op * mo)
        o, k_ = stamp(t, T_MAX, 0.22, 0.3)
        if o > 0:
            put_text(cv, "拉满", gx + 362, gy + 84, 100, tuple(RED), SERIF, op=op * o, s_=k_)


# ------------------------------------------------------------------ 69.38–81.82：问号 → 剧本被“丢”给 AI → 三段流水线
CARD_C, CARD_S, CARD_A = (1300.0, 470.0), 0.36, -6.0          # 剧本缩成小卡片后浮在窗口里
CHIP_W, CHIP_H = 300, 92


DZ = (300, 250, 1180, 400)                 # 拖放区（窗口坐标 x, y, w, h）
CHIP_BIG = 1.6


def chip_xy(i):
    """拖放区里第 i 个附件（放大 1.6 倍时）的左上角（窗口坐标）。"""
    tot = 2 * CHIP_W * CHIP_BIG + 70
    return DZ[0] + (DZ[2] - tot) / 2 + i * (CHIP_W * CHIP_BIG + 70), DZ[1] + DZ[3] / 2 - CHIP_H * CHIP_BIG / 2


@functools.lru_cache(maxsize=2)
def dropzone_layer(lit):
    w, h = DZ[2], DZ[3]; S = 2
    im = Image.new("RGBA", (w * S, h * S), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    d.rounded_rectangle((0, 0, w * S - 1, h * S - 1), 30 * S, fill=(240, 168, 72, 22 if lit else 10))
    col = (240, 168, 72, 255) if lit else (120, 114, 106, 255)
    per = 2 * (w + h); n = int(per / 34)
    for k in range(n):                                            # 虚线边框
        for (a0, a1) in [(k / n, (k + 0.55) / n)]:
            pts = []
            for u in np.linspace(a0, a1, 6):
                s_ = u * per
                if s_ < w: pts.append((s_, 0))
                elif s_ < w + h: pts.append((w, s_ - w))
                elif s_ < 2 * w + h: pts.append((w - (s_ - w - h), h))
                else: pts.append((0, h - (s_ - 2 * w - h)))
            d.line([(x * S, y * S) for x, y in pts], fill=col, width=3 * S)
    return rgba(im.resize((w, h), Image.LANCZOS))


@functools.lru_cache(maxsize=4)
def chip_layer(stack):
    S = 2; w, h = CHIP_W, CHIP_H; pad = 14 if stack else 0
    im = Image.new("RGBA", ((w + pad) * S, (h + pad) * S), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    layers = [(14, 0), (7, 7), (0, 14)] if stack else [(0, 0)]
    for k, (ox, oy) in enumerate(layers):
        shade = 236 - 16 * (len(layers) - 1 - k)
        d.rounded_rectangle((ox * S, oy * S, (ox + w) * S - 1, (oy + h) * S - 1), 14 * S,
                            fill=(shade, shade - 7, shade - 22, 255), outline=(196, 180, 150, 255), width=2 * S)
    ox, oy = layers[-1]
    for i in range(3):                                            # 纸页小图标
        d.line(((ox + 26) * S, (oy + 28 + i * 18) * S, (ox + 26 + (52 if i else 36)) * S, (oy + 28 + i * 18) * S),
               fill=(160, 140, 112, 255), width=4 * S)
    return rgba(im.resize((w + pad, h + pad), Image.LANCZOS))


def chip_draw(cv, X, Y, i, stack, label, t_in, t_lab, t, op, send, drop=False):
    """附件：落在拖放区（放大显示），发送时缩小飞到右上角。都按中心点算位置。"""
    p = prog(t, t_in, t_in + (0.34 if drop else 0.22))
    if p <= 0:
        return
    lay = chip_layer(stack)
    x0, y0 = chip_xy(i)
    cx, cy = X + x0 + CHIP_W * CHIP_BIG / 2, Y + y0 + CHIP_H * CHIP_BIG / 2
    if drop:
        cy -= 420 * (1 - eback(p, 1.1))
        s = CHIP_BIG
    else:
        s = CHIP_BIG * lerp(0.6, 1.0, eback(p, 1.8))
    if send > 0:                                                  # 发出去：缩回原大小，飞到右上角（用户消息）
        s1 = 0.92
        tx = X + CH[2] - 60 - (lay.w * s1) - (1 - i) * (CHIP_W * s1 + 40)
        tcx, tcy = tx + lay.w * s1 / 2, Y + 120 + lay.h * s1 / 2
        cx, cy = lerp(cx, tcx, send), lerp(cy, tcy, send)
        s = lerp(s, s1, send)
    o = op * clamp(p * 3)
    place_c(cv, lay, cx, cy, s, o)
    lo = eo(prog(t, t_lab, t_lab + 0.22))
    if lo > 0:
        ox, oy = (0, 14) if stack else (0, 0)
        lx = cx + (ox + 100 - lay.w / 2) * s
        ly = cy + (oy + CHIP_H / 2 - lay.h / 2) * s
        sz = int(round(52 * s))
        put_text(cv, label, lx, ly - sz * 0.62, sz, (0.24, 0.2, 0.16), SANSB, op=o * lo, shadow=0, s_=lerp(1.2, 1.0, eo(lo)))


def page_card(cv, t, X, Y, op_win):
    """69.62–75.40：答案栏空着的剧本页 → 缩成小卡片浮在窗口里 → 沿弧线丢进输入框。"""
    if t < 69.68 or t >= 75.42:
        return
    lay = page_img(t, "blank")
    pin = eo(prog(t, 69.68, 70.08))
    shr = eio(prog(t, T_AI, T_AI + 0.45))
    cx = lerp(PCX - 520 * (1 - pin), CARD_C[0], shr)
    cy = lerp(PCY, CARD_C[1], shr)
    s = lerp(1.0, CARD_S, shr); ang = CARD_A * shr
    op = pin
    if shr >= 1:
        cy += 6 * math.sin((t - T_AI) * 2.4)                         # 轻轻浮着
        ang += 1.2 * math.sin((t - T_AI) * 1.7)
    th = prog(t, 74.63, T_DIU)
    if th > 0:                                                    # 抛物线丢进输入框
        q = th ** 1.25                                            # 越飞越快
        tx, ty = X + chip_xy(0)[0] + CHIP_W * CHIP_BIG / 2, Y + chip_xy(0)[1] + CHIP_H * CHIP_BIG / 2
        p0, p1, p2 = np.array([cx, cy]), np.array([lerp(cx, tx, 0.55), min(cy, ty) - 260]), np.array([tx, ty])
        pos = (1 - q) ** 2 * p0 + 2 * (1 - q) * q * p1 + q ** 2 * p2
        cx, cy = pos
        s = lerp(CARD_S, 0.24, q); ang = lerp(ang, -14, q)
        op *= 1 - prog(t, T_DIU - 0.03, T_DIU + 0.08)
    page_place(cv, lay, cx, cy, s, ang, op, shadow=0.45)


PIPE_X, PIPE_Y, PIPE_W, PIPE_H, PIPE_G = 50, 262, 530, 520, 45
STEP_NAMES = ["① 吃透剧情", "② 推导心理过程", "③ 设计表演"]
PLOT_TAGS = ["报仇", "洗脑", "审判"]


@functools.lru_cache(maxsize=8)
def pipe_card(i, lit):
    w, h = PIPE_W, PIPE_H; S = 2
    im = Image.new("RGBA", (w * S, h * S), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    d.rounded_rectangle((0, 0, w * S - 1, h * S - 1), 22 * S, fill=(42, 40, 38, 255),
                        outline=(240, 168, 72, 255) if lit else (78, 74, 68, 255), width=(4 if lit else 2) * S)
    d.text((30 * S, 26 * S), STEP_NAMES[i], font=fnt(SANSB, 58 * S),
           fill=(240, 168, 72, 255) if lit else (150, 145, 140, 255))
    if i == 0:                                                    # 迷你剧本
        d.rounded_rectangle((30 * S, 122 * S, (w - 30) * S, 330 * S), 12 * S, fill=(236, 228, 210, 255))
        for k, ln in enumerate([360, 300, 400, 250, 330]):
            y = (150 + k * 36) * S
            d.line((54 * S, y, (54 + ln) * S, y), fill=(150, 136, 116, 255), width=10 * S)
    return rgba(im.resize((w, h), Image.LANCZOS))


def tag_pos0(j):
    """①卡片里剧情标签的位置（卡片坐标）。"""
    return 30 + j * 162, 356


CURVE = np.array([(30, 432), (100, 396), (182, 352), (265, 300), (348, 252), (430, 200), (500, 168)], np.float32)
NODE_IDX = [1, 3, 5]


def curve_pts():
    xs = np.linspace(0, 1, 60)
    return np.array([np.interp(xs * (len(CURVE) - 1), np.arange(len(CURVE)), CURVE[:, 0]),
                     np.interp(xs * (len(CURVE) - 1), np.arange(len(CURVE)), CURVE[:, 1])], np.float32).T


def as_layer(fn, box):
    """fn 在黑底和白底上各画一次，反推出这一层的颜色和透明度（用于整体缩放淡出）。"""
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    c0 = np.zeros((H, W, 3), np.float32); c1 = np.ones((H, W, 3), np.float32)
    fn(c0); fn(c1)
    a = np.clip(1 - (c1 - c0).mean(2), 0, 1)
    return L(c0[y0:y1, x0:x1].copy(), a[y0:y1, x0:x1].copy()), (x0 + x1) / 2, (y0 + y1) / 2


def beat_chat2(cv, t):
    """72.12–82.12：窗口从右滑进；无所不知的 AI；剧本丢进输入框、一整集砸进来；发出 → 三段流水线逐段点亮。"""
    if t < T_AI or t >= 82.14:
        return
    pin = eo(prog(t, T_AI, T_AI + 0.45))
    mo = eio(prog(t, T_ZHEYE, T_ZHEYE + 0.30))
    X = CH[0] + 1300 * (1 - pin); Y = CH[1]
    if T_ZHENGJI + 0.30 <= t < T_ZHENGJI + 0.75:                   # 一整集砸进来，窗口一震
        u = t - T_ZHENGJI - 0.30
        Y += 7 * math.sin(u * 38) * math.exp(-u * 10)
    op = clamp(pin * 1.6)
    send = eio(prog(t, T_RANG, T_RANG + 0.40))
    glow = 0.0

    def draw(c, o):
        chat_at(c, X, Y, o, inp=1 - send, glow=glow)
        _chat2_content(c, t, X, Y, o, send)
    if mo <= 0:
        draw(cv, op); return
    lay, cx, cy = as_layer(lambda c: draw(c, 1.0), (X - 70, Y - 50, X + CH[2] + 70, Y + CH[3] + 90))
    place_c(cv, lay, cx, cy, 1 - 0.12 * mo, 1 - mo)


def _chat2_content(cv, t, X, Y, op, send):
    # 头像 + 无所不知的 AI
    ap = prog(t, T_WUSUO, T_WUSUO + 0.30)
    if ap > 0:
        av = avatar(52)
        sc = lerp(0.4, 1.0, eback(ap, 1.8))
        place_c(cv, av, X + 50 + 52, Y + 120 + 52, sc, op * clamp(ap * 3))
        pulse = prog(t, T_WUSUO + 0.1, T_WUSUO + 0.8)
        if 0 < pulse < 1:
            place_c(cv, ring_layer(52, 3), X + 102, Y + 172, 1 + 0.9 * eo(pulse), op * (1 - pulse))
        bounce = 1 + 0.08 * math.sin(math.pi * prog(t, T_AIYA, T_AIYA + 0.25))
        text_wipe(cv, "无所不知的 AI", X + 180, Y + 128, int(round(72 * bounce)), CREAM,
                  eio(prog(t, T_WUSUO + 0.05, T_WUSUO + 0.5)), SANSB, op=op)
    # 拖放区（剧本飞过来时出现，落下时亮一下）
    zo = eo(prog(t, 74.50, 74.80)) * (1 - eio(prog(t, T_RANG, T_RANG + 0.30)))
    if zo > 0:
        place(cv, dropzone_layer(False), X + DZ[0], Y + DZ[1], op=op * zo)
        lit = eo(prog(t, T_DIU - 0.05, T_DIU + 0.15)) * (1 - eio(prog(t, T_DIU + 0.25, T_DIU + 0.9)))
        lit = max(lit, eo(prog(t, T_ZHENGJI + 0.2, T_ZHENGJI + 0.35)) * (1 - eio(prog(t, T_ZHENGJI + 0.45, T_ZHENGJI + 1.0))))
        if lit > 0:
            place(cv, dropzone_layer(True), X + DZ[0], Y + DZ[1], op=op * zo * lit)
    # 附件
    chip_draw(cv, X, Y, 0, False, "片段", T_DIU, T_PIANDUAN, t, op, send)
    chip_draw(cv, X, Y, 1, True, "一整集", T_ZHENGJI - 0.04, T_ZHENGJI + 0.1, t, op, send, drop=True)
    # 剧本小卡片（在窗口之上）
    page_card(cv, t, X, Y, op)
    # 三段流水线
    if t >= T_RANG + 0.28:
        _pipeline(cv, t, X, Y, op)


def _pipeline(cv, t, X, Y, op):
    for i in range(3):
        x = X + PIPE_X + i * (PIPE_W + PIPE_G); y = Y + PIPE_Y
        p = prog(t, T_RANG + 0.28 + i * 0.09, T_RANG + 0.62 + i * 0.09)
        if p <= 0:
            continue
        lit_t = T_STEPS[i]
        lit = t >= lit_t
        pop = 1 + 0.035 * math.sin(math.pi * prog(t, lit_t, lit_t + 0.3))
        s = lerp(0.9, 1.0, eback(p, 1.4)) * pop
        lay = pipe_card(i, lit)
        place_c(cv, lay, x + PIPE_W / 2, y + PIPE_H / 2 + 40 * (1 - eo(p)), s, op * clamp(p * 2.5))
        if i < 2:                                                    # 两卡之间的小箭头，下一步亮起时变琥珀色
            ax = x + PIPE_W + PIPE_G / 2
            on = t >= T_STEPS[i + 1] - 0.12
            put_text(cv, "›", ax, y + PIPE_H / 2 - 4, 90, tuple(AMBER if on else GREY), SANSB, anchor="mm",
                     op=op * clamp(p * 2.5), shadow=0)
    X0, Y0 = X + PIPE_X, Y + PIPE_Y                                    # ①卡片左上角
    X1 = X0 + PIPE_W + PIPE_G; X2 = X1 + PIPE_W + PIPE_G
    # ① 荧光笔逐行划过，划出剧情标签
    for k, row in enumerate([0, 2, 3]):
        hp = eio(prog(t, T_STEPS[0] + k * 0.2, T_STEPS[0] + k * 0.2 + 0.25))
        if hp > 0:
            ln = [360, 300, 400, 250, 330][row]
            wdt = max(1, int(ln * hp) + 16)
            band = L(np.ones((24, wdt, 3), np.float32) * AMBER * 0.5, np.full((24, wdt), 0.5, np.float32))
            place(cv, band, X0 + 46, Y0 + 150 + row * 36 - 12, op=op)
    cp = eio(prog(t, T_STEPS[1] + 0.05, T_STEPS[1] + 0.85))          # ② 情绪一层层往上的曲线
    if cp > 0:
        pts = curve_pts() + [X1, Y0]
        draw_line(cv, partial(pts, cp), 6, AMBER, op, glow=0.4)
    for j, lab in enumerate(PLOT_TAGS):                                  # ①划出剧情标签 → ②飞到曲线节点上
        t_in = T_STEPS[0] + 0.25 + j * 0.2
        p = prog(t, t_in, t_in + 0.22)
        if p <= 0:
            continue
        tx, ty = tag_pos0(j)
        fp = eio(prog(t, T_STEPS[1] + j * 0.16, T_STEPS[1] + j * 0.16 + 0.45))
        lay = tag(lab, fp > 0.5, 52)
        nx, ny = CURVE[NODE_IDX[j]]
        sx, sy = X0 + tx, Y0 + ty
        ex, ey = X1 + nx - lay.w / 2, Y0 + ny - lay.h / 2
        x_ = lerp(sx, ex, fp); y_ = lerp(sy, ey, fp) - 110 * math.sin(math.pi * fp)
        sc = lerp(0.6, 1.0, eback(p, 1.8))
        place(cv, lay, x_ + lay.w * (1 - sc) / 2, y_ + lay.h * (1 - sc) / 2, sc, op * clamp(p * 3))
    # ③ 设计表演：小窗里播原片，标出眼神和嘴角
    vx, vy, vw, vh = X2 + 30, Y0 + 120, PIPE_W - 60, 270
    vp = eo(prog(t, T_STEPS[2], T_STEPS[2] + 0.3))
    if t >= T_RANG + 0.6:
        src = 5.33 + max(0.0, t - T_STEPS[2])
        fr8 = RR("cd").get(min(src, 7.4))
        fc = face_center("cd", 5.33, 6.53)
        sv = vh / 1080 * 1.55
        cxv, cyv = clamp_center(fc[0], fc[1] - 40, sv, vw, vh, W, H)
        img = view(fr8, vw, vh, cxv, cyv, sv)
        img = img * lerp(0.35, 1.0, vp)
        draw_panel(cv, img, vx, vy, r=14, border=0.15, shadow=0, op=op)
        if vp > 0:
            lp = F.at("cd", src)
            if lp is not None:
                P = (lp - [cxv, cyv]) * sv + [vx + vw / 2, vy + vh / 2]
                for part, dt in [("eyes", 0.15), ("mouth", 0.35)]:
                    polys = np.concatenate([P[idx] for idx in PARTS[part]])
                    b0 = polys.min(0) - 12; b1 = polys.max(0) + 12
                    brk(cv, (b0[0], b0[1], b1[0], b1[1]), prog(t, T_STEPS[2] + dt, T_STEPS[2] + dt + 0.25), AMBER, 18, 3, op)
        lo = eo(prog(t, T_STEPS[2] + 0.3, T_STEPS[2] + 0.55))
        if lo > 0:
            put_text(cv, "胜券在握 · 戏谑", vx, vy + vh + 30, 54, tuple(CREAM), SANSB, op=op * lo, shadow=0)
    # ②得出结论 → 飞进③
    cq = prog(t, T_STEPS[1] + 0.85, T_STEPS[1] + 1.10)
    if cq > 0:
        fly = eio(prog(t, T_STEPS[2] - 0.32, T_STEPS[2]))
        o = op * eo(cq) * (1 - prog(t, T_STEPS[2] - 0.05, T_STEPS[2] + 0.05))
        x = lerp(X1 + 30, X2 + 60, fly); y = lerp(Y0 + 446, Y0 + 230, fly) - 80 * math.sin(math.pi * fly)
        put_text(cv, "我是来审判的", x, y, int(round(lerp(56, 40, fly))), tuple(AMBER), SERIF, op=o, shadow=0.6)


# ------------------------------------------------------------------ SKILL.md
DOC = (340, 70, 1240, 790)


def beat_doc(cv, t):
    """81.82–84.60：SKILL.md，前两步刷高亮，第三步压暗。"""
    if t < T_ZHEYE:
        return
    p = eio(prog(t, T_ZHEYE + 0.16, T_ZHEYE + 0.56))
    head, body = r1.doc_layers()
    hb = np.concatenate([head, body[:DOC[3] - 150]], 0)
    s = 1.06 - 0.06 * p
    w, h = int(DOC[2] * s), int(DOC[3] * s)
    img = cv2.resize(hb, (w, h), interpolation=cv2.INTER_AREA) if s != 1 else hb.copy()
    x, y = DOC[0] + DOC[2] * (1 - s) / 2, DOC[1] + DOC[3] * (1 - s) / 2
    if s == 1:
        for blk, t0 in [((2, 3), T_YANJI), ((4, 5), T_YANJI + 0.35)]:
            q = eio(prog(t, t0, t0 + 0.45))
            if q > 0:
                y0 = 150 + 30 + 70 * blk[0] - 10; y1 = 150 + 30 + 70 * blk[1] + 58
                x0 = 40; x1 = int(lerp(40, DOC[2] - 40, q))
                img[y0:y1, x0:x1] = img[y0:y1, x0:x1] * (1 - 0.30) + AMBER * 0.30
        d = eio(prog(t, T_QIAN, T_QIAN + 0.4))
        if d > 0:
            y0 = 150 + 30 + 70 * 6 - 12
            img[y0:] = img[y0:] * (1 - 0.45 * d) + np.array([0.3, 0.29, 0.28], np.float32) * 0.45 * d
    draw_panel(cv, img, x, y, r=16, border=0.0, op=p)
    o, k = stamp(t, T_QIAN, 0.24, 0.2)
    if o > 0:
        put_text(cv, "前两步", 1640, 160, 120, tuple(AMBER), SERIF, vertical=True, op=o, s_=k, glow=0.3)


def beat_blank(cv, t):
    """69.62–72.12：剧本页回来，答案栏空着，三个问号依次蹦进去（之后由 page_card 接着缩小、丢进对话框）。"""
    if 69.68 <= t < T_AI:
        page_card(cv, t, CH[0], CH[1], 1.0)


# ------------------------------------------------------------------ 合成
def frame(t):
    cv = np.ascontiguousarray(background(t))
    cv = beat_title(cv, t)
    cv = beat_story(cv, t)
    cv = beat_qm(cv, t)
    cv = beat_compare(cv, t)
    corner_tag(cv, t)
    cv = beat_judge(cv, t)
    beat_page(cv, t)
    beat_chat1(cv, t)
    beat_blank(cv, t)
    beat_chat2(cv, t)
    beat_doc(cv, t)
    return (np.clip(cv, 0, 1) * 255 + 0.5).astype(np.uint8)


def render_range(a, b, out):
    enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                            "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "15",
                            "-pix_fmt", "yuv420p", "-r", str(FPS), out], stdin=subprocess.PIPE)
    for k in range(a, b):
        enc.stdin.write(frame(T0 + k / FPS).tobytes())
        if (k - a) % 120 == 0:
            print(f"[{os.getpid()}] {k}/{b}", flush=True)
    enc.stdin.close(); enc.wait()


def main():
    chk = os.path.join(SEG, "检查"); os.makedirs(chk, exist_ok=True)
    name = "第3版"
    if "--still" in sys.argv:
        for v in sys.argv[sys.argv.index("--still") + 1:]:
            t = float(v)
            Image.fromarray(frame(t)).save(os.path.join(chk, f"still_{t:06.2f}.png"))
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
    vo = os.path.join(ROOT, "我的部分音频.wav")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", out, "-ss", str(T0), "-t", str(T1 - T0), "-i", vo,
                    "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest",
                    os.path.join(SEG, f"{name}_口播预览.mp4")], check=True)
    print("done", out)


if __name__ == "__main__":
    main()
