"""第2段（口播 0:23.00–1:24.60）渲染工程：1920×1080 / 60fps，无声。

用法：
  python3 render.py                 # 4 进程并行渲染全段，拼接，生成口播预览
  python3 render.py --still 30.5    # 渲染口播时间 30.5 秒那一帧到 ../检查/
时间一律用“口播时间”（音频 0 秒 = 0），第 2 段第 0 帧 = 23.00 秒。
复用第 1 段的合成/文字工具（../../第1段/工程/render.py）。
"""
import os, sys, math, functools, subprocess
import numpy as np, cv2
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
SEG = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import importlib.util
_spec = importlib.util.spec_from_file_location("r1", os.path.join(HERE, "..", "..", "第1段", "工程", "render.py"))
r1 = importlib.util.module_from_spec(_spec); sys.modules["r1"] = r1; _spec.loader.exec_module(r1)
import ink as I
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
P_CD = os.path.join(SRC, "倒计时原片/倒计时原片-1.mov")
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
TYPE1 = [(41.58, "他"), (41.79, "轻"), (41.94, "蔑"), (42.18, "、"), (42.35, "戏"), (42.54, "谑"), (42.72, "地"),
         (42.89, "开"), (43.00, "始"), (43.07, "倒"), (43.20, "数"), (43.42, "，"), (43.60, "越"), (43.75, "喊"),
         (43.88, "越"), (44.00, "大"), (44.12, "声")]
T_AIZHI, T_KEBAN, T_JIANGYING = 44.45, 45.83, 46.31
T_FANGUAN = 47.34
KW = [("胜券在握", 48.82, 0.10), ("狡黠", 50.00, 6.30), ("愤怒", 50.95, 12.14), ("漫不经心", 51.59, 8.62)]
T_YINWEI, T_SHENPAN, T_ZHENGYI = 52.81, 54.71, 55.77
T_ZHEJIU, T_KAIPAI, T_DONGJI = 56.45, 57.76, 59.40
T_Q = [61.63, 62.44, 62.96]; T_JIFEN = 63.14
T_DAN = 63.76
TYPE2 = [(66.05, "哭"), (66.38, "得"), (66.48, "很"), (66.66, "大"), (66.80, "声")]
T_SEND, T_AIJIU, T_MAX = 66.97, 67.74, 69.00
T_KEZAN, T_NAXIANG = 69.38, 71.04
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


# ------------------------------------------------------------------ 剧本纸
PG = (370, 40, 1180, 820)          # x, y, w, h（底边 860，避开字幕带）


@functools.lru_cache(maxsize=4)
def page_base(label):
    w, h = PG[2], PG[3]; S = 2
    im = Image.new("RGBA", (w * S, h * S), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    d.rounded_rectangle((0, 0, w * S - 1, h * S - 1), 14 * S, fill=(246, 239, 224, 255))
    d.text((60 * S, 46 * S), "剧本｜倒计时那场戏", font=fnt(SANS, 52 * S), fill=(150, 130, 105, 255))
    d.text((60 * S, 140 * S), "陈桂林：时间差不多咯。", font=fnt(SANS, 56 * S), fill=(60, 52, 44, 255))
    d.text((60 * S, 220 * S), "（开始倒数）十——九——八——", font=fnt(SANS, 56 * S), fill=(60, 52, 44, 255))
    d.line((60 * S, 330 * S, (w - 60) * S, 330 * S), fill=(214, 196, 168, 255), width=2 * S)
    if label:
        d.text((60 * S, 356 * S), "开拍前想清楚：", font=fnt(SANSB, 52 * S), fill=(160, 100, 30, 255))
    return rgba(im.resize((w, h), Image.LANCZOS))


QS = ["① 什么反应？", "② 为什么？", "③ 演到几分？"]
Q_Y = [440, 545, 650]


@functools.lru_cache(maxsize=4)
def page_full(blanks, gauge):
    """完成态的剧本页（滑入滑出时用）。"""
    base = page_base(True)
    pg = base.p.copy(); alpha = base.a.copy()          # 在页面坐标里画字（临时把画布尺寸换成页面）
    old_W, old_H = r1.W, r1.H
    r1.W, r1.H = PG[2], PG[3]
    try:
        for i, q in enumerate(QS):
            put_text(pg, q, 60, Q_Y[i], 72, INKC, SERIF, shadow=0)
            if blanks:
                tw = fnt(SERIF, 72).getlength(q)
                draw_line(pg, [(60 + tw + 30, Q_Y[i] + 82), (60 + tw + 270, Q_Y[i] + 82)], 4, I.BRN.astype(np.float32))
        if gauge:
            draw_gauge(pg, 0, 0, 6.0, 1.0)
    finally:
        r1.W, r1.H = old_W, old_H
    return L(pg, alpha)


GX, GY, GW = 640, 742, 470          # 刻度尺（页面坐标）


def draw_gauge(cv, ox, oy, val, op):
    col = np.array([120, 100, 80], np.float32) / 255
    x0, y0 = ox + GX, oy + GY
    draw_line(cv, [(x0, y0), (x0 + GW, y0)], 4, col, op)
    for k in range(11):
        x = x0 + GW * k / 10
        draw_line(cv, [(x, y0 - 12), (x, y0 + 12)], 3, col, op)
    x = x0 + GW * val / 10
    pts = np.array([[x, y0 - 18], [x - 20, y0 - 52], [x + 20, y0 - 52]], np.float32)
    tri = np.zeros((70, 60), np.float32)
    cv2.fillPoly(tri, [((pts - [x - 30, y0 - 60]) * 16).astype(np.int32)], 1.0, cv2.LINE_AA, shift=4)
    place(cv, L(tri[..., None] * AMBER, tri), x - 30, y0 - 60, op=op)
    put_text(cv, f"{val:.0f} 分", x, y0 - 128, 56, BRNC, SANSB, anchor="mt", op=op, shadow=0)


def page_at(cv, x, y, op, label=True, blanks=False, gauge=False, sx=1.0):
    lay = page_full(blanks, gauge) if label else page_base(False)
    if sx < 0.999:
        lay = scaled(lay, max(sx, 0.002), 1.0)
        x = x + PG[2] * (1 - sx) / 2
    sa, pad = shadow_alpha(PG[2], PG[3], 14)
    if sx >= 0.999:
        place(cv, L(np.zeros(sa.shape + (3,), np.float32), sa * 0.55), x - pad, y - pad + 18, op=op)
    place(cv, lay, x, y, op=op)


# ------------------------------------------------------------------ 对话窗口
CH = (210, 60, 1500, 820)          # x, y, w, h（底边 880）
IN_Y = CH[3] - 140                 # 输入框（窗口坐标）


@functools.lru_cache(maxsize=4)
def chat_base(glow):
    x0, y0, w, h = CH; S = 2
    im = Image.new("RGBA", (w * S, h * S), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    d.rounded_rectangle((0, 0, w * S - 1, h * S - 1), 26 * S, fill=(30, 29, 28, 250), outline=(72, 68, 62, 255), width=2 * S)
    d.rounded_rectangle((0, 0, w * S - 1, 84 * S), 26 * S, fill=(40, 38, 36, 255))
    d.rectangle((2 * S, 60 * S, w * S - 3, 84 * S), fill=(40, 38, 36, 255))
    for i, c in enumerate([(236, 106, 94), (244, 190, 80), (98, 196, 98)]):
        d.ellipse(((30 + i * 36) * S, 28 * S, (54 + i * 36) * S, 52 * S), fill=c + (255,))
    d.text((w * S / 2, 42 * S), "和 AI 对话", font=fnt(SANS, 34 * S), fill=(200, 194, 186, 255), anchor="mm")
    d.rounded_rectangle((40 * S, IN_Y * S, (w - 40) * S, (h - 36) * S), 22 * S, fill=(44, 42, 40, 255),
                        outline=(240, 168, 72, 255) if glow else (84, 80, 74, 255), width=3 * S)
    return rgba(im.resize((w, h), Image.LANCZOS))


def chat_at(cv, dx, dy, op, glow=0.0, s=1.0):
    x, y = CH[0] + dx, CH[1] + dy
    if s != 1.0:
        x += CH[2] * (1 - s) / 2; y += CH[3] * (1 - s) / 2
    sa, pad = shadow_alpha(CH[2], CH[3], 26)
    place(cv, L(np.zeros(sa.shape + (3,), np.float32), sa * 0.55), x - pad * s, y - pad * s + 18, s, op)
    place(cv, chat_base(False), x, y, s, op)
    if glow > 0.003:
        place(cv, chat_base(True), x, y, s, op * glow)


@functools.lru_cache(maxsize=8)
def bubble(s):
    S = 2; f = fnt(SANS, 60 * S); tw = f.getlength(s) / S
    w, h = int(tw + 90), 110
    im = Image.new("RGBA", (w * S, h * S), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    d.rounded_rectangle((0, 0, w * S - 1, h * S - 1), 30 * S, fill=(240, 168, 72, 255))
    d.text((45 * S, h * S / 2), s, font=f, fill=(30, 24, 18, 255), anchor="lm")
    return rgba(im.resize((w, h), Image.LANCZOS))


@functools.lru_cache(maxsize=2)
def avatar(r=36):
    S = 2; im = Image.new("RGBA", (r * 2 * S, r * 2 * S), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    d.ellipse((0, 0, r * 2 * S - 1, r * 2 * S - 1), fill=(240, 168, 72, 255))
    d.text((r * S, r * S), "AI", font=fnt(SANSB, int(r * 0.9) * S), fill=(30, 24, 18, 255), anchor="mm")
    return rgba(im.resize((r * 2, r * 2), Image.LANCZOS))


@functools.lru_cache(maxsize=2)
def ring_layer(r, bw):
    S = 2; im = Image.new("RGBA", (r * 2 * S + 8, r * 2 * S + 8), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    d.ellipse((4, 4, r * 2 * S + 3, r * 2 * S + 3), outline=(240, 168, 72, 255), width=bw * S)
    return rgba(im.resize((r * 2 + 4, r * 2 + 4), Image.LANCZOS))


@functools.lru_cache(maxsize=4)
def attach_card(label, stack):
    S = 2; w, h = 300, 150
    im = Image.new("RGBA", ((w + 24) * S, (h + 24) * S), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    layers = [(16, 16), (8, 8), (0, 0)] if stack else [(0, 0)]
    for k, (ox, oy) in enumerate(layers):
        shade = 236 - 18 * (len(layers) - 1 - k)
        d.rounded_rectangle((ox * S, oy * S, (ox + w) * S, (oy + h) * S), 16 * S, fill=(shade, shade - 6, shade - 20, 255),
                            outline=(200, 186, 160, 255), width=2 * S)
    # 页面小图标：几行横线
    for i in range(4):
        d.line(((28) * S, (34 + i * 22) * S, (28 + (70 if i else 50)) * S, (34 + i * 22) * S), fill=(160, 140, 112, 255), width=4 * S)
    d.text((118 * S, h * S / 2), label, font=fnt(SANSB, 52 * S), fill=(60, 50, 40, 255), anchor="lm")
    return rgba(im.resize((w + 24, h + 24), Image.LANCZOS))


def check_mark(cv, x, y, p, op=1.0):
    if p <= 0:
        return
    pts = [(x, y + 26), (x + 20, y + 48), (x + 58, y + 2)]
    q = eo(p)
    if q < 0.4:
        a = q / 0.4; pp = [pts[0], (lerp(pts[0][0], pts[1][0], a), lerp(pts[0][1], pts[1][1], a))]
    else:
        a = (q - 0.4) / 0.6; pp = [pts[0], pts[1], (lerp(pts[1][0], pts[2][0], a), lerp(pts[1][1], pts[2][1], a))]
    draw_line(cv, pp, 9, AMBER, op)


# ------------------------------------------------------------------ 各拍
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


# 原片剪辑表：(口播起, 口播止, 原片入点, 速度)
STORY = [(26.20, 27.95, 0.00, 0.97),   # A 时间差不多咯
         (27.95, 30.60, 1.77, 0.98),   # B 十、九、八
         (30.60, 32.46, 5.37, 1.00),   # D 七、六（冷笑）
         (32.46, 33.80, 7.60, 0.72),   # E 满地的人，他站在中间
         (33.80, 35.75, 10.65, 0.74),  # H 白衣信众
         (35.75, 36.30, 8.60, 1.00),   # F 四
         (36.30, 38.38, 12.14, 1.00),  # I 二（嘶吼）
         (38.38, 40.20, 4.43, 0.95)]   # C 人群逃跑（39.3 后定格）
CHAIN = [("差点被弄死", T_CHADIAN), ("回来报仇", T_BAOCHOU), ("全员被洗脑", T_XINAO), ("“好心”给10秒", T_10MIAO)]


def story_src(t):
    for a, b, s0, sp in STORY:
        if a <= t < b:
            return min(s0 + (t - a) * sp, 5.30 if s0 == 4.43 else 99)
    return 5.30


def chain_layout(n, y=54, x=90):
    pos = []
    for i in range(n):
        lay = tag(CHAIN[i][0], i == n - 1)
        pos.append((x, y, lay.w, lay.h))
        x += lay.w + 84
    return pos


def draw_chain(cv, t, op=1.0, mode=0.0, squash=0.0):
    """mode 0→1：从左上一行移到画面中间一行；squash 0→1：挤进输入框。"""
    n = sum(1 for _, t0 in CHAIN if t >= t0 - 0.02)
    if n == 0 or op <= 0:
        return
    pos = chain_layout(n)
    tot = pos[-1][0] + pos[-1][2] - pos[0][0]
    shift_x = (W - tot) / 2 - pos[0][0]
    for i in range(n):
        x, y, w, h = pos[i]
        lay = tag(CHAIN[i][0], i == n - 1 and mode < 0.5)
        if mode > 0:
            x = x + shift_x * mode; y = lerp(y, 250, mode)
        s = 1.0; o = op
        pi = eo(prog(t, CHAIN[i][1] - 0.02, CHAIN[i][1] + 0.26))
        s *= 0.85 + 0.15 * pi; o *= pi
        if squash > 0:
            cx, cy = x + w / 2, y + h / 2
            cx = lerp(cx, 960, squash); cy = lerp(cy, 525, squash)
            s *= 1 - 0.75 * squash; o *= 1 - squash
            x, y = cx - w / 2, cy - h / 2
        place(cv, lay, x + w * (1 - s) / 2, y + h * (1 - s) / 2, s, o)
        if i < n - 1:
            nx = pos[i + 1][0] + (shift_x * mode if mode > 0 else 0)
            ao = o * eo(prog(t, CHAIN[i + 1][1] - 0.02, CHAIN[i + 1][1] + 0.26))
            if squash > 0:
                ao *= 0
            put_text(cv, "→", x + w + 14, y + 6, 56, tuple(AMBER), SANSB, op=ao, shadow=0.6)


def ring_timer(cv, t, cx=1560, cy=470, R0=190):
    p = eo(prog(t, T_10MIAO, T_10MIAO + 0.40))
    if p <= 0:
        return
    left = 1 - 0.12 * prog(t, T_10MIAO + 0.40, 40.2)
    ex = 1 - eio(prog(t, 39.30, 39.62))
    op = p * ex
    S = 2; im = Image.new("RGBA", (R0 * 2 * S + 40, R0 * 2 * S + 40), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    c = R0 * S + 20
    d.ellipse((c - R0 * S, c - R0 * S, c + R0 * S, c + R0 * S), outline=(255, 255, 255, 60), width=10 * S)
    d.arc((c - R0 * S, c - R0 * S, c + R0 * S, c + R0 * S), -90, -90 + 360 * p * left, fill=(240, 168, 72, 255), width=14 * S)
    lay = rgba(im.resize((R0 * 2 + 20, R0 * 2 + 20), Image.LANCZOS))
    place_c(cv, lay, cx, cy, s=0.92 + 0.08 * p, op=op)
    put_text(cv, "10", cx, cy - 20, 190, tuple(CREAM), SERIF, anchor="mm", op=op)
    put_text(cv, "秒钟逃命", cx, cy + 300, 76, tuple(AMBER), SERIF, anchor="mm", op=op * eo(prog(t, 38.98, 39.20)))


BIGWORDS = [("倒数", T_DAOSHU, 29.40), ("报仇", T_BAOCHOU, 32.40), ("洗脑", T_XINAO, 36.25)]


def beat_story(cv, t):
    """26.20–39.75：原片（重排剪辑）+ 关键词 + 动机链。"""
    if t < 26.20 or t >= 41.45:
        return cv
    src = story_src(t)
    fr = f32(RR("cd").get(src))
    # 39.30 起：画面收成中间的小面板、压暗；40.97 起和动机链一起挤进输入框
    shrink = eio(prog(t, 39.30, 39.80)); sq = eio(prog(t, T_XIECHENG, T_XIECHENG + 0.42))
    if shrink <= 0:
        cv = fr.copy()
    else:
        pw = lerp(W, 1100, shrink); ph = pw * 9 / 16
        cx, cy = 960, lerp(540, 600, shrink)
        s = 1 - 0.8 * sq
        cx = lerp(cx, 960, sq); cy = lerp(cy, 525, sq)
        img = cv2.resize(fr, (max(2, int(pw * s)), max(2, int(ph * s))), interpolation=cv2.INTER_AREA)
        draw_panel(cv, img * (1 - 0.45 * shrink), cx - img.shape[1] / 2, cy - img.shape[0] / 2, r=int(22 * shrink),
                   border=0.2 * shrink, shadow=0.5 * shrink, op=1 - sq)
    # 顶部压暗（给动机链）
    if T_CHADIAN - 0.1 <= t < 39.80:
        place(cv, full_grad("T", 0.55 * (1 - shrink) * eo(prog(t, T_CHADIAN - 0.1, T_CHADIAN + 0.2))), 0, 0)
    # 右侧大字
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
    draw_chain(cv, t, mode=eio(prog(t, 39.35, 39.85)), squash=sq)
    return cv


def prompt_box(cv, t):
    """40.97–47.6：一句话提示词输入框（逐字打出）→ 回车 → 缩到顶部当标题。"""
    if t < T_XIECHENG or t >= 47.62:
        return
    g = eio(prog(t, T_XIECHENG + 0.05, T_XIECHENG + 0.45))
    up = eio(prog(t, 44.55, 45.00))
    fade = 1 - eio(prog(t, T_FANGUAN, T_FANGUAN + 0.28))
    bw0, bh = 1620, 170
    bw = max(40, bw0 * g)
    s = 1 - 0.38 * up
    cx = 960; cy = lerp(525, 40 + bh * s / 2, up)
    lay = box_layer(int(round(bw)), lit=t >= T_AIZHI and t < T_AIZHI + 0.25)
    place(cv, lay, cx - lay.w * s / 2, cy - lay.h * s / 2, s, g * fade)
    put_text(cv, "提示词", cx - bw0 * s / 2 + 10, cy - bh * s / 2 - 100 * s, 64, tuple(GREY), SANSB, op=g * (1 - up) * fade)
    if g >= 0.98:
        typed = "".join(ch for tc, ch in TYPE1 if t >= tc)
        if typed:
            x0 = cx - bw0 * s / 2 + 60 * s
            sz = int(round(64 * s)); f = fnt(SANS, sz); ty = cy - 64 * s * 0.62
            put_text(cv, typed, x0, ty, sz, (0.94, 0.92, 0.87), SANS, op=fade, shadow=0)   # 整串画，标点位置才对
            for i, ch in enumerate(typed):
                if ch in "轻蔑戏谑":
                    put_text(cv, ch, x0 + f.getlength(typed[:i]), ty, sz, tuple(AMBER), SANS, op=fade, shadow=0)
            x = x0 + f.getlength(typed)
            if up < 0.5:
                place(cv, L(np.ones((int(70 * s), 4, 3), np.float32) * 0.94, np.ones((int(70 * s), 4), np.float32)),
                      x + 6, cy - 35 * s, op=fade * (1 - up * 2))


@functools.lru_cache(maxsize=256)
def box_layer(w, lit):
    h = 170; S = 1
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    d.rounded_rectangle((0, 0, w - 1, h - 1), min(30, w // 2), fill=(36, 34, 32, 250),
                        outline=(255, 205, 130, 255) if lit else (240, 168, 72, 220), width=4 if lit else 3)
    return rgba(im)


QM_RECT = (120, 160, 1240, 698)
LEFT = (80, 150, 860, 700); RIGHT = (980, 150, 860, 700)


def rect_lerp(a, b, q):
    return tuple(lerp(x, y, q) for x, y in zip(a, b))


def beat_remake(cv, t):
    """44.45–52.81：AI 复刻片；47.34 起左右对比。"""
    if t < 44.55 or t >= 53.40:
        return
    rise = eo(prog(t, 44.62, 45.05))
    mv = eio(prog(t, T_FANGUAN, T_FANGUAN + 0.46))
    out = eio(prog(t, T_YINWEI, T_YINWEI + 0.45))
    # 右（AI 复刻）
    if t < T_FANGUAN:
        src = (t - 44.62)
    else:
        src = (t - T_FANGUAN) * 0.92
    fr = RR("qm").get(max(0.0, src))
    x, y, w, h = rect_lerp(QM_RECT, RIGHT, mv)
    x += 300 * out
    img = cover(fr, w, h, 0.5, lerp(0.5, 0.3, mv), lerp(1.0, 1.15, mv))
    draw_panel(cv, img, x, y + 70 * (1 - rise), r=22, border=0.25, op=rise * (1 - out), dim=lerp(1.0, 0.92, mv))
    lab_o = rise * (1 - mv)
    put_text(cv, "AI 复刻", x + 30, y + 22, 56, tuple(CREAM), SANSB, op=lab_o, shadow=0.8)
    for s, t0, xx, yy in [("刻板", T_KEBAN, 1460, 160), ("僵硬", T_JIANGYING, 1640, 340)]:
        o, k = stamp(t, t0, 0.24, 0.25)
        o *= 1 - eio(prog(t, T_FANGUAN, T_FANGUAN + 0.25))
        if o > 0:
            put_text(cv, s, xx, yy, 150, tuple(GREY), SERIF, vertical=True, op=o, s_=k)
    if mv <= 0:
        return
    lo = eo(prog(t, T_FANGUAN + 0.15, T_FANGUAN + 0.45)) * (1 - eio(prog(t, T_YINWEI, T_YINWEI + 0.3)))
    put_text(cv, "AI 只写了“轻蔑”", RIGHT[0] + 20 + 300 * out, 52, 64, tuple(GREY), SANSB, op=lo)
    if t >= T_FANGUAN + 0.4:
        put_text(cv, "轻蔑", RIGHT[0] + 30 + 300 * out, RIGHT[1] + RIGHT[3] - 160, 110, tuple(GREY), SERIF,
                 op=eo(prog(t, T_FANGUAN + 0.4, T_FANGUAN + 0.7)) * (1 - out), shadow=0.9)


def left_src(t):
    cur = (None, 2.00 + (t - T_FANGUAN))          # 开头：B 段“十”
    for i, (s, t0, s0) in enumerate(KW):
        if t >= t0:
            cur = (i, s0 + (t - t0))
    if cur[0] == 3:
        return cur[0], min(cur[1], 10.40)
    return cur


def beat_compare(cv, t):
    """47.34–53.40：左原片（每个词切到对应表情），52.81 起放大成全屏，53.37 定格。"""
    if t < T_FANGUAN or t >= 53.40:
        return cv
    k, src = left_src(t)
    fr8 = RR("cd").get(src)
    full = eio(prog(t, T_YINWEI, T_YINWEI + 0.50))
    if full >= 1:
        return f32(fr8)
    sl = eo(prog(t, T_FANGUAN, T_FANGUAN + 0.46))
    x, y, w, h = rect_lerp(LEFT, (0, 0, W, H), full)
    x += -980 * (1 - sl)
    img = cover(fr8, w, h, 0.5, lerp(0.35, 0.5, full), lerp(1.15, 1.0, full))
    # 左下压暗（给关键词）
    if full < 1:
        yy = np.linspace(0, 1, img.shape[0], dtype=np.float32)[:, None, None]
        img = img * (1 - 0.6 * np.clip((yy - 0.45) / 0.55, 0, 1) * (1 - full))
    draw_panel(cv, img, x, y, r=int(22 * (1 - full)), amber=1.0 - full, border=0, op=sl, shadow=0.55 * (1 - full))
    lo = eo(prog(t, T_FANGUAN + 0.15, T_FANGUAN + 0.45)) * (1 - eio(prog(t, T_YINWEI, T_YINWEI + 0.3)))
    put_text(cv, "原片", LEFT[0] + 20, 52, 64, tuple(AMBER), SANSB, op=lo)
    # 关键词
    kf = 1 - eio(prog(t, T_YINWEI, T_YINWEI + 0.3))
    if k is not None and kf > 0:
        s, t0, _ = KW[k]
        o, sc = stamp(t, t0, 0.2, 0.22)
        put_text(cv, s, x + 30, y + h - 175, 130, tuple(AMBER), SERIF, op=o * kf, s_=sc, glow=0.3, shadow=0.9)
        if k > 0:
            prev = " · ".join(KW[j][0] for j in range(k))
            put_text(cv, prev, x + 36, y + h - 245, 56, tuple(CREAM), SANSB, op=kf * 0.95, shadow=0.9)
    return cv


def beat_judge(cv, t):
    """53.37–57.10：原片定格 → 墨从眼睛长出变成插画 → 人物左移，身后画出天平。"""
    if t < 53.40 or t >= 57.30:
        return cv
    SRC_F = 10.40
    real = f32(cd_still(SRC_F))
    dx = -380 * eio(prog(t, 54.30, 54.80))
    sp = prog(t, 53.45, 54.30)

    def extra(c):
        po = eo(prog(t, 54.45, 54.95))
        if po > 0:
            til = eback(prog(t, T_ZHENGYI, T_ZHENGYI + 0.55), 1.4) if t >= T_ZHENGYI else 0.0
            sc = scale_layer(til)
            place_c(c, sc, 1240, 430 - 24 * (1 - po), op=po)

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
    # 56.45 起：拉远，变成一张纸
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


def beat_page(cv, t):
    """57.30–64.15：剧本页（翻过来），批注逐条写出，刻度尺；63.76 滑出。"""
    if t < 57.30 or t >= 64.20:
        return
    flip = eio(prog(t, 57.30, 57.50))
    outp = eio(prog(t, T_DAN, T_DAN + 0.32))
    x, y = PG[0] - 420 * outp, PG[1]
    op = 1 - outp
    lab = eo(prog(t, T_KAIPAI, T_KAIPAI + 0.3))
    if flip < 1:
        page_at(cv, x, y, op, label=False, sx=flip)
        return
    if outp > 0:
        page_at(cv, x, y, op, label=True, gauge=True)
    else:
        page_at(cv, x, y, 1.0, label=False)
        if lab > 0:
            place(cv, page_label(), x + 60 - 4, y + 356 - 4, op=lab)
        for i, q in enumerate(QS):
            fr = prog(t, T_Q[i], T_Q[i] + 0.42)
            text_wipe(cv, q, x + 60, y + Q_Y[i], 72, INKC, eio(fr), SERIF, shadow=0)
        g = eo(prog(t, T_JIFEN, T_JIFEN + 0.25))
        if g > 0:
            draw_gauge(cv, x, y, 6.0 * eio(prog(t, T_JIFEN + 0.05, T_JIFEN + 0.50)), g)
    # 左侧“情绪动机”
    o, k = stamp(t, T_DONGJI, 0.24, 0.2)
    o *= 1 - outp
    if o > 0:
        put_text(cv, "情绪动机", 110, 120, 110, tuple(AMBER), SERIF, vertical=True, op=o, s_=k, glow=0.2)


@functools.lru_cache(maxsize=1)
def page_label():
    S = 2; f = fnt(SANSB, 52 * S); w = int(f.getlength("开拍前想清楚：") / S) + 10
    im = Image.new("RGBA", (w * S, 80 * S), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    d.text((4 * S, 4 * S), "开拍前想清楚：", font=f, fill=(160, 100, 30, 255))
    return rgba(im.resize((w, 80), Image.LANCZOS))


def beat_chat1(cv, t):
    """63.90–69.80：对话界面，“哭得很大声” → AI 回一段哭到最大值的视频，表演幅度拉满。"""
    if t < 64.02 or t >= 69.80:
        return
    pin = eo(prog(t, 64.02, 64.42)); pout = eio(prog(t, T_KEZAN, T_KEZAN + 0.40))   # 剧本页先走，窗口再进
    dx, dy = 420 * pout, 60 * (1 - pin)
    op = pin * (1 - pout)
    chat_at(cv, dx, dy, op)
    X, Y = CH[0] + dx, CH[1] + dy
    # 输入框里打字
    sent = eio(prog(t, T_SEND, T_SEND + 0.25))
    typed = "".join(ch for tc, ch in TYPE2 if t >= tc)
    if t < T_SEND + 0.25:
        tx = X + 80
        put_text(cv, typed, tx, Y + IN_Y + 18, 56, (0.94, 0.92, 0.87), SANS, op=op * (1 - sent), shadow=0)
        cw = fnt(SANS, 56).getlength(typed)
        place(cv, L(np.ones((62, 4, 3), np.float32) * 0.94, np.ones((62, 4), np.float32)), tx + cw + 6, Y + IN_Y + 22,
              op=op * (1 - sent))
    if sent > 0:
        b = bubble("哭得很大声")
        s = 0.85 + 0.15 * eback(sent)
        place(cv, b, X + CH[2] - 60 - b.w * s, Y + 116, s, op * clamp(sent * 2))
    # AI 正在输入
    if T_SEND + 0.25 <= t:
        place(cv, avatar(), X + 50, Y + 262, op=op * eo(prog(t, T_SEND + 0.25, T_SEND + 0.45)))
    if T_SEND + 0.30 <= t < T_AIJIU:
        for i in range(3):
            ph = 0.5 + 0.5 * math.sin((t - T_SEND) * 7 - i * 0.9)
            place(cv, L(np.ones((14, 14, 3), np.float32) * AMBER * (0.4 + 0.6 * ph), rr_fill(14, 14, 7) * (0.4 + 0.6 * ph)),
                  X + 150 + i * 30, Y + 292, op=op)
    # AI 回的视频
    cin = eo(prog(t, T_AIJIU, T_AIJIU + 0.30))
    if cin > 0:
        fr = RR("cry").get(1.85 + max(0.0, t - T_AIJIU))
        img = cover(fr, 616, 432)
        s = 0.94 + 0.06 * cin
        draw_panel(cv, img, X + 140 + 308 * (1 - s), Y + 244 + 216 * (1 - s), r=18, border=0.2, shadow=0.3, op=op * cin)
    # 表演幅度条
    mo = eo(prog(t, T_AIJIU + 0.1, T_AIJIU + 0.4))
    if mo > 0:
        gx, gy = X + 860, Y + 244
        put_text(cv, "演到几分", gx, gy - 8, 56, tuple(CREAM), SANSB, op=op * mo)
        lvl = 10 * eio(prog(t, 67.95, T_MAX))
        for k in range(10):
            on = clamp(lvl - k)
            col = AMBER if k < 8 else RED
            base = np.full((28, 300, 3), 0.22, np.float32)
            seg = base * (1 - on) + col * on
            place(cv, L(seg * rr_fill(300, 28, 6)[..., None], rr_fill(300, 28, 6)), gx, gy + 412 - k * 36, op=op * mo)
        o, k_ = stamp(t, T_MAX, 0.22, 0.3)
        if o > 0:
            put_text(cv, "拉满", gx + 330, gy + 70, 80, tuple(RED), SERIF, op=op * o, s_=k_)


def beat_blank(cv, t):
    """69.45–72.55：回到剧本页，答案栏空着，浮出大问号。"""
    if t < 69.45 or t >= 72.55:
        return
    pin = eo(prog(t, 69.45, 69.88)); pout = eio(prog(t, T_AI, T_AI + 0.40))
    x = PG[0] - 420 * (1 - pin) - 420 * pout
    op = pin * (1 - pout)
    page_at(cv, x, PG[1], op, label=True, blanks=True)
    qo = eo(prog(t, T_NAXIANG, T_NAXIANG + 0.45))
    qs = 1 - 0.7 * eio(prog(t, T_AI, T_AI + 0.22))
    qo *= 1 - eio(prog(t, T_AI, T_AI + 0.22))
    if qo > 0:
        bob = 8 * math.sin((t - T_NAXIANG) * 2.2)
        put_text(cv, "？", 1720, 430 + 30 * (1 - eo(prog(t, T_NAXIANG, T_NAXIANG + 0.45))) + bob, 300, tuple(AMBER), SERIF,
                 anchor="mm", op=qo, s_=qs, glow=0.3)


def beat_chat2(cv, t):
    """72.25–82.30：对话窗口回来 → 丢剧本 → AI 先吃透剧情、推导心理、再设计表演 → 变成 SKILL.md。"""
    if t < 72.25 or t >= 82.32:
        return
    pin = eo(prog(t, 72.25, 72.68))
    mo = eio(prog(t, T_ZHEYE, T_ZHEYE + 0.30))     # 窗口先退，文档后进，不叠在一起
    dx = 420 * (1 - pin)
    s = 1 - 0.17 * mo
    op = pin * (1 - mo)
    glow = eo(prog(t, T_DIU, T_DIU + 0.3)) * (1 - eio(prog(t, T_RANG, T_RANG + 0.3)))
    chat_at(cv, dx, 0, op, glow, s)
    X0, Y0 = CH[0] + dx + CH[2] * (1 - s) / 2, CH[1] + CH[3] * (1 - s) / 2

    def P(x, y):
        return X0 + x * s, Y0 + y * s

    # 头像 + 无所不知的 AI
    ax, ay = P(50, 120)
    place(cv, avatar(), ax, ay, s, op)
    pulse = prog(t, T_WUSUO, T_WUSUO + 0.6)
    if 0 < pulse < 1:
        rl = ring_layer(36, 3)
        place_c(cv, rl, ax + 36 * s, ay + 36 * s, s * (1 + 0.9 * eo(pulse)), op * (1 - pulse))
    bounce = 1 + 0.08 * math.sin(math.pi * prog(t, T_AIYA, T_AIYA + 0.25))
    nx, ny = P(130, 122)
    text_wipe(cv, "无所不知的 AI", nx, ny, int(round(60 * s * bounce)), CREAM, eio(prog(t, T_WUSUO, T_WUSUO + 0.45)), SANSB, op=op)
    # 剧本附件落进输入框
    send = eio(prog(t, T_RANG, T_RANG + 0.40))
    for i, (lab, stack, t0) in enumerate([("片段", False, T_PIANDUAN), ("一整集", True, T_ZHENGJI)]):
        p = prog(t, t0, t0 + 0.38)
        if p <= 0:
            continue
        c = attach_card(lab, stack)
        x, y = P(80 + i * 340, IN_Y - 190)
        y -= 260 * (1 - eback(p, 1.2)) * s
        # 发送后移到右上（用户消息）
        tx, ty = P(CH[2] - 60 - 2 * 340 + i * 340 + 16, 112)
        x = lerp(x, tx, send); y = lerp(y, ty, send)
        place(cv, c, x, y, s * (1 - 0.1 * send), op * clamp(p * 3))
    # AI 回复三步
    for i, (s_txt, t0) in enumerate(zip(["吃透剧情", "推导人物心理过程", "设计表演"], T_STEPS)):
        fr = prog(t, t0, t0 + 0.40)
        if fr <= 0:
            continue
        lx, ly = P(200, 300 + i * 130)
        if i < 2:
            check_mark(cv, lx - 80 * s, ly + 16 * s, prog(t, t0 + 0.1, t0 + 0.4), op)
        else:
            for j in range(3):
                ph = 0.55 + 0.45 * math.sin((t - t0) * 5 - j * 0.9)
                place(cv, L(np.ones((12, 12, 3), np.float32) * AMBER * ph, rr_fill(12, 12, 6) * ph),
                      lx - 82 * s + j * 22 * s, ly + 40 * s, s, op)
        col = CREAM if i < 2 else AMBER
        text_wipe(cv, s_txt, lx, ly, int(round(80 * s)), col, eio(fr), SERIF, op=op)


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
        # 高亮：第1步（行 2–3）、第2步（行 4–5）；第3步起压暗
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


# ------------------------------------------------------------------ 合成
def frame(t):
    cv = np.ascontiguousarray(background(t))
    cv = beat_title(cv, t)
    cv = beat_story(cv, t)
    prompt_box(cv, t)
    cv = beat_compare(cv, t)
    beat_remake(cv, t)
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
    name = "第1版"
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
