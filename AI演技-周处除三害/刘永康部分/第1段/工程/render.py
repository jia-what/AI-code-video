"""第1段（0:00–0:23.0）渲染工程：1920×1080 / 60fps，无声。

用法：
  python3 render.py               # 4 进程并行渲染全段，拼接，生成口播预览
  python3 render.py --still 3.5   # 渲染单帧到 ../检查/still_3.500.png
  python3 render.py --sheet       # 每 0.5 秒一帧的接触表（检查用）
时间全部对齐 ../../口播时间码.json（音频 0 秒 = 本段 0 秒）。
"""
import os, sys, math, json, subprocess, functools
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
SEG = os.path.dirname(HERE)                              # 第1段
PART = os.path.dirname(SEG)                              # 刘永康部分
ROOT = os.path.dirname(PART)                             # AI演技-周处除三害
SRC = os.path.join(ROOT, "素材包")
W, H, FPS = 1920, 1080, 60
T_END = 23.0
NFR = int(round(T_END * FPS))

AMBER = np.array([240, 168, 72], np.float32) / 255
CREAM = np.array([243, 236, 222], np.float32) / 255
GREY = np.array([150, 145, 140], np.float32) / 255
SERIF = "/usr/share/fonts/opentype/noto/NotoSerifCJK-Black.ttc"
SANS = "/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc"
SANSB = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"

# ------------------------------------------------------------------ 口播卡点（秒）
T_QING, T_WEI, T_BU, T_JING, T_QI = 2.14, 3.36, 4.26, 5.32, 6.26
T_XIJIE, T_CENGCI = 8.12, 8.90
T_XUEHUI, T_JIEXIA, T_SANZHAO = 9.44, 10.06, 10.80
T_BUGUAN = 11.42
T_XI, T_NU, T_AI, T_JU = 12.00, 12.26, 12.92, 13.62
T_NAYI, T_NIDE = 14.42, 15.58
T_CHEDI, T_GAOBIE, T_JIANGYING, T_SULIAO = 16.66, 17.08, 17.40, 17.86
T_ZHUANYE = 18.52
T_DIAN, T_ZAN, T_SHOU, T_CANG, T_KAIJIANG = 21.52, 21.68, 21.88, 21.98, 22.40


# ------------------------------------------------------------------ 缓动
def clamp(x, a=0.0, b=1.0):
    return a if x < a else b if x > b else x


def prog(t, a, b):
    return clamp((t - a) / (b - a)) if b > a else float(t >= a)


def eo(x):  # ease out cubic
    x = clamp(x); return 1 - (1 - x) ** 3


def eio(x):  # ease in-out cubic
    x = clamp(x); return 4 * x ** 3 if x < 0.5 else 1 - (-2 * x + 2) ** 3 / 2


def eback(x, k=1.3):  # 轻微回弹
    x = clamp(x); c3 = k + 1; return 1 + c3 * (x - 1) ** 3 + k * (x - 1) ** 2


def lerp(a, b, x):
    return a + (b - a) * x


# ------------------------------------------------------------------ 视频读取（按时间顺序流式解码）
def probe(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=r_frame_rate:format=duration", "-of", "json", path],
                         capture_output=True, text=True, check=True).stdout
    j = json.loads(out)
    n, d = j["streams"][0]["r_frame_rate"].split("/")
    return float(n) / float(d), float(j["format"]["duration"])


class Reader:
    def __init__(self, path, w, h, pre=""):
        self.path, self.w, self.h, self.pre = path, w, h, pre
        self.fps, self.dur = probe(path)
        self.proc = None; self.cur = None

    def _open(self, t):
        if self.proc:
            self.proc.kill(); self.proc.wait()
        vf = (self.pre + "," if self.pre else "") + f"scale={self.w}:{self.h}:flags=lanczos"
        self.proc = subprocess.Popen(["ffmpeg", "-v", "error", "-ss", f"{t:.4f}", "-i", self.path, "-vf", vf,
                                      "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        self.t0, self.k, self.cur = t, -1, None

    def get(self, t):
        t = clamp(t, 0.0, self.dur - 1.5 / self.fps)
        tgt = None if self.proc is None else int(round((t - self.t0) * self.fps))
        if tgt is None or tgt < self.k or tgt - self.k > self.fps * 0.75:
            self._open(t); tgt = 0
        n = self.w * self.h * 3
        while self.k < tgt:
            buf = self.proc.stdout.read(n)
            if len(buf) < n:
                break
            self.cur = np.frombuffer(buf, np.uint8).reshape(self.h, self.w, 3); self.k += 1
        return self.cur


READERS = {}


def R(name):
    if name not in READERS:
        s = lambda p: os.path.join(SRC, p)
        cd_pre = "crop=iw:ih*0.76:0:0,crop=ih*16/9:ih"          # 去掉原片硬字幕后裁回 16:9
        spec = {
            "bg": (s("动态灰场背景.mp4"), 1920, 1080, ""),
            "cd": (s("倒计时原片/倒计时原片-1.mov"), 1920, 1080, cd_pre),
            "cd_card": (s("倒计时原片/倒计时原片-1.mov"), 960, 540, cd_pre),
            "e0": (s("开头的5个情绪片段/轻蔑-1(1).mov"), 1388, 780, ""),
            "e1": (s("开头的5个情绪片段/委屈-1.mov"), 1388, 780, ""),
            "e2": (s("开头的5个情绪片段/不舍-1.mov"), 1388, 780, ""),
            "e3": (s("开头的5个情绪片段/惊恐-1.mov"), 1388, 780, ""),
            "e4": (s("开头的5个情绪片段/期待-1.mov"), 1388, 780, ""),
            "cry": (s("案例-哭的程度/仰头抽泣-1.mov"), 960, 540, ""),
            "white": (s("资产演示/白衣服.mp4"), 960, 540, ""),
            "red": (s("资产演示/红衣服.mp4"), 960, 540, ""),
            "xi": (os.path.join(ROOT, "喜怒哀惧/喜.mp4"), 1920, 1080, ""),
            "nu": (os.path.join(ROOT, "喜怒哀惧/怒.mp4"), 1920, 1080, ""),
            "ai": (os.path.join(ROOT, "喜怒哀惧/哀.mp4"), 1920, 1080, ""),
            "ju": (os.path.join(ROOT, "喜怒哀惧/惧.mp4"), 1920, 1080, ""),
        }[name]
        READERS[name] = Reader(*spec)
    return READERS[name]


# ------------------------------------------------------------------ 图层与合成（预乘 alpha，float32 0..1）
class L:
    __slots__ = ("p", "a")

    def __init__(self, p, a):
        self.p, self.a = p, a

    @property
    def w(self): return self.a.shape[1]

    @property
    def h(self): return self.a.shape[0]


def place(cv, lay, x, y, s=1.0, op=1.0):
    if lay is None or op <= 0.003 or s <= 0.01:
        return
    h, w = lay.a.shape
    if abs(s - 1) < 1e-6 and abs(x - round(x)) < 1e-4 and abs(y - round(y)) < 1e-4:
        xi, yi = int(round(x)), int(round(y))
        X0, Y0, X1, Y1 = max(0, xi), max(0, yi), min(W, xi + w), min(H, yi + h)
        if X1 <= X0 or Y1 <= Y0:
            return
        sx, sy = X0 - xi, Y0 - yi
        P = lay.p[sy:sy + Y1 - Y0, sx:sx + X1 - X0]; A = lay.a[sy:sy + Y1 - Y0, sx:sx + X1 - X0]
    else:
        X0, Y0 = max(0, int(math.floor(x))), max(0, int(math.floor(y)))
        X1, Y1 = min(W, int(math.ceil(x + w * s))), min(H, int(math.ceil(y + h * s)))
        if X1 <= X0 or Y1 <= Y0:
            return
        M = np.float32([[s, 0, x - X0], [0, s, y - Y0]])
        P = cv2.warpAffine(lay.p, M, (X1 - X0, Y1 - Y0), flags=cv2.INTER_LINEAR)
        A = cv2.warpAffine(lay.a, M, (X1 - X0, Y1 - Y0), flags=cv2.INTER_LINEAR)
    reg = cv[Y0:Y1, X0:X1]
    if op < 1:
        P = P * op; A = A * op
    reg *= (1 - A)[..., None]
    reg += P


def place_c(cv, lay, cx, cy, s=1.0, op=1.0):
    place(cv, lay, cx - lay.w * s / 2, cy - lay.h * s / 2, s, op)


@functools.lru_cache(maxsize=48)
def sdf_rrect(w, h, r):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32) + 0.5
    qx = np.abs(xx - w / 2) - (w / 2 - r); qy = np.abs(yy - h / 2) - (h / 2 - r)
    return np.sqrt(np.maximum(qx, 0) ** 2 + np.maximum(qy, 0) ** 2) + np.minimum(np.maximum(qx, qy), 0) - r


def rr_fill(w, h, r):
    return np.clip(0.5 - sdf_rrect(w, h, r), 0, 1).astype(np.float32)


def rr_ring(w, h, r, bw):
    sd = sdf_rrect(w, h, r)
    return (np.clip(0.5 - sd, 0, 1) - np.clip(0.5 - (sd + bw), 0, 1)).astype(np.float32)


@functools.lru_cache(maxsize=48)
def shadow_alpha(w, h, r, blur=26):
    q = 4
    pad = blur * 2
    sw, sh = (w + 2 * pad) // q, (h + 2 * pad) // q
    m = np.zeros((sh, sw), np.float32)
    cv2.rectangle(m, (pad // q, pad // q), ((pad + w) // q, (pad + h) // q), 1.0, -1)
    m = cv2.GaussianBlur(m, (0, 0), blur / q)
    return cv2.resize(m, (w + 2 * pad, h + 2 * pad), interpolation=cv2.INTER_LINEAR), pad


def draw_panel(cv, img, x, y, r=18, op=1.0, dim=1.0, border=0.16, border_col=None, bw=2, shadow=0.55,
               amber=0.0):
    """img: float32 h×w×3。amber: 琥珀描边强度 0..1。"""
    h, w = img.shape[:2]
    if w < 4 or h < 4 or op <= 0.003:
        return
    r = min(r, w // 2, h // 2)
    if shadow > 0:
        sa, pad = shadow_alpha(w, h, r)
        place(cv, L(np.zeros(sa.shape + (3,), np.float32), sa * shadow), x - pad, y - pad + 16, op=op)
    m = rr_fill(w, h, r)
    place(cv, L(img * (dim * m)[..., None], m), x, y, op=op)
    if border > 0:
        ring = rr_ring(w, h, r, bw)
        col = np.ones(3, np.float32) if border_col is None else border_col
        place(cv, L(ring[..., None] * col * border, ring * border), x, y, op=op)
    if amber > 0.003:
        ring = rr_ring(w, h, r, 4)
        place(cv, L(ring[..., None] * AMBER * amber, ring * amber), x, y, op=op)


def cover(img, tw, th, cx=0.5, cy=0.5, zoom=1.0):
    """把 uint8 帧按 cover 方式缩放裁切到 tw×th，返回 float32。"""
    tw, th = int(round(tw)), int(round(th))
    ih, iw = img.shape[:2]
    s = max(tw / iw, th / ih) * zoom
    if s < 0.75:
        f = s / 0.9
        img = cv2.resize(img, (max(1, int(iw * f)), max(1, int(ih * f))), interpolation=cv2.INTER_AREA)
        ih, iw = img.shape[:2]; s = max(tw / iw, th / ih) * zoom
    x0 = (iw - tw / s) * cx; y0 = (ih - th / s) * cy
    M = np.float32([[s, 0, -x0 * s], [0, s, -y0 * s]])
    out = cv2.warpAffine(img, M, (tw, th), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return out.astype(np.float32) / 255


# ------------------------------------------------------------------ 文字
@functools.lru_cache(maxsize=None)
def fnt(path, size):
    return ImageFont.truetype(path, size, index=2 if path.endswith(".ttc") else 0)


@functools.lru_cache(maxsize=256)
def text(s, size, color=tuple(AMBER), path=SERIF, vertical=False, gap=0.04, glow=0.0, shadow=0.55):
    """返回 (Layer, pad)。文字左上角 = (pad, pad)。"""
    f = fnt(path, size)
    if vertical:
        tw, th = int(size * 1.05), int(size * (1 + gap) * len(s))
    else:
        tw, th = int(math.ceil(f.getlength(s))) + 2, int(size * 1.22)
    pad = int(size * 0.35) + 10
    im = Image.new("L", (tw + 2 * pad, th + 2 * pad), 0)
    d = ImageDraw.Draw(im)
    if vertical:
        for i, ch in enumerate(s):
            d.text((pad + tw / 2, pad + i * size * (1 + gap)), ch, font=f, fill=255, anchor="mt")
    else:
        d.text((pad, pad + size * 0.08), s, font=f, fill=255, anchor="lt")
    a = np.asarray(im, np.float32) / 255
    col = np.array(color, np.float32)
    P = a[..., None] * col
    A = a.copy()
    if shadow > 0:  # 柔和投影，保证在亮画面上也读得清
        sh = cv2.GaussianBlur(a, (0, 0), size * 0.05 + 2) * shadow
        sh = np.roll(np.roll(sh, int(size * 0.03) + 1, 0), int(size * 0.02), 1)
        P = P + 0 * sh[..., None]; A = A + sh * (1 - A)
    if glow > 0:
        g = cv2.GaussianBlur(a, (0, 0), size * 0.10 + 2) * glow
        P = P + col * g[..., None] * (1 - A)[..., None]; A = A + g * (1 - A)
    return L(P.astype(np.float32), A.astype(np.float32)), pad


def put_text(cv, s, x, y, size, color=tuple(AMBER), path=SERIF, vertical=False, op=1.0, s_=1.0, glow=0.0,
             anchor="lt", shadow=0.55):
    lay, pad = text(s, size, tuple(float(c) for c in color), path, vertical, 0.04, glow, shadow)
    tw, th = lay.w - 2 * pad, lay.h - 2 * pad
    if anchor == "mm":
        x -= tw * s_ / 2; y -= th * s_ / 2
    elif anchor == "mt":
        x -= tw * s_ / 2
    cx, cy = x + tw * s_ / 2, y + th * s_ / 2  # 绕文字中心缩放
    place(cv, lay, cx - lay.w * s_ / 2, cy - lay.h * s_ / 2, s_, op)
    return tw, th


# ------------------------------------------------------------------ 线条
def line_layer(pts, width, color=AMBER, glow=0.0):
    """在全帧上画折线（抗锯齿），返回裁好的 Layer 和左上角。"""
    pts = np.array(pts, np.float32)
    pad = int(width * 3 + 20 + glow * 30)
    x0, y0 = pts.min(0) - pad; x1, y1 = pts.max(0) + pad
    w, h = int(x1 - x0) + 1, int(y1 - y0) + 1
    q = 4
    m = np.zeros((h, w), np.uint8)
    p = ((pts - [x0, y0]) * (1 << q)).astype(np.int32)
    cv2.polylines(m, [p], False, 255, int(width), cv2.LINE_AA, shift=q)
    a = m.astype(np.float32) / 255
    A = a.copy(); P = a[..., None] * color
    if glow > 0:
        g = cv2.GaussianBlur(a, (0, 0), width * 2.5 + 4) * glow
        P = P + color * g[..., None] * (1 - A)[..., None]; A = A + g * (1 - A)
    return L(P.astype(np.float32), A.astype(np.float32)), x0, y0


def draw_line(cv, pts, width=4, color=AMBER, op=1.0, glow=0.0):
    lay, x0, y0 = line_layer(pts, width, color, glow)
    place(cv, lay, int(x0), int(y0), op=op)


def brackets(cv, box, p, L_=46, w=5, op=1.0):
    """四角框，p 控制臂长从 0 长到 L_。"""
    if p <= 0:
        return
    x0, y0, x1, y1 = box
    l = L_ * eo(p)
    for (px, py, sx, sy) in [(x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1)]:
        draw_line(cv, [(px + sx * l, py), (px, py), (px, py + sy * l)], w, AMBER, op, glow=0.35)


# ------------------------------------------------------------------ 字符画（代码化）
ASCII = " .:-=+*#%@"
CELL = 14


@functools.lru_cache(maxsize=1)
def glyph_atlas():
    f = ImageFont.truetype(MONO, CELL + 3)
    tiles = []
    for ch in ASCII:
        im = Image.new("L", (CELL, CELL), 0)
        ImageDraw.Draw(im).text((CELL / 2, CELL / 2), ch, font=f, fill=255, anchor="mm")
        tiles.append(np.asarray(im, np.float32) / 255)
    return np.stack(tiles)


def ascii_img(img):
    h, w = img.shape[:2]
    gh, gw = h // CELL + 1, w // CELL + 1
    g = cv2.resize(cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY), (gw, gh),
                   interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    g = np.clip((g - 0.12) / 0.75, 0, 1)
    lv = np.minimum((g * (len(ASCII) - 1) + 0.5).astype(int), len(ASCII) - 1)
    at = glyph_atlas()[lv]                                         # gh,gw,C,C
    a = at.transpose(0, 2, 1, 3).reshape(gh * CELL, gw * CELL)[:h, :w]
    bright = cv2.resize(0.35 + 0.65 * g, (gw * CELL, gh * CELL), interpolation=cv2.INTER_NEAREST)[:h, :w]
    base = np.ones((h, w, 3), np.float32) * np.array([14, 14, 16], np.float32) / 255
    return base * (1 - a[..., None]) + (a * bright)[..., None] * AMBER


# ------------------------------------------------------------------ 代码编辑器
KEY = (0.62, 0.64, 0.70); STR = (0.93, 0.78, 0.55); PUN = (0.75, 0.75, 0.75)
EDIT_LINES = [[("name", KEY), (": ", PUN), ("陈桂林·演技", STR)],
              [("from", KEY), (": ", PUN), ("《周处除三害》", STR)],
              [("emotions", KEY), (":", PUN)]]
EDIT_W, EDIT_H = 660, 470


@functools.lru_cache(maxsize=64)
def editor_img(nchars, cursor_on):
    w, h = EDIT_W, EDIT_H
    S = 2
    im = Image.new("RGBA", (w * S, h * S), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((0, 0, w * S - 1, h * S - 1), 22 * S, fill=(20, 21, 24, 240), outline=(255, 255, 255, 44), width=2 * S)
    d.rounded_rectangle((0, 0, w * S - 1, 74 * S), 22 * S, fill=(33, 34, 38, 255))
    d.rectangle((0, 50 * S, w * S - 1, 74 * S), fill=(33, 34, 38, 255))
    for i, c in enumerate([(236, 95, 90), (240, 190, 80), (98, 200, 110)]):
        d.ellipse(((26 + i * 34) * S, 27 * S, (46 + i * 34) * S, 47 * S), fill=c + (255,))
    d.text((150 * S, 37 * S), "陈桂林.skill", font=fnt(SANSB, 38 * S), fill=(243, 236, 222, 255), anchor="lm")
    fy = 112
    left = nchars
    cx = cy = None
    for i, segs in enumerate(EDIT_LINES):
        d.text((30 * S, (fy + 30) * S), f"{i + 1}", font=fnt(MONO, 28 * S), fill=(105, 105, 110, 255), anchor="lm")
        xx = 76
        for txt, col in segs:
            shown = txt[:max(0, left)]; left -= len(txt)
            if shown:
                f = fnt(SANS, 46 * S)
                d.text((xx * S, (fy + 30) * S), shown, font=f, fill=tuple(int(c * 255) for c in col) + (255,), anchor="lm")
                xx += d.textlength(shown, font=f) / S
        if left <= 0 and cx is None:
            cx, cy = xx, fy
        if left <= 0 and i >= len(EDIT_LINES) - 1:
            pass
        fy += 92
        if left <= 0:
            break
    if cx is None:
        cx, cy = xx, fy - 92
    if cursor_on:
        d.rectangle(((cx + 6) * S, (cy + 6) * S, (cx + 26) * S, (cy + 56) * S), fill=(240, 168, 72, 255))
    im = im.resize((w, h), Image.LANCZOS)
    a = np.asarray(im, np.float32) / 255
    return L(a[..., :3] * a[..., 3:4], a[..., 3].copy())


EDIT_TOTAL = sum(len(t) for line in EDIT_LINES for t, _ in line)


# ------------------------------------------------------------------ 图标、鼠标、文档
def _icon_layer(kind, lit, size=300):
    S = 3
    im = Image.new("RGBA", (size * S, size * S), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    c = size * S / 2
    rr = (size / 2 - 6) * S
    amber = (240, 168, 72, 255); dark = (30, 24, 18, 255)
    d.ellipse((c - rr, c - rr, c + rr, c + rr), fill=amber if lit else (38, 37, 36, 235), outline=amber, width=4 * S)
    col = dark if lit else amber
    s = size * S * 0.55
    if kind == "thumb":
        cx, cy = c + s * 0.04, c + s * 0.02
        d.rounded_rectangle((cx - s * 0.52, cy - s * 0.05, cx - s * 0.30, cy + s * 0.55), int(s * 0.05), fill=col)
        d.rounded_rectangle((cx - s * 0.24, cy - s * 0.06, cx + s * 0.48, cy + s * 0.55), int(s * 0.12), fill=col)
        d.polygon([(cx - s * 0.24, cy + 0.04 * s), (cx - s * 0.06, cy - s * 0.52), (cx + s * 0.12, cy - s * 0.47),
                   (cx + s * 0.06, cy - s * 0.02)], fill=col)
    else:
        pts = []
        for k in range(10):
            rad = s * 0.52 if k % 2 == 0 else s * 0.22
            ang = -math.pi / 2 + k * math.pi / 5
            pts.append((c + rad * math.cos(ang), c + 0.03 * s + rad * math.sin(ang)))
        d.polygon(pts, fill=col)
    im = im.resize((size, size), Image.LANCZOS)
    a = np.asarray(im, np.float32) / 255
    return L(a[..., :3] * a[..., 3:4], a[..., 3].copy())


ICONS = {}


def icon(kind, lit):
    k = (kind, lit)
    if k not in ICONS:
        ICONS[k] = _icon_layer(kind, lit)
    return ICONS[k]


@functools.lru_cache(maxsize=1)
def cursor_layer():
    S = 4
    pts = [(0, 0), (0, 110), (30, 82), (52, 128), (72, 118), (50, 74), (88, 70)]
    im = Image.new("RGBA", (110 * S, 150 * S), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.polygon([((x + 6) * S, (y + 6) * S) for x, y in pts], fill=(250, 250, 250, 255), outline=(20, 20, 20, 255))
    d.line([((x + 6) * S, (y + 6) * S) for x, y in pts + [pts[0]]], fill=(20, 20, 20, 255), width=3 * S)
    im = im.resize((110, 150), Image.LANCZOS)
    a = np.asarray(im, np.float32) / 255
    return L(a[..., :3] * a[..., 3:4], a[..., 3].copy())


SKILL_TITLE = "专业演员级演技 SKILL.md"
SKILL_BODY = open(os.path.join(HERE, "skill_正文.txt"), encoding="utf-8").read().strip().splitlines()
DOC_W, DOC_H, DOC_HEAD = 1240, 790, 150


@functools.lru_cache(maxsize=1)
def doc_layers():
    S = 2
    lh = 70
    body_h = 40 + lh * len(SKILL_BODY) + 60
    body = Image.new("RGBA", (DOC_W * S, body_h * S), (244, 238, 226, 255))
    d = ImageDraw.Draw(body)
    y = 30
    for line in SKILL_BODY:
        if line.startswith("## "):
            d.text((60 * S, y * S), line[3:], font=fnt(SANSB, 46 * S), fill=(170, 112, 40, 255))
        elif line.strip():
            d.text((60 * S, y * S), line, font=fnt(SANS, 42 * S), fill=(62, 55, 48, 255))
        y += lh
    body = body.resize((DOC_W, body_h), Image.LANCZOS)
    head = Image.new("RGBA", (DOC_W * S, DOC_HEAD * S), (244, 238, 226, 255))
    d = ImageDraw.Draw(head)
    d.text((60 * S, 40 * S), SKILL_TITLE, font=fnt(SERIF, 70 * S), fill=(40, 34, 28, 255))
    d.line((60 * S, 138 * S, (DOC_W - 60) * S, 138 * S), fill=(200, 160, 100, 255), width=3 * S)
    head = head.resize((DOC_W, DOC_HEAD), Image.LANCZOS)
    f = lambda im: np.asarray(im.convert("RGB"), np.float32) / 255
    return f(head), f(body)


@functools.lru_cache(maxsize=1)
def tag_layer():
    S = 3
    w, h = 320, 124
    im = Image.new("RGBA", (w * S, h * S), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((0, 0, w * S - 1, h * S - 1), 62 * S, fill=(240, 168, 72, 255))
    d.text((w * S / 2, h * S / 2), "免费领取", font=fnt(SANSB, 58 * S), fill=(30, 24, 18, 255), anchor="mm")
    im = im.rotate(7, expand=True, resample=Image.BICUBIC).resize(((w + 40), (h + 40)), Image.LANCZOS)
    a = np.asarray(im, np.float32) / 255
    return L(a[..., :3] * a[..., 3:4], a[..., 3].copy())


# ------------------------------------------------------------------ 塑料壳
@functools.lru_cache(maxsize=4)
def film_sheen(w, h):
    """塑料膜上一道固定的斜向反光，让人看出“盖着一层壳”。"""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    d = (xx * 0.55 + yy) - h * 0.55
    return (np.exp(-(d / (h * 0.16)) ** 2) * 0.16 + np.exp(-((d + h * 0.42) / (h * 0.05)) ** 2) * 0.10)[..., None]


def plastic(img):
    """AI 塑料皮肤：皮肤区域强磨皮（保留轮廓），降饱和，提亮，加蜡质高光，再盖一层光面膜。"""
    h, w = img.shape[:2]
    u8 = (img * 255).astype(np.uint8)
    ycc = cv2.cvtColor(u8, cv2.COLOR_RGB2YCrCb)
    skin = ((ycc[..., 1] > 136) & (ycc[..., 1] < 178) & (ycc[..., 2] > 82) & (ycc[..., 2] < 128)).astype(np.float32)
    skin = cv2.GaussianBlur(skin, (0, 0), 5)[..., None]
    sm = u8
    for _ in range(3):
        sm = cv2.bilateralFilter(sm, 11, 45, 9)
    sm = sm.astype(np.float32) / 255
    s = img * (1 - skin) + sm * skin
    lum = cv2.cvtColor(s, cv2.COLOR_RGB2GRAY)
    grey = lum[..., None]
    s = s * (1 - 0.35 * skin) + grey * (0.35 * skin)                  # 皮肤降饱和
    s = s + (np.array([1.0, 0.93, 0.92], np.float32) - s) * 0.16 * skin  # 偏粉白的“美颜”底色
    spec = np.clip((cv2.GaussianBlur(lum, (0, 0), 3) - 0.58) * 3.0, 0, 1)[..., None] * skin * 0.5
    s = s + spec
    s = s + film_sheen(w, h)
    return np.clip(s, 0, 1)


# ------------------------------------------------------------------ 布局常量
ACC_X0, ACC_X1, ACC_Y, ACC_H, ACC_GAP, ACC_BIG = 80, 1840, 100, 780, 16, 880
ACC_SMALL = (ACC_X1 - ACC_X0 - ACC_BIG - ACC_GAP * 4) / 4
EMO = ["轻蔑", "委屈", "不舍", "惊恐", "期待"]
EMO_T = [T_QING, T_WEI, T_BU, T_JING, T_QI]
EMO_IN = [0.25, 1.10, 1.00, 1.30, 1.46]       # 每段素材在“念到这个词”那一刻的入点
QI_FREEZE = 3.10                               # 期待：停在眯眼笑那一帧
FC = (500.0, 420.0)                            # 期待大面板的推镜中心（面板坐标）
EYE_BOX = (360, 270, 700, 372); MOUTH_BOX = (400, 478, 662, 578)
QI_PANEL = (90, 100, 1000, 780)
QI_DX = 370                                    # “细节”阶段面板居中，念“层次”时左移回 90

CARD_W, CARD_H, CARD_GAP, CARD_Y = 540, 770, 50, 95
CARD_X0 = (W - CARD_W * 3 - CARD_GAP * 2) // 2
CARD_T = [T_XUEHUI, T_JIEXIA, T_SANZHAO]
CARD_TITLE = ["理解动机", "表演公式", "资产质量"]

XNAH = [("喜", "xi", T_XI, 3.20, 0.5, "R"), ("怒", "nu", T_NU, 2.00, 0.5, "R"),
        ("哀", "ai", T_AI, 2.30, 0.5, "R"), ("惧", "ju", T_JU, 1.50, 0.5, "R")]
GRID = [(90, 100), (970, 100), (90, 500), (970, 500)]
CELL_W, CELL_H = 860, 380
BIG = (90, 100, 1360, 780)


@functools.lru_cache(maxsize=4)
def side_grad(side, width=760, strength=0.72):
    x = np.arange(W, dtype=np.float32)
    d = (W - x) if side == "R" else (x + 1)
    a = np.clip(1 - d / width, 0, 1) ** 1.6 * strength
    A = np.repeat(a[None, :], H, 0)
    return L(np.zeros((H, W, 3), np.float32), A.astype(np.float32))


def left_grad(w, h, width=280, strength=0.6):
    x = np.arange(w, dtype=np.float32)
    a = np.clip(1 - x / width, 0, 1) ** 1.4 * strength
    return L(np.zeros((h, w, 3), np.float32), np.repeat(a[None, :], h, 0).astype(np.float32))


# ------------------------------------------------------------------ 各拍
def beat_open(cv, t):
    """0–2.4：原片冷开场 → 收成面板 → 字符扫描 + 编辑器打字 → 退场。"""
    if t >= 2.45:
        return
    fr = R("cd").get(12.0 + t)
    k = eio(prog(t, 1.18, 1.58))
    px, py, pw, ph = QI_PANEL[0], 110, 1060, 720
    x, y = lerp(0, px, k), lerp(0, py, k)
    w, h = lerp(W, pw, k), lerp(H, ph, k)
    ex = eio(prog(t, 2.02, 2.40))                 # 退场
    x -= 140 * ex
    op = 1 - ex
    img = cover(fr, w, h, cx=0.5, cy=0.3)
    sc = prog(t, 1.52, 2.02)                       # 扫描线
    if sc > 0:
        sy = int(img.shape[0] * eio(sc))
        if sy > 0:
            img[:sy] = ascii_img(img)[:sy]
    draw_panel(cv, img, x, y, r=int(18 * k), op=op, border=0.16 * k, shadow=0.55 * k)
    if 0 < sc < 1:
        sy = y + img.shape[0] * eio(sc)
        draw_line(cv, [(x, sy), (x + img.shape[1], sy)], 4, AMBER, op, glow=0.8)
    # 编辑器
    ein = eo(prog(t, 1.24, 1.62))
    if ein > 0:
        n = int(clamp((t - 1.30) / 0.66) * EDIT_TOTAL)
        cur = (int(t * 4) % 2 == 0) or n < EDIT_TOTAL
        lay = editor_img(n, cur)
        exr = eio(prog(t, 2.02, 2.40))
        ex_x = 1190 + (1 - ein) * 120 + 140 * exr
        sa, pad = shadow_alpha(EDIT_W, EDIT_H, 22)
        place(cv, L(np.zeros(sa.shape + (3,), np.float32), sa * 0.6), ex_x - pad, 230 - pad + 16, op=ein * (1 - exr))
        place(cv, lay, ex_x, 230, op=ein * (1 - exr))


def acc_focus(t):
    f = np.zeros(5, np.float32)
    f[0] = 1.0
    for i in range(1, 5):
        p = eio(prog(t, EMO_T[i] - 0.06, EMO_T[i] + 0.30))
        if p > 0:
            f = f * (1 - p); f[i] += p
    return f


def emo_src(i, t):
    s = t - EMO_T[i] + EMO_IN[i]
    if i == 4:
        s = min(s, QI_FREEZE)
    return s


def beat_accordion(cv, t):
    """2.0–7.4：五种情绪手风琴面板。"""
    if t < 2.0 or t >= 7.40:
        return
    f = acc_focus(t)
    widths = ACC_SMALL + (ACC_BIG - ACC_SMALL) * f
    xs = ACC_X0 + np.concatenate([[0], np.cumsum(widths + ACC_GAP)[:-1]])
    tr = eio(prog(t, 6.95, 7.40))                 # 过渡到“细节/层次”：期待面板接管，其余退场
    for i in range(5):
        ent = eo(prog(t, 2.0 + i * 0.05, 2.40 + i * 0.05))
        if ent <= 0:
            continue
        w = widths[i]; x = xs[i]; y = ACC_Y + 70 * (1 - ent)
        op = ent
        if i == 4 and tr > 0:
            x = lerp(x, QI_PANEL[0] + QI_DX, tr); w = lerp(w, QI_PANEL[2], tr)
        elif tr > 0:
            x -= 160 * tr; op *= 1 - tr
        if op <= 0.003:
            continue
        fr = R(f"e{i}").get(emo_src(i, t))
        wi = int(round(w))
        cx0 = (fr.shape[1] - wi) / 2
        img = fr[:, int(cx0):int(cx0) + wi].astype(np.float32) / 255 if wi > 0 else None
        if img is None or img.shape[1] < 4:
            continue
        dim = 0.42 + 0.58 * f[i] if tr <= 0 else (0.42 + 0.58 * f[i]) * (1 - tr) + tr * (1 if i == 4 else 0.42)
        draw_panel(cv, img, x, y, op=op, dim=dim, shadow=0.55 * max(f[i], 0.3), amber=f[i] * (1 - tr) if i != 4 else f[i] * (1 - tr))
        # 焦点面板：左侧压暗 + 竖排大字
        if f[i] > 0.02:
            place(cv, left_grad(wi, ACC_H), x, y, op=op * f[i] * (1 - tr))
            big_op = eo(clamp((f[i] - 0.55) / 0.45))
            put_text(cv, EMO[i], x + 46, y + 120 + 30 * (1 - big_op), 200, AMBER, vertical=True,
                     op=op * big_op * (1 - tr), glow=0.35)
        lab = clamp((0.45 - f[i]) / 0.45) * (1 - tr)
        if lab > 0.02 and w > 120:
            put_text(cv, EMO[i], x + w / 2, y + ACC_H - 150, 58, tuple(CREAM * 0.86), vertical=True, op=op * lab,
                     anchor="mt")


def qi_zoom(t):
    return 1 + 0.12 * eio(prog(t, 7.45, 9.30))


def qi_to_screen(u, v, t, ox=0.0):
    z = qi_zoom(t)
    return QI_PANEL[0] + ox + (u - FC[0]) * z + FC[0], QI_PANEL[1] + (v - FC[1]) * z + FC[1]


def beat_detail(cv, t):
    """7.4–9.6：期待大面板推镜，“细节”角框，“层次”三级台阶。"""
    if t < 7.40 or t > 9.62:
        return
    ex = eio(prog(t, 9.26, 9.58)); op = 1 - ex
    dx = QI_DX * (1 - eio(prog(t, T_CENGCI - 0.28, T_CENGCI + 0.16)))
    sox = -160 * ex                                 # 台阶部分的退场偏移
    ox = sox + dx
    fr = R("e4").get(emo_src(4, t))
    z = qi_zoom(t)
    pw, ph = QI_PANEL[2], QI_PANEL[3]
    # 面板内容：以 FC 为中心放大 z 倍
    sw, sh = pw / z, ph / z
    sx0 = 194 + FC[0] - FC[0] / z; sy0 = FC[1] - FC[1] / z
    M = np.float32([[z, 0, -sx0 * z], [0, z, -sy0 * z]])
    img = cv2.warpAffine(fr, M, (pw, ph), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32) / 255
    draw_panel(cv, img, QI_PANEL[0] + ox, QI_PANEL[1], op=op, amber=0.0)
    # 细节
    for box, t0 in [(EYE_BOX, T_XIJIE), (MOUTH_BOX, T_XIJIE + 0.16)]:
        p = prog(t, t0, t0 + 0.32)
        if p > 0:
            a = qi_to_screen(box[0], box[1], t, ox); b = qi_to_screen(box[2], box[3], t, ox)
            brackets(cv, (a[0], a[1], b[0], b[1]), p, op=op)
    pe = eo(prog(t, T_XIJIE + 0.05, T_XIJIE + 0.40))
    if pe > 0:
        ex_, ey_ = qi_to_screen(EYE_BOX[2], EYE_BOX[1], t, ox)
        put_text(cv, "细节", ex_ + 26, ey_ - 6 + 16 * (1 - pe), 72, AMBER, op=op * pe, glow=0.3)
    # 层次：三级台阶
    srcs = [0.05, 1.55, QI_FREEZE]
    sx, sy = 1190 + sox, 852
    pts = [(sx - 20, sy)]
    for k in range(3):
        p = eo(prog(t, T_CENGCI + k * 0.17, T_CENGCI + k * 0.17 + 0.36))
        if p <= 0:
            break
        px, py = sx + k * 212, sy - 214 - k * 196
        th = thumb_e4(k)
        draw_panel(cv, th, px, py + 40 * (1 - p), r=14, op=op * p, dim=0.62 + 0.19 * k, amber=0.9 if k == 2 else 0.0)
        pts += [(px - 6, py + 214), (px + 206, py + 214)]
    if len(pts) > 1:
        draw_line(cv, pts, 5, AMBER, op * eo(prog(t, T_CENGCI, T_CENGCI + 0.3)), glow=0.3)
    pc = eo(prog(t, T_CENGCI, T_CENGCI + 0.40))
    if pc > 0:
        put_text(cv, "层次", 1200 + sox, 130 + 20 * (1 - pc), 120, AMBER, vertical=True, op=op * pc, glow=0.35)


@functools.lru_cache(maxsize=3)
def thumb_e4(k):
    srcs = [0.05, 1.55, QI_FREEZE]
    r = Reader(os.path.join(SRC, "开头的5个情绪片段/期待-1.mov"), 1388, 780)
    fr = r.get(srcs[k]).copy()
    r.proc.kill()
    return cover(fr, 206, 206, cx=0.5, cy=0.28, zoom=1.55)


def card_content(k, t):
    iw, ih = CARD_W - 24, 470
    lt = t - CARD_T[k]
    if k == 0:
        return cover(R("cd_card").get(2.0 + max(0, lt)), iw, ih, cx=0.5, cy=0.3, zoom=1.15)
    if k == 1:
        return cover(R("cry").get(0.5 + max(0, lt)), iw, ih, cx=0.5, cy=0.25, zoom=1.1)
    hw = iw // 2
    a = cover(R("white").get(1.0 + max(0, lt)), hw, ih, cx=0.45, cy=0.3, zoom=1.05)
    b = cover(R("red").get(1.0 + max(0, lt)), iw - hw, ih, cx=0.45, cy=0.3, zoom=1.05)
    out = np.concatenate([a, b], 1)
    out[:, hw - 2:hw + 2] = AMBER
    return out


@functools.lru_cache(maxsize=6)
def card_base(k, lit):
    w, h = CARD_W, CARD_H
    S = 2
    im = Image.new("RGBA", (w * S, h * S), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((0, 0, w * S - 1, h * S - 1), 26 * S, fill=(26, 25, 24, 246))
    d.text((40 * S, 512 * S), "第" + "一二三"[k] + "招", font=fnt(SANS, 56 * S),
           fill=(240, 168, 72, 255) if lit else (190, 184, 175, 255))
    d.text((40 * S, 600 * S), CARD_TITLE[k], font=fnt(SERIF, 104 * S), fill=(243, 236, 222, 255) if lit else (222, 216, 205, 255))
    im = im.resize((w, h), Image.LANCZOS)
    a = np.asarray(im, np.float32) / 255
    return L(a[..., :3] * a[..., 3:4], a[..., 3].copy())


def beat_cards(cv, t):
    """9.4–11.7：三张招式卡依次发出，卡内素材在播。"""
    if t < T_XUEHUI - 0.02 or t >= T_XI:
        return
    ex = eio(prog(t, 11.28, 11.66))
    for k in range(3):
        p = eo(prog(t, CARD_T[k] - 0.04, CARD_T[k] + 0.40))
        if p <= 0:
            continue
        nxt = eio(prog(t, CARD_T[k + 1] - 0.04, CARD_T[k + 1] + 0.30)) if k < 2 else 0.0
        lit = eio(prog(t, CARD_T[k], CARD_T[k] + 0.3))
        dim = 1 - 0.22 * nxt
        x = CARD_X0 + k * (CARD_W + CARD_GAP)
        y = CARD_Y + 64 * (1 - p) - (22 * lit if k == 2 else 0)
        # 退场：向中心收拢
        s = 1 - 0.14 * ex
        cxs = W / 2 + (x + CARD_W / 2 - W / 2) * s
        cys = H / 2 - 40 + (y + CARD_H / 2 - H / 2 + 40) * s
        X, Y = cxs - CARD_W * s / 2, cys - CARD_H * s / 2
        op = p * (1 - ex)
        sa, pad = shadow_alpha(CARD_W, CARD_H, 26)
        place(cv, L(np.zeros(sa.shape + (3,), np.float32), sa * 0.6), X - pad * s, Y - pad * s + 18, s, op)
        base = card_base(k, k == 2 and lit > 0.5)
        place(cv, L(base.p * dim, base.a), X, Y, s, op)
        img = card_content(k, t) * dim
        m = rr_fill(img.shape[1], img.shape[0], 18)
        place(cv, L(img * m[..., None], m), X + 12 * s, Y + 12 * s, s, op)
        ring = rr_ring(CARD_W, CARD_H, 26, 2)
        place(cv, L(ring[..., None] * AMBER * 0.4, ring * 0.4), X, Y, s, op)
        if k == 2:
            ring4 = rr_ring(CARD_W, CARD_H, 26, 4)
            place(cv, L(ring4[..., None] * AMBER * lit, ring4 * lit), X, Y, s, op)
    # “不管是”：四个字先在画面中央出现，占位
    pi = eo(prog(t, T_BUGUAN + 0.02, T_BUGUAN + 0.36))
    if pi > 0:
        for i, ch in enumerate("喜怒哀惧"):
            put_text(cv, ch, W / 2 + (i - 1.5) * 230, 420 + 30 * (1 - pi), 170, tuple(GREY), anchor="mm",
                     op=pi * 0.9)


def beat_xnah(cv, t):
    """12.0–14.9：喜怒哀惧 全屏快切。"""
    if t < T_XI or t >= T_NAYI + 0.42:
        return
    idx = 3
    for i, (_, _, t0, _, _, _) in enumerate(XNAH):
        if t >= t0:
            idx = i
    ch, rn, t0, inp, cx, side = XNAH[idx]
    shrink = eio(prog(t, T_NAYI, T_NAYI + 0.42))      # 惧 → 缩进右下格
    fr = R(rn).get(inp + (t - t0))
    gx, gy = GRID[3]
    x, y = lerp(0, gx, shrink), lerp(0, gy, shrink)
    w, h = lerp(W, CELL_W, shrink), lerp(H, CELL_H, shrink)
    img = cover(fr, w, h, cx=cx, cy=0.35)
    if shrink <= 0:
        cv[:] = img
    else:
        draw_panel(cv, img, x, y, r=int(16 * shrink), border=0, shadow=0.5 * shrink)
    fo = 1 - prog(t, T_NAYI, T_NAYI + 0.18)
    if fo > 0:
        place(cv, side_grad(side), 0, 0, op=fo)
        a = prog(t, t0, t0 + 0.12)
        bx = 1450 if side == "R" else 80
        put_text(cv, ch, bx + 210, 150 + 210, 420, AMBER, anchor="mm", s_=1.06 - 0.06 * eo(a), op=fo * eo(a), glow=0.3)
        for i, c in enumerate("喜怒哀惧"):
            col = AMBER if i == idx else (CREAM * 0.9 if i < idx else GREY * 0.8)
            put_text(cv, c, (1480 if side == "R" else 110) + i * 88, 712, 64, tuple(col), op=fo)


def beat_grid(cv, t):
    """14.4–18.6：四格 → 喜 放大成大面板 → 塑料壳 → 揭膜“告别”。"""
    if t < T_NAYI + 0.05 or t > 18.66:
        return
    ex = eio(prog(t, 18.28, 18.62)); ox = -160 * ex; oex = 1 - ex
    big = eio(prog(t, 15.38, 15.85))
    for i, (ch, rn, _, _, cx, _) in enumerate(XNAH):
        if i == 3 and big <= 0:
            continue  # 惧格由 beat_xnah 负责（直到它落位）
        if i == 3:
            ip = 1.0
        else:
            ip = eo(prog(t, T_NAYI + 0.08 + i * 0.06, T_NAYI + 0.46 + i * 0.06))
        if ip <= 0:
            continue
        gx, gy = GRID[i]
        src = (t - T_NAYI) if i < 3 else (XNAH[3][3] + t - T_JU)
        fr = R(rn).get(src)
        if i == 0:
            x, y = lerp(gx, BIG[0], big) + ox, lerp(gy, BIG[1], big)
            w, h = lerp(CELL_W, BIG[2], big), lerp(CELL_H, BIG[3], big)
            img = cover(fr, w, h, cx=lerp(0.5, 0.40, big), cy=0.35)
            pl = eio(prog(t, 15.62, 15.98))
            if pl > 0:
                fake = plastic(img)
                hh, ww = img.shape[:2]
                peel = eo(prog(t, T_GAOBIE - 0.02, 17.86))
                yy, xx = np.mgrid[0:hh, 0:ww].astype(np.float32)
                k = 0.62
                c = -40 + peel * (ww + hh * k + 260)
                dd = (xx + yy * k) - c                      # <0：已揭开（真实）
                keep = np.clip(dd / 2.5 + 0.5, 0, 1) * pl   # 塑料壳遮罩
                mix = img * (1 - keep[..., None]) + fake * keep[..., None]
                if 0 < peel < 1:
                    band = np.clip(1 - np.abs(dd - 55) / 55, 0, 1) * (dd > 0)
                    sheen = (0.16 * band + 0.55 * np.clip(1 - np.abs(dd) / 3.0, 0, 1))[..., None]
                    mix = mix * (1 - sheen) + 0.96 * sheen
                img = mix
            draw_panel(cv, img, x, y, op=ip * oex)
            if big < 0.5:
                put_text(cv, ch, x + 30, y + h - 110, 76, AMBER, op=ip * (1 - big * 2), glow=0.3)
        else:
            op = ip * (1 - big)
            if op <= 0.003:
                continue
            s = 0.97 + 0.03 * ip - 0.05 * big
            img = cover(fr, CELL_W, CELL_H, cx=cx, cy=0.35)
            cxp, cyp = gx + CELL_W / 2, gy + CELL_H / 2
            sa, pad = shadow_alpha(CELL_W, CELL_H, 16)
            place(cv, L(np.zeros(sa.shape + (3,), np.float32), sa * 0.5), cxp - (CELL_W / 2 + pad) * s,
                  cyp - (CELL_H / 2 + pad) * s + 14, s, op)
            m = rr_fill(CELL_W, CELL_H, 16)
            place(cv, L(img * m[..., None], m), cxp - CELL_W * s / 2, cyp - CELL_H * s / 2, s, op)
            put_text(cv, ch, cxp - CELL_W * s / 2 + 30, cyp + CELL_H * s / 2 - 110, 76, AMBER, op=op, glow=0.3)
    # 惧格落位后由这里接着画（与 beat_xnah 衔接）
    if big <= 0 and t >= T_NAYI + 0.42:
        ch, rn, _, inp, cx, _ = XNAH[3]
        fr = R(rn).get(inp + t - T_JU)
        img = cover(fr, CELL_W, CELL_H, cx=cx, cy=0.35)
        draw_panel(cv, img, GRID[3][0], GRID[3][1], r=16, border=0, shadow=0.5)
        put_text(cv, ch, GRID[3][0] + 30, GRID[3][1] + CELL_H - 110, 76, AMBER, op=eo(prog(t, T_NAYI + 0.42, T_NAYI + 0.72)), glow=0.3)
    # 右侧文字
    ps = eo(prog(t, T_CHEDI - 0.10, T_CHEDI + 0.30))
    if ps > 0:
        put_text(cv, "塑料感", 1585 + ox, 120 + 24 * (1 - ps), 150, (0.72, 0.70, 0.68), vertical=True, op=ps * oex)
    st = eio(prog(t, T_JIANGYING, T_SULIAO + 0.05))
    if st > 0:
        a, b = (1570 + ox, 130), (1760 + ox, 610)
        draw_line(cv, [a, (lerp(a[0], b[0], st), lerp(a[1], b[1], st))], 10, AMBER, oex, glow=0.4)
    pg = eo(prog(t, T_GAOBIE, T_GAOBIE + 0.35))
    if pg > 0:
        put_text(cv, "告别", 1575 + ox, 660 + 24 * (1 - pg), 124, AMBER, op=pg * oex, glow=0.35)


def beat_doc(cv, t):
    """18.5–21.6：演技 skill 文档。"""
    if t < T_ZHUANYE - 0.1 or t > 21.66:
        return
    p = eo(prog(t, T_ZHUANYE - 0.08, T_ZHUANYE + 0.42))
    ex = eio(prog(t, 21.30, 21.62))
    op = p * (1 - ex)
    s = (0.94 + 0.06 * p) * (1 - 0.04 * ex)
    head, body = doc_layers()
    scroll = eio(prog(t, 19.10, 21.30)) * max(0, body.shape[0] - (DOC_H - DOC_HEAD) + 20)
    page = np.empty((DOC_H, DOC_W, 3), np.float32)
    page[:DOC_HEAD] = head
    bs = int(scroll)
    seg = body[bs:bs + DOC_H - DOC_HEAD]
    page[DOC_HEAD:DOC_HEAD + seg.shape[0]] = seg
    if seg.shape[0] < DOC_H - DOC_HEAD:
        page[DOC_HEAD + seg.shape[0]:] = body[-1:]
    tf = np.clip(1 - (np.arange(60, dtype=np.float32)) / 60, 0, 1)[:, None, None]
    page[DOC_HEAD:DOC_HEAD + 60] = page[DOC_HEAD:DOC_HEAD + 60] * (1 - tf) + head[-1:, :1, :] * tf
    # 底部渐隐，提示还有更多内容
    fade = np.clip((np.arange(DOC_H, dtype=np.float32) - (DOC_H - 110)) / 110, 0, 1)[:, None, None] * 0.55
    page = page * (1 - fade) + np.array([0.80, 0.76, 0.70], np.float32) * fade
    cx, cy = 340 + DOC_W / 2, 70 + DOC_H / 2 + 90 * (1 - p) - 40 * ex
    X, Y = cx - DOC_W * s / 2, cy - DOC_H * s / 2
    sa, pad = shadow_alpha(DOC_W, DOC_H, 20)
    place(cv, L(np.zeros(sa.shape + (3,), np.float32), sa * 0.7), X - pad * s, Y - pad * s + 20, s, op)
    m = rr_fill(DOC_W, DOC_H, 20)
    place(cv, L(page * m[..., None], m), X, Y, s, op)
    pt = prog(t, 19.75, 20.20)
    if pt > 0:
        tg = tag_layer()
        place_c(cv, tg, 1585, 92, s=0.7 + 0.3 * eback(pt, 1.1), op=clamp(pt * 3) * (1 - ex))


def beat_cta(cv, t):
    """21.45–23.0：点赞 / 收藏，金线扫过接下一段。"""
    if t < 21.40:
        return
    p = eo(prog(t, 21.42, 21.72))
    fo = 1 - eio(prog(t, T_KAIJIANG + 0.05, T_KAIJIANG + 0.40))
    btn = [(W / 2 - 230, 420, "thumb", T_ZAN + 0.02), (W / 2 + 230, 420, "star", T_CANG + 0.02)]
    for cx, cy, kind, tc in btn:
        lit = eio(prog(t, tc, tc + 0.12))
        pop = 1 + 0.10 * math.sin(math.pi * prog(t, tc, tc + 0.30))
        s = (0.86 + 0.14 * p) * pop
        place_c(cv, icon(kind, False), cx, cy, s, p * fo * (1 - lit))
        place_c(cv, icon(kind, True), cx, cy, s, p * fo * lit)
    put_text(cv, "点赞", W / 2 - 230, 610, 72, AMBER, anchor="mt", op=p * fo)
    put_text(cv, "收藏", W / 2 + 230, 610, 72, tuple(CREAM), anchor="mt", op=p * fo)
    # 鼠标
    path = [(21.46, (1430, 800)), (T_ZAN - 0.04, (W / 2 - 230 + 30, 440)), (T_SHOU - 0.06, (W / 2 - 230 + 30, 440)),
            (T_CANG - 0.04, (W / 2 + 230 + 30, 440)), (T_KAIJIANG, (W / 2 + 230 + 30, 440)), (T_KAIJIANG + 0.4, (1500, 820))]
    pos = path[0][1]
    for (ta, a), (tb, b) in zip(path, path[1:]):
        if t >= ta:
            q = eio(prog(t, ta, tb)); pos = (lerp(a[0], b[0], q), lerp(a[1], b[1], q))
    press = 1 - 0.12 * max(math.sin(math.pi * prog(t, T_ZAN, T_ZAN + 0.14)), math.sin(math.pi * prog(t, T_CANG, T_CANG + 0.14)))
    cop = eo(prog(t, 21.46, 21.62)) * (1 - prog(t, T_KAIJIANG + 0.15, T_KAIJIANG + 0.45))
    place(cv, cursor_layer(), pos[0], pos[1], press, cop)
    # 金线横扫
    sw = prog(t, T_KAIJIANG, 22.85)
    if sw > 0:
        xe = lerp(-40, W + 40, eio(sw))
        xs = lerp(-40, W * 0.55, eio(prog(t, 22.55, 23.0)))
        draw_line(cv, [(xs, 540), (xe, 540)], 4, AMBER, 1.0, glow=0.9)


BEATS = [beat_open, beat_accordion, beat_detail, beat_cards, beat_xnah, beat_grid, beat_doc, beat_cta]


def frame(t):
    cv = R("bg").get(t).astype(np.float32) / 255
    cv = np.ascontiguousarray(cv)
    for b in BEATS:
        b(cv, t)
    return (np.clip(cv, 0, 1) * 255 + 0.5).astype(np.uint8)


# ------------------------------------------------------------------ 输出
def render_range(a, b, out):
    enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                            "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "15",
                            "-pix_fmt", "yuv420p", "-r", str(FPS), out], stdin=subprocess.PIPE)
    for k in range(a, b):
        enc.stdin.write(frame(k / FPS).tobytes())
        if (k - a) % 60 == 0:
            print(f"[{os.getpid()}] {k}/{b}", flush=True)
    enc.stdin.close(); enc.wait()


def main():
    chk = os.path.join(SEG, "检查"); os.makedirs(chk, exist_ok=True)
    if "--still" in sys.argv:
        for v in sys.argv[sys.argv.index("--still") + 1:]:
            t = float(v)
            Image.fromarray(frame(t)).save(os.path.join(chk, f"still_{t:06.3f}.png"))
        return
    if "--chunk" in sys.argv:
        i, n = int(sys.argv[-2]), int(sys.argv[-1])
        a, b = NFR * i // n, NFR * (i + 1) // n
        render_range(a, b, os.path.join(chk, f"chunk_{i}.mp4"))
        return
    n = 4
    procs = [subprocess.Popen([sys.executable, __file__, "--chunk", str(i), str(n)]) for i in range(n)]
    for p in procs:
        p.wait()
    lst = os.path.join(chk, "chunks.txt")
    open(lst, "w").write("".join(f"file 'chunk_{i}.mp4'\n" for i in range(n)))
    out = os.path.join(SEG, "第1版.mp4")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", out], check=True)
    vo = os.path.join(ROOT, "我的部分音频.wav")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", out, "-t", str(T_END), "-i", vo, "-map", "0:v", "-map", "1:a",
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest",
                    os.path.join(SEG, "第1版_口播预览.mp4")], check=True)
    print("done", out)


if __name__ == "__main__":
    main()
