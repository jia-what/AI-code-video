"""开头（底片 0–35.6 秒）渲染工程：1920×1080 / 60fps，无声。

底片 = ../底片/开头底片.mp4（用户剪好的版本，4K）。有画面的地方原样保留，只处理：
  ① 1.77–2.45 黑屏：原片“时间差不多啰” → 扫描成人脸网格 → 网格变形成复刻片“轻蔑”的脸 → 复刻片显形
  ② 五个复刻镜头之间的 4 个硬切 → 人脸对齐的叠化（两边脸对准位置/大小后再交叉淡化，像同一个人换了表情）
  ③ 19.83–22.17 黑屏：五个片段汇聚到一个画面，线条标出表情细节，再分出层次
  ④ 28.08–31.08 黑屏：喜怒哀惧四宫格收到左边，右边放“情侣吵架”反面案例，标出僵硬塑料感

用法：
  python3 render.py                 # 4 进程并行渲染，拼接，生成带底片音频的预览
  python3 render.py --still 2.1     # 渲染 2.1 秒那一帧到 ../检查/
"""
import os, sys, math, functools, subprocess
import numpy as np, cv2

HERE = os.path.dirname(os.path.abspath(__file__))
SEG = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import importlib.util
_spec = importlib.util.spec_from_file_location("r2", os.path.join(HERE, "..", "..", "第2段", "工程", "render.py"))
r2 = importlib.util.module_from_spec(_spec); sys.modules["r2"] = r2; _spec.loader.exec_module(r2)
r1 = r2.r1
F = r2.F
import lm
from r2 import (W, H, FPS, L, place, place_c, put_text, draw_panel, rr_fill, fnt, text, draw_line, shadow_alpha,
                clamp, prog, eo, eio, eback, lerp, AMBER, CREAM, GREY, SERIF, SANS, SANSB, Reader, f32, tag, stamp,
                partial, brk, GREY_L, RED, rgba, scaled)

ROOT = r1.ROOT
BASE = lm.BASE
WAV = os.path.join(SEG, "底片", "开头底片.wav")
T_END = 2135 / 60
NFR = 2135

# ------------------------------------------------------------------ 卡点（底片时间，按底片画面和音频核对）
FILM_END = 1.767                     # 原片“时间差不多啰”结束（之后黑屏）
QM_IN = 2.450                        # 复刻片“轻蔑”入点
CUTS = [4.933, 8.350, 12.517, 16.067]  # 轻蔑|委屈|不舍|惊恐|期待 硬切点（每个情绪词都落在切点后 0.1 秒内）
SEG_IN = [2.450] + CUTS              # 每个复刻片在底片里的入点（片段都从 0 秒开始用）
CLIP_LEN = [2.4833, 3.6833, 4.1667, 3.55, 3.7667]
MD = 0.20                            # 叠化半宽：切点前后各 0.2 秒
CV0, CV1 = 19.833, 22.167            # ③ 黑屏
T_XIJIE, T_CENGCI = 20.66, 21.48     # “细节”“层次”
CP0, CP1 = 28.083, 31.083            # ④ 黑屏
T_AIREN, T_DOUJIANG, T_GAOBIE, T_JIANGYING = 28.28, 28.86, 29.62, 29.92
BG_OFF = -12.55                      # 底片里灰场背景 = 背景素材的 (t-12.55) 秒（22.2 / 31.1 两处核对过）

EMO_NAMES = ["轻蔑", "委屈", "不舍", "惊恐", "期待"]

# ------------------------------------------------------------------ 素材
RD = {}


def RR(name):
    if name not in RD:
        spec = {"base": (BASE, W, H, ""), "bg": (r2.P_BG, W, H, ""), "cp": (lm.P_CP, 1280, 720, "")}
        for i, p in enumerate(lm.P_EMO):
            spec[f"e{i}"] = (p, W, H, "")
        RD[name] = Reader(*spec[name])
    return RD[name]


def base(t):
    return f32(RR("base").get(t))


def bg(t):
    return f32(RR("bg").get(clamp(t + BG_OFF, 0, 23.9)))


@functools.lru_cache(maxsize=4)
def base_still(t):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{t:.4f}", "-i", BASE, "-vf", f"scale={W}:{H}:flags=lanczos",
                          "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(H, W, 3).astype(np.float32) / 255


@functools.lru_cache(maxsize=8)
def clip_frames(i, a, b):
    """复刻片 i 的 [a,b) 秒，整段解码进内存（uint8，60fps）。"""
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{a:.4f}", "-i", lm.P_EMO[i], "-t", f"{b - a:.4f}",
                          "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3)


def emo_lm(i, src):
    P = lm.get(f"e{i}")
    return P[int(clamp(round(src * 60), 0, len(P) - 1))]


def face_geo(P):
    """两眼外角 → (中心, 眼距, 角度)。"""
    a, b = P[33], P[263]
    c = (a + b) / 2; v = b - a
    return c, float(np.hypot(*v)), float(math.atan2(v[1], v[0]))


def sim(fr, to):
    (c0, d0, a0), (c1, d1, a1) = fr, to
    s = d1 / d0; ang = a1 - a0
    ca, sa = math.cos(ang) * s, math.sin(ang) * s
    M = np.float32([[ca, -sa, 0], [sa, ca, 0]])
    M[:, 2] = c1 - M[:, :2] @ c0
    return M


def geo_lerp(g0, g1, q):
    return (g0[0] + (g1[0] - g0[0]) * q, math.exp(lerp(math.log(g0[1]), math.log(g1[1]), q)), lerp(g0[2], g1[2], q))


def warp(img, M):
    return cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101)


_ONES = np.ones((H, W), np.float32)


def warp_fill(img, M):
    """缩小时露出的边缘用未变形的原帧补（羽化接缝），不出现镜像边。"""
    out = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    m = cv2.warpAffine(_ONES, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    if m.min() > 0.999:
        return out
    m = cv2.GaussianBlur(cv2.erode(m, np.ones((3, 3), np.uint8), iterations=30), (0, 0), 25)[..., None]
    return out * m + img * (1 - m)


# ------------------------------------------------------------------ 人脸网格
from mediapipe.tasks.python.vision import FaceLandmarksConnections as _FLC
EDGES = np.array([(c.start, c.end) for c in _FLC.FACE_LANDMARKS_TESSELATION], np.int32)
CONT = [F.BROW_L, F.BROW_R, F.EYE_L, F.EYE_R, F.LIPS]
OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149,
        150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109, 10]


def draw_mesh(cv, P, op, xmax=None, line_op=0.32, pt_op=0.9, col=AMBER):
    """人脸网格：细三角网 + 关键点 + 五官轮廓。xmax：只画 x < xmax 的部分（扫描线左侧）。"""
    if op <= 0.003:
        return
    S = 4
    m = np.zeros((H, W), np.uint8); k = np.zeros((H, W), np.uint8)
    keep = np.ones(len(P), bool) if xmax is None else P[:, 0] < xmax
    e = EDGES[keep[EDGES[:, 0]] & keep[EDGES[:, 1]]]
    segs = (P[e] * (1 << S)).astype(np.int32)
    cv2.polylines(m, list(segs), False, 255, 1, cv2.LINE_AA, shift=S)
    for c in CONT + [OVAL]:
        pts = P[c]
        kk = keep[c]
        if kk.all():
            cv2.polylines(k, [(pts * (1 << S)).astype(np.int32)], False, 255, 3, cv2.LINE_AA, shift=S)
    for p in P[keep][::2]:
        cv2.circle(k, (int(p[0] * 16), int(p[1] * 16)), 2 << S, 255, -1, cv2.LINE_AA, shift=S)
    a = m.astype(np.float32) / 255 * line_op + k.astype(np.float32) / 255 * pt_op
    a = np.clip(a, 0, 1)
    g = cv2.GaussianBlur(k.astype(np.float32) / 255, (0, 0), 6) * 0.45
    A = np.clip(a + g * (1 - a), 0, 1) * op
    cv *= (1 - A)[..., None]
    cv += A[..., None] * col


# ------------------------------------------------------------------ ① 1.60–2.66：原片 → 网格 → 复刻片
SCAN0, SCAN1 = 1.55, 1.92            # 扫描线：原片 → 人脸网格
T_SKILL = 1.80                       # 口播 “skill” 起音：SKILL 大字砸下来
FILL0, FILL1 = 2.06, 2.22            # 字里透出复刻片
ZOOM0, ZOOM1 = 2.20, 2.52            # 镜头穿过字母 I，复刻片铺满
FILM_HOLD = 1.750
FILM_END_T = 2.55


def film_lm(t):
    P = lm.get("film")                       # 1.55 起逐帧
    i = int(clamp(round((min(t, FILM_HOLD) - 1.55) * 60), 0, len(P) - 1))
    while i > 0 and np.isnan(P[i, 0, 0]):
        i -= 1
    return P[i]


SK_C = (960, 520)


@functools.lru_cache(maxsize=1)
def skill_mask():
    """SKILL 大字的整帧遮罩 + 穿越点（字母 I 的竖笔中心）。"""
    lay, _ = text("SKILL", 330, (1, 1, 1), SERIF, shadow=0.0)
    m = np.zeros((H, W), np.float32)
    x0, y0 = int(SK_C[0] - lay.w / 2), int(SK_C[1] - lay.h / 2)
    m[y0:y0 + lay.h, x0:x0 + lay.w] = lay.a
    n, lab, st, cen = cv2.connectedComponentsWithStats((m > 0.5).astype(np.uint8))
    comps = sorted(range(1, n), key=lambda k: st[k, cv2.CC_STAT_LEFT])
    big = [k for k in comps if st[k, cv2.CC_STAT_AREA] > 2000]
    ki = big[2]                                                 # S K I L L → 第三个
    ys, xs = np.where(lab == ki)
    yc = int(np.median(ys)); row = xs[ys == yc]
    p = (float((row.min() + row.max()) / 2), float(yc))
    return m, p


def scene_film(t):
    zoom = 1 + 0.035 * eio(prog(t, 1.45, 2.10))                   # 慢推
    cf = face_geo(film_lm(FILM_HOLD))[0]
    Z = np.float32([[zoom, 0, cf[0] * (1 - zoom)], [0, zoom, cf[1] * (1 - zoom)]])
    film = base(t) if t < FILM_HOLD else base_still(FILM_HOLD)
    film = warp(film, Z)
    Pf = film_lm(t) @ Z[:, :2].T + Z[:, 2]
    B = bg(t + 30)                                                # 背景随便取一段（后面接的是实拍）
    xx = np.arange(W, dtype=np.float32)
    sx = lerp(-80, W + 80, eio(prog(t, SCAN0, SCAN1)))            # 扫描线
    mix = np.clip((sx - xx) / 220, 0, 1)                           # 线左侧：原片压暗成背景
    keep = 0.22 * (1 - eio(prog(t, 1.85, 2.10)))
    dark = B * (1 - keep) + film * keep
    cv = film * (1 - mix[None, :, None]) + dark * mix[None, :, None]
    # 网格：扫出来以后，SKILL 砸下来时往后退、变暗
    back = eio(prog(t, T_SKILL, T_SKILL + 0.25))
    gone = eio(prog(t, 2.10, 2.30))
    c = np.array(SK_C, np.float32)
    P = c + (Pf - c) * (1 - 0.12 * back)
    draw_mesh(cv, P, (1 - 0.72 * back) * (1 - gone), xmax=sx if t < SCAN1 else None)
    if -40 < sx < W + 40 and t < SCAN1 + 0.05:                    # 扫描线本体
        band = np.exp(-((xx - sx) / 7) ** 2)[None, :, None] * 0.9 + np.exp(-((xx - sx) / 60) ** 2)[None, :, None] * 0.18
        cv += band * AMBER * (1 - cv)
    if t < T_SKILL:
        return cv
    # SKILL：砸下 → 字里透出复刻片 → 镜头穿过 I
    m0, p = skill_mask()
    o, k = stamp(t, T_SKILL, 0.20, 0.30)
    zq = prog(t, ZOOM0, ZOOM1)
    zs = math.exp(math.log(60.0) * zq ** 2.2)                     # 先慢后快地冲进去
    s = k * zs
    M = np.float32([[s, 0, p[0] * (1 - s)], [0, s, p[1] * (1 - s)]])
    m = cv2.warpAffine(m0, M, (W, H), flags=cv2.INTER_LINEAR) * o
    qm = f32(clip_frames(0, 0.0, 0.1)[0]) if t < QM_IN else base(t)
    f = eio(prog(t, FILL0, FILL1))
    fill = AMBER * (1 - f) + qm * f
    if f < 1:                                                     # 实心琥珀字带一点高光，立体一些
        fill = fill + (1 - f) * 0.10 * np.linspace(1, -0.4, H, dtype=np.float32)[:, None, None]
    glow = cv2.GaussianBlur(m, (0, 0), 14) * (0.55 * (1 - zq))
    cv = cv + (AMBER * glow[..., None]) * (1 - cv)
    cv = cv * (1 - m[..., None]) + fill * m[..., None]
    if f > 0:                                                     # 字边一圈琥珀描边
        edge = np.clip(cv2.GaussianBlur(m, (0, 0), 1.6) - cv2.erode(m, np.ones((7, 7), np.uint8)), 0, 1) * (1 - zq)
        cv = cv * (1 - edge[..., None]) + AMBER * edge[..., None]
    return np.clip(cv, 0, 1)


# ------------------------------------------------------------------ ② 复刻片之间：人脸对齐叠化
def emo_src(i, t):
    return t - SEG_IN[i]


def scene_morph(t, k, kb=None, C=None):
    """切点：A = 片段 k，B = 片段 kb（默认 k+1）。两边各放慢到 0.5 倍补出叠化需要的 0.2 秒。t 与 C 同一时间轴。"""
    kb = k + 1 if kb is None else kb
    C = CUTS[k] if C is None else C
    q = prog(t, C - MD, C + MD)
    sa = CLIP_LEN[k] - MD + (t - (C - MD)) * 0.5
    sb = (t - (C - MD)) * 0.5
    A = f32(RR(f"e{k}").get(min(sa, CLIP_LEN[k] - 1 / 60)))
    B = f32(RR(f"e{kb}").get(sb))
    ga, gb = face_geo(emo_lm(k, sa)), face_geo(emo_lm(kb, sb))
    e = eio(q)
    G = geo_lerp(ga, gb, e)
    A = warp_fill(A, sim(ga, G)); B = warp_fill(B, sim(gb, G))
    a = clamp((e - 0.15) / 0.7)
    a = a * a * (3 - 2 * a)
    return A * (1 - a) + B * a


# ------------------------------------------------------------------ ③ 19.83–22.17：五个片段汇聚 + 表情细节/层次
TILES = [0, 1, 2, 4]                 # 第3版：删掉惊恐，四格
TW, TH, TG = 364, 590, 30
TX0 = (W - (4 * TW + 3 * TG)) // 2
TY = 130
TILE_SRC = [(1.20, 0.30), (2.30, 0.30), (2.60, 0.30), (2.10, 0.30), (3.75, -0.08)]   # (起点, 速度)：慢放；期待接着末帧倒放
CROP_H = 880


def tile_rect(i):
    j = TILES.index(i)
    return (TX0 + j * (TW + TG), TY, TW, TH)


@functools.lru_cache(maxsize=8)
def tile_center(i):
    s0, v = TILE_SRC[i]
    P = lm.get(f"e{i}")
    a, b = sorted([s0, s0 + v * 2.4])
    seg = P[int(a * 60):max(int(b * 60), int(a * 60) + 1)]
    c = np.nanmean(seg[:, [33, 263, 1, 13]], axis=(0, 1))
    return float(c[0]), float(c[1] + 10)


def tile_src(i, t):
    s0, v = TILE_SRC[i]
    return clamp(s0 + v * (t - CV0), 0, CLIP_LEN[i] - 1 / 60)


def tile_frame(i, src):
    s0, v = TILE_SRC[i]
    a, b = sorted([s0, s0 + v * 2.4])
    a = max(0.0, a - 0.05); b = min(CLIP_LEN[i], b + 0.05)
    fr = clip_frames(i, round(a, 3), round(b, 3))
    return fr[int(clamp(round((src - round(a, 3)) * 60), 0, len(fr) - 1))]


def tile_view(img, cx, cy, sw, sh, w, h):
    s = w / sw
    M = np.float32([[s, 0, -(cx - sw / 2) * s], [0, s, -(cy - sh / 2) * s]])
    return cv2.warpAffine(img, M, (int(round(w)), int(round(h))), flags=cv2.INTER_AREA if s < 0.8 else cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REFLECT101).astype(np.float32) / 255, M


def tile_geom(i, t):
    """返回 (目标矩形 x,y,w,h, 源窗口 cx,cy,sw,sh, 不透明度)。"""
    x, y, w, h = tile_rect(i)
    cx, cy = tile_center(i)
    sh = CROP_H
    out = eio(prog(t, 21.86, 22.12))
    if i == 4:                                                       # 期待：满屏缩进第 5 格
        q = eio(prog(t, CV0, CV0 + 0.45))
        X, Y = lerp(0, x, q), lerp(0, y, q); Wd, Hd = lerp(W, w, q), lerp(H, h, q)
        SH = lerp(H, sh, q); SW = SH * Wd / Hd
        CX, CY = lerp(W / 2, cx, q), lerp(H / 2, cy, q)
        op = 1.0
    else:
        j = TILES.index(i)
        q = eo(prog(t, CV0 + 0.08 + 0.09 * (2 - j), CV0 + 0.50 + 0.09 * (2 - j)))
        X, Y, Wd, Hd = x - 260 * (1 - q), y, w, h
        SH, SW, CX, CY = sh, sh * w / h, cx, cy
        op = q
    # 收场：一起缩小、淡出
    s = 1 - 0.06 * out
    X = X + Wd * (1 - s) / 2 + (960 - (X + Wd / 2)) * 0.10 * out; Y = Y + Hd * (1 - s) / 2 - 30 * out
    Wd, Hd = Wd * s, Hd * s
    return (X, Y, Wd, Hd), (CX, CY, SW, SH), op * (1 - out)


def _grow(pts, k, px):
    """轮廓从中心往外撑开一点，线画在五官外沿，不压住眼睛和嘴。"""
    c = pts.mean(0)
    v = pts - c
    n = np.linalg.norm(v, axis=1, keepdims=True) + 1e-6
    return c + v * k + v / n * px


def _smooth(pts, n=2):
    """Chaikin 细分两次，折线变圆滑。"""
    closed = np.allclose(pts[0], pts[-1])
    for _ in range(n):
        a, b = pts[:-1], pts[1:]
        q = np.empty((2 * len(a), 2), np.float32); q[0::2] = a * 0.75 + b * 0.25; q[1::2] = a * 0.25 + b * 0.75
        pts = np.vstack([q, q[:1]]) if closed else np.vstack([pts[:1], q, pts[-1:]])
    return pts


def contour_groups(P):
    d = np.linalg.norm(P[263] - P[33])                     # 眼距，按脸的大小定外撑距离
    brows = [P[F.BROW_L] + [0, -0.06 * d], P[F.BROW_R] + [0, -0.06 * d]]
    eyes = [_grow(P[F.EYE_L], 1.15, 0.05 * d), _grow(P[F.EYE_R], 1.15, 0.05 * d)]
    lips = [_grow(P[F.LIPS], 1.0, 0.045 * d)]
    return [[_smooth(p) for p in g] for g in (brows, eyes, lips)]


def scene_converge(t):
    cv = bg(t)
    for i in TILES:
        j = TILES.index(i)
        (X, Y, Wd, Hd), (CX, CY, SW, SH), op = tile_geom(i, t)
        if op <= 0.003 or Wd < 8:
            continue
        src = tile_src(i, t)
        img, M = tile_view(tile_frame(i, src), CX, CY, SW, SH, Wd, Hd)
        full = Wd > W * 0.9
        draw_panel(cv, img, int(round(X)), int(round(Y)), r=int(lerp(0, 18, clamp((W - Wd) / 400))), op=op,
                   shadow=0.0 if full else 0.5, border=0.0 if full else 0.16)
        P = emo_lm(i, src) @ M[:, :2].T + M[:, 2] + [round(X), round(Y)]
        # 细节：五官轮廓逐个描出来（每格错开一点）
        d0 = T_XIJIE - 0.12 + 0.08 * j
        lay_q = eio(prog(t, T_CENGCI - 0.05 + 0.06 * j, T_CENGCI + 0.40 + 0.06 * j))   # 层次：三组拉开、依次点亮
        for g, grp in enumerate(contour_groups(P)):
            q = eo(prog(t, d0 + 0.10 * g, d0 + 0.10 * g + 0.35))
            if q <= 0:
                continue
            dy = [-7, 0, 5][g] * lay_q
            lit = clamp((t - (T_CENGCI + 0.12 * g + 0.05 * j)) / 0.15)
            col = CREAM * (1 - lit) + AMBER * lit if lay_q > 0 else CREAM
            w_ = 1.7 + 0.3 * lit
            for pts in grp:
                pts = pts + [0, dy]
                draw_line(cv, partial(pts, q), w_, col, op * (0.62 + 0.16 * lit), glow=0.06 + 0.08 * lit)
        # 情绪名
        lab_q = eo(prog(t, CV0 + 0.35 + 0.06 * j, CV0 + 0.65 + 0.06 * j))
        if lab_q > 0 and not full:
            lay = tag(EMO_NAMES[i], False, 52)
            place(cv, lay, X + (Wd - lay.w) / 2, Y + Hd - lay.h - 18, op=op * lab_q)
    # 底部：“细节 · 层次”
    out = eio(prog(t, 21.86, 22.10))
    for s_, t0, cx in [("细节", T_XIJIE, 960 - 130), ("层次", T_CENGCI, 960 + 130)]:
        o, k = stamp(t, t0 - 0.05, 0.24, 0.25)
        if o > 0:
            lay = tag(s_, True, 64)
            place_c(cv, lay, cx, 800 - 30 * out, s=k * (1 - 0.06 * out), op=o * (1 - out))
    return cv


# ------------------------------------------------------------------ ④ 28.08–31.08：四宫格 vs 情侣吵架
GRID_BOX = (88, 98, 1832, 882)                 # 底片 28.07 秒四宫格外框（含四格）
GRID_TILES = [(90, 100, 948, 478), (970, 100, 1828, 478), (90, 500, 948, 878), (970, 500, 1828, 878)]
CPR = (975, 258, 880, 495)                     # 情侣片落位
GRID_TO = (60, 310, 870)                       # 四宫格落位：左上角 x,y、宽


@functools.lru_cache(maxsize=1)
def grid_layer():
    img = base_still(28.07)
    x0, y0, x1, y1 = GRID_BOX
    a = np.zeros((y1 - y0, x1 - x0), np.float32)
    for (a0, b0, a1, b1) in GRID_TILES:
        m = rr_fill(a1 - a0, b1 - b0, 14)
        a[b0 - y0:b1 - y0, a0 - x0:a1 - x0] = np.maximum(a[b0 - y0:b1 - y0, a0 - x0:a1 - x0], m)
    p = img[y0:y1, x0:x1] * a[..., None]
    return L(p.astype(np.float32), a)


def cp_src(t):
    return clamp(t - 24.05, 0, 7.0)


def cp_faces(src):
    P = lm.get("cp")
    i = int(clamp(round(src * 24), 0, len(P) - 1))
    out = []
    for k in range(3):
        Q = P[:, k]
        j = i
        while j > 0 and np.isnan(Q[j, 0, 0]):
            j -= 1
        if np.isnan(Q[j, 0, 0]):
            j = i
            while j < len(Q) - 1 and np.isnan(Q[j, 0, 0]):
                j += 1
        out.append(Q[j])
    return out


def scene_couple(t):
    cv = bg(t)
    gq = eio(prog(t, CP0, CP0 + 0.50))
    out = eio(prog(t, 30.66, 31.04))
    # 四宫格：缩到左边
    g = grid_layer()
    gx0, gy0, gx1, gy1 = GRID_BOX
    s = lerp(1.0, GRID_TO[2] / (gx1 - gx0), gq) * (1 - 0.05 * out)
    X = lerp(gx0, GRID_TO[0], gq); Y = lerp(gy0, GRID_TO[1], gq)
    X += (gx1 - gx0) * (lerp(1.0, GRID_TO[2] / (gx1 - gx0), gq) - s) / 2
    place(cv, g, X, Y - 20 * out, s=s, op=1 - out)
    # 右边：情侣吵架反面案例
    pq = eo(prog(t, CP0 + 0.30, CP0 + 0.78))
    x, y, w, h = CPR
    xo = x + 420 * (1 - pq) + 160 * eio(prog(t, 30.66, 31.04))
    op = pq * (1 - out)
    if op > 0.003:
        src = cp_src(t)
        fr = RR("cp").get(src)
        img = cv2.resize(fr, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        pl = eio(prog(t, T_GAOBIE, T_JIANGYING + 0.2))               # 塑料感加重：降饱和 + 蜡质反光
        if pl > 0:
            img = img * (1 - pl) + r1.plastic(img) * pl
            sweep = prog(t, T_JIANGYING - 0.05, T_JIANGYING + 0.55)    # 一道反光扫过
            if 0 < sweep < 1:
                yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
                d = xx + yy * 0.5 - lerp(-300, w + 300, eio(sweep))
                img = np.clip(img + np.exp(-(d / 60) ** 2)[..., None] * 0.35, 0, 1)
        draw_panel(cv, img, int(xo), y, r=16, op=op, shadow=0.5)
        sc = w / 1280
        faces = cp_faces(src)
        boxes = []
        for k, P in enumerate(faces):
            pts = P * sc + [xo, y]
            x0_, y0_ = np.nanmin(pts, 0); x1_, y1_ = np.nanmax(pts, 0)
            pad = 10
            boxes.append((x0_ - pad, y0_ - pad - 8, x1_ + pad, y1_ + pad))
        for k, bx in enumerate(boxes):                                # “AI 人物”：三张脸框出来
            p = eo(prog(t, T_DOUJIANG - 0.25 + 0.10 * k, T_DOUJIANG + 0.05 + 0.10 * k))
            brk(cv, bx, p, CREAM, 18, 3, op * (1 - 0.3 * pl), glow=0.2)
        for k in range(2):                                            # 三张脸 = 同一个哭法
            p = eo(prog(t, T_GAOBIE - 0.25 + 0.12 * k, T_GAOBIE + 0.05 + 0.12 * k))
            if p <= 0:
                continue
            a, b = boxes[k], boxes[k + 1]
            cx = (a[2] + b[0]) / 2; cy = (a[1] + a[3] + b[1] + b[3]) / 4
            for dy in (-7, 7):
                draw_line(cv, [(cx - 14 * p, cy + dy), (cx + 14 * p, cy + dy)], 4, AMBER, op, glow=0.3)
        o, k = stamp(t, T_JIANGYING, 0.26, 0.28)                       # 僵硬塑料感
        if o > 0:
            lay = big_word("僵硬塑料感")
            place_c(cv, lay, xo + w / 2, y + h - 96, s=k, op=o * op)
    return cv


@functools.lru_cache(maxsize=4)
def big_word(s):
    lay, _ = text(s, 124, tuple(CREAM), SERIF, shadow=0.0)
    ys, xs = np.where(lay.a > 0.02)
    lay = L(lay.p[ys.min():ys.max() + 1, xs.min():xs.max() + 1], lay.a[ys.min():ys.max() + 1, xs.min():xs.max() + 1])
    pad_x, pad_y = 46, 26
    w, h = lay.w + 2 * pad_x, lay.h + 2 * pad_y
    m = rr_fill(w, h, 22) * 0.82
    p = np.zeros((h, w, 3), np.float32) + np.array([0.10, 0.09, 0.085], np.float32) * m[..., None]
    a = m.copy()
    P = p.copy(); A = a.copy()
    sub_a = lay.a; sub_p = lay.p
    P[pad_y:pad_y + lay.h, pad_x:pad_x + lay.w] = sub_p + P[pad_y:pad_y + lay.h, pad_x:pad_x + lay.w] * (1 - sub_a[..., None])
    A[pad_y:pad_y + lay.h, pad_x:pad_x + lay.w] = sub_a + A[pad_y:pad_y + lay.h, pad_x:pad_x + lay.w] * (1 - sub_a)
    ring = r1.rr_ring(w, h, 22, 3)
    P = P * (1 - ring[..., None]) + ring[..., None] * AMBER; A = np.maximum(A, ring)
    return L(P.astype(np.float32), A.astype(np.float32))


# ------------------------------------------------------------------ ⑤ 31.08–34.00：SKILL.md 纸张卡片（参考上一期 1:32 的样式）
SK0, SK1 = 31.06, 34.02                        # 纸张场景（底片时间）
SK_IN = (31.06, 31.32)                         # 从下往上滑进来
SK_OUT = (33.78, 34.02)                        # 往上滑走，露出灰场，接点赞
T_SK_LINE = 31.50                              # “业/演员级”：标题下划线
T_SK_STEP = [32.08, 32.44, 32.80]              # “演技 / skill / 也给大家”：三步依次刷荧光笔
PAPER_COL = np.array([236, 226, 192], np.float32) / 255
INK_D = np.array([30, 25, 20], np.float32) / 255
INK_G = np.array([92, 84, 72], np.float32) / 255
HL = np.array([242, 160, 52], np.float32) / 255
# 第7版：内容换成用户给的 SKILL.md（人物演技提示词写作）。左栏核心理念、克制原则，右栏工作流程五步；三个标题依次刷荧光笔。
SK_DOC = [("title", "专业演员级演技SKILL.md"), ("sub", "人物演技提示词写作：把一段短剧本，写成 AI 视频的人物表演提示词"),
          ("step", "核心理念"), ("item", "先想心，再写脸，最后写身体"), ("item", "情绪是叠加的，不是切换的"),
          ("item", "AI 默认演过头，一切微表情都要克制"),
          ("step", "克制原则（最重要）"), ("item", "默认小幅度：微微、轻轻、一点点"), ("item", "一个时刻只让一两个部位动"),
          ("item", "复合情绪直接点名，不拆脸来写"),
          ("col", ""),
          ("step", "工作流程"), ("item", "第 1 步：读剧本，提取信息"), ("item", "第 2 步：推导心理过程"),
          ("item", "第 3 步：定全局表演设定"), ("item", "第 4 步：逐节拍写"), ("item", "第 5 步：自检")]
SK_STYLE = {"title": (SERIF, 100, INK_D, 126), "sub": (SANS, 44, INK_G, 88), "step": (SERIF, 66, INK_D, 86), "item": (SANS, 46, INK_G, 56)}
SK_COL_X = 1080                                 # 右栏
SK_GAP = 30                                     # 两组之间多空一点
SK_X, SK_Y = 190, 56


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
    """荧光笔一笔：上下边缘抖动、两头不齐的条。"""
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
    """返回 (正文图层们, 荧光笔条们)。坐标都是整帧坐标。"""
    from PIL import Image, ImageDraw
    S = 2
    rows, y = [], SK_Y
    xb, y_col, last = SK_X, None, None
    for kind, s_ in SK_DOC:
        if kind == "col":                                              # 换到右栏，从第一个标题那一行开始
            xb, y, last = SK_COL_X, y_col, None
            continue
        if kind == "step":
            if y_col is None:
                y_col = y
            if last == "item":
                y += SK_GAP
        last = kind
        font, size, col, lh = SK_STYLE[kind]
        f = fnt(font, size * S)
        x = xb + (30 if kind == "item" else 0)
        txt = ("· " + s_) if kind == "item" else s_
        tw = int(f.getlength(txt) / S) + 8
        im = Image.new("L", ((tw + 20) * S, int(size * 1.5) * S), 0)
        ImageDraw.Draw(im).text((4 * S, int(size * 0.18) * S), txt, font=f, fill=255)
        a = np.asarray(im.resize((tw + 20, int(size * 1.5)), Image.LANCZOS), np.float32) / 255
        rng = np.random.default_rng(len(rows) + 3)
        a = a * (0.80 + 0.20 * cv2.GaussianBlur(rng.random(a.shape).astype(np.float32), (0, 0), 0.9))   # 印刷墨的不均匀
        rows.append(dict(kind=kind, x=x, y=y, a=a, col=col, tw=tw, size=size))
        y += lh
    # 荧光笔：标题下划线 + 三个步骤
    hls = []
    t_ = rows[0]
    hls.append(dict(x=t_["x"] - 6, y=t_["y"] + int(t_["size"] * 1.22), w=t_["tw"] + 8, h=14, t=T_SK_LINE, seed=11))
    for k, r in enumerate([r for r in rows if r["kind"] == "step"]):
        hls.append(dict(x=r["x"] - 14, y=r["y"] + int(r["size"] * 0.30), w=r["tw"] + 22, h=int(r["size"] * 1.18),
                        t=T_SK_STEP[k], seed=21 + k))
    for h_ in hls:
        h_["m"] = _ragged(h_["w"], h_["h"], h_["seed"], amp=3.0 if h_["h"] < 20 else 4.5)
    return rows, hls


def paper_frame(t):
    cv = paper_tex().copy()
    rows, hls = paper_doc()
    for h_ in hls:                                                     # 荧光笔在字下面，从左往右刷
        q = eio(prog(t, h_["t"], h_["t"] + 0.30))
        if q <= 0:
            continue
        m = h_["m"].copy(); w = int(h_["w"] * q)
        m[:, w:] = 0
        y0, x0 = h_["y"], h_["x"]
        cv[y0:y0 + m.shape[0], x0:x0 + m.shape[1]] *= 1 - m[..., None] * (1 - HL) * 0.92
    dim = eio(prog(t, T_SK_STEP[0] - 0.10, T_SK_STEP[0] + 0.30))      # 刷荧光笔以后，小字退淡
    for r in rows:
        a = r["a"] * (1 - 0.45 * dim if r["kind"] in ("item", "sub") else 1.0)
        y0, x0 = r["y"], r["x"]
        hh, ww = a.shape
        cv[y0:y0 + hh, x0:x0 + ww] = cv[y0:y0 + hh, x0:x0 + ww] * (1 - a[..., None]) + r["col"] * a[..., None]
    # 慢推（以标题左上为中心）
    z = 1 + 0.02 * eio(prog(t, SK_IN[0], SK_OUT[0]))
    c = (SK_X, SK_Y)
    M = np.float32([[z, 0, c[0] * (1 - z)], [0, z, c[1] * (1 - z)]])
    return cv2.warpAffine(cv, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101)


# ---- 第7版：一整份 SKILL.md 做成一大长条纸，从画面底下升上来、一路往上滚（看着内容很多，不求读完）
SKILL_MD = os.path.join(HERE, "专业级演技SKILL.md")
ST_W = 1500                                     # 长条宽度（居中，两边露灰场）
ST_X = (W - ST_W) // 2
ST_PAD = 100
ST_STY = {  # 字体、字号、颜色、行距倍数、段前距
    "title": (SERIF, 104, INK_D, 1.22, 0), "h1": (SANS, 48, INK_G, 1.4, 6),
    "h2": (SERIF, 72, INK_D, 1.30, 64), "h3": (SERIF, 56, INK_D, 1.35, 34),
    "p": (SANS, 40, INK_G, 1.58, 14), "li": (SANS, 40, INK_G, 1.58, 4), "code": (SANS, 36, INK_G, 1.55, 0),
}
BOLD_FONT = SANSB


def _md_blocks():
    """把 SKILL.md 拆成 (类型, 文本, 缩进)。去掉英文的 frontmatter（name/description），标题用“专业演员级演技SKILL.md”。"""
    lines = open(SKILL_MD, encoding="utf-8").read().splitlines()
    if lines and lines[0].strip() == "---":
        k = lines.index("---", 1); lines = lines[k + 1:]
    out = [("title", "专业演员级演技SKILL.md", 0)]
    code = False
    for ln in lines:
        st = ln.strip()
        if st.startswith("```"):
            code = not code
            out.append(("codeedge", "", 0))
            continue
        if code:
            out.append(("code", ln, 0)); continue
        if not st:
            continue
        if st.startswith("### "):
            out.append(("h3", st[4:], 0))
        elif st.startswith("## "):
            out.append(("h2", st[3:], 0))
        elif st.startswith("# "):
            out.append(("h1", st[2:], 0))
        elif st.startswith("- "):
            ind = (len(ln) - len(ln.lstrip())) // 2
            out.append(("li", "·  " + st[2:], 1 + ind))
        elif st[:2].rstrip(".").isdigit() and st[1:3].startswith(". "):
            out.append(("li", st, 1))
        else:
            out.append(("p", st, 0))
    return out


def _runs(s_):
    """**粗体** → [(文字, 是否粗体)]；去掉反引号。"""
    s_ = s_.replace("`", "")
    parts = s_.split("**")
    return [(t_, i % 2 == 1) for i, t_ in enumerate(parts) if t_]


def _wrap(runs, size, path, maxw):
    fr, fb = fnt(path, size), fnt(BOLD_FONT if path == SANS else path, size)
    lines, cur, w = [], [], 0.0
    for txt, bold in runs:
        f = fb if bold else fr
        for ch in txt:
            cw = f.getlength(ch)
            if w + cw > maxw and cur:
                lines.append(cur); cur, w = [], 0.0
                if ch == " ":
                    continue
            if cur and cur[-1][1] == bold:
                cur[-1] = (cur[-1][0] + ch, bold)
            else:
                cur.append((ch, bold))
            w += cw
    if cur:
        lines.append(cur)
    return lines


@functools.lru_cache(maxsize=1)
def strip_img():
    """返回 (长条 uint8 RGB, 标题下划线 (x, y, w))。"""
    from PIL import Image, ImageDraw
    items, y = [], ST_PAD
    hl = []
    code_box = None
    for kind, s_, ind in _md_blocks():
        if kind == "codeedge":
            if code_box is None:
                code_box = [y + 4]
            else:
                hl.append(("box", code_box[0], y + 4)); code_box = None
            y += 22
            continue
        font, size, col, lh, before = ST_STY[kind]
        y += before
        x0 = ST_PAD + ind * 40 + (40 if kind == "code" else 0)
        lines = _wrap(_runs(s_), size, font, ST_W - x0 - ST_PAD)
        for k, ln in enumerate(lines):
            xi = x0 + (52 if (kind == "li" and k > 0) else 0)
            items.append((xi, y, ln, font, size, col))
            if kind in ("h2", "title") and k == 0:
                tw = sum(fnt(font, size).getlength(t_) for t_, _ in ln)
                hl.append(("hl" if kind == "h2" else "ul", xi, y, tw, size))
            y += int(size * lh)
    Ht = y + ST_PAD
    ink = Image.new("L", (ST_W, Ht), 0); d = ImageDraw.Draw(ink)
    cols = np.zeros((Ht, ST_W, 3), np.float32)
    colmap = Image.new("L", (ST_W, Ht), 0); dc = ImageDraw.Draw(colmap)
    for xi, yi, ln, font, size, col in items:
        x = xi
        for txt, bold in ln:
            f = fnt(BOLD_FONT if (bold and font == SANS) else font, size)
            shade = 0 if (col is INK_D or bold) else 255
            d.text((x, yi + size * 0.08), txt, font=f, fill=255)
            dc.text((x, yi + size * 0.08), txt, font=f, fill=shade)
            x += f.getlength(txt)
    a = np.asarray(ink, np.float32) / 255
    g = np.asarray(colmap, np.float32)[..., None] / 255
    inkcol = INK_D * (1 - g) + INK_G * g
    # 纸
    rng = np.random.default_rng(5)
    lo = cv2.resize(cv2.GaussianBlur(rng.standard_normal((Ht // 8 + 1, ST_W // 8 + 1)).astype(np.float32), (0, 0), 6),
                    (ST_W, Ht)) * 9.0
    fine = cv2.GaussianBlur(rng.standard_normal((Ht, ST_W)).astype(np.float32), (0, 0), 0.8) * 0.5
    paper = np.clip(PAPER_COL[None, None, :] * (1 + (lo + fine) * 0.022)[..., None], 0, 1)
    xx = np.arange(ST_W, dtype=np.float32)
    paper *= (1 - 0.07 * ((xx - ST_W / 2) / (ST_W / 2)) ** 2)[None, :, None]
    ul = None
    for h_ in hl:
        if h_[0] == "box":
            _, y0, y1 = h_
            paper[y0:y1, ST_PAD:ST_W - ST_PAD] *= np.float32([0.93, 0.91, 0.86])
        elif h_[0] == "hl":                                           # 二级标题：荧光笔（已经刷好）
            _, xi, yi, tw, size = h_
            hh, ww = int(size * 1.18), int(tw + 26)
            m = _ragged(ww, hh, 31 + yi % 97, 4.5)
            y0, x0 = int(yi + size * 0.30), int(xi - 14)
            paper[y0:y0 + hh, x0:x0 + ww] *= 1 - m[..., None] * (1 - HL) * 0.92
        else:
            _, xi, yi, tw, size = h_
            ul = (int(xi - 6), int(yi + size * 1.22), int(tw + 8))
    rough = 0.80 + 0.20 * cv2.GaussianBlur(rng.random(a.shape).astype(np.float32), (0, 0), 0.9)
    a = a * rough
    img = paper * (1 - a[..., None]) + inkcol * a[..., None]
    return (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8), ul


# 滚动：31.06 从底下升上来 → 标题停一下（“专业演员级演技 skill”）→ 越滚越快 → 最后加速，纸尾巴从下往上走掉，露出灰场
ST_T0, ST_RISE, ST_HOLD = 31.06, 31.42, 31.86
ST_END = 34.02


def _st_speed(t):
    """往上滚的速度（像素/秒），ST_HOLD 以后。"""
    u = clamp((t - ST_HOLD) / 0.75); u = u * u * (3 - 2 * u)
    w = clamp((t - 33.62) / 0.26); w = w * w * (3 - 2 * w)
    return 80 + 1720 * u + 3800 * w


@functools.lru_cache(maxsize=1)
def _st_table():
    ts = np.linspace(ST_HOLD, ST_END + 0.05, 2000)
    v = np.array([_st_speed(x) for x in ts])
    d = np.concatenate([[0], np.cumsum((v[1:] + v[:-1]) / 2 * np.diff(ts))])
    return ts, d


def st_top(t):
    """长条顶边在屏幕上的 y。"""
    if t < ST_RISE:
        q = eo(prog(t, ST_T0, ST_RISE))
        return lerp(H + 30, 64, q)
    if t < ST_HOLD:
        return lerp(64, 64 - 80 * (ST_HOLD - ST_RISE), (t - ST_RISE) / (ST_HOLD - ST_RISE))
    ts, d = _st_table()
    return 64 - 80 * (ST_HOLD - ST_RISE) - float(np.interp(t, ts, d))


ST_LEN = int(-st_top(ST_END)) + 2                 # 长条总长：34.02 时尾巴正好走出画面顶


def scene_skill(t):
    if t < ST_T0 + 0.05 and CP0 <= t < CP1:
        under = scene_couple(t)
    else:
        under = bg(t)
    if t < ST_T0 or t >= ST_END:
        return under
    img, ul = strip_img()
    y0 = st_top(t)
    v = abs(st_top(t + 1 / 60) - y0)                                  # 这一帧的位移（像素）
    out = under.copy()
    yi = int(math.floor(y0))
    a, b = max(0, yi), min(H, yi + ST_LEN)
    if b <= a:
        return out
    sa, sb = a - yi, b - yi
    reps = int(max(0, sb - img.shape[0]))
    sl = img[sa:min(sb, img.shape[0])]
    if reps > 0:                                                      # 内容不够长时用空白纸补
        sl = np.vstack([sl, np.repeat(img[-2:-1], reps, 0)])
    sl = sl.astype(np.float32) / 255
    if ul is not None:                                                # 标题下划线跟着口播刷出来
        q = eio(prog(t, T_SK_LINE, T_SK_LINE + 0.30))
        ux, uy, uw = ul
        if q > 0 and sa <= uy < sb - 16:
            m = _ragged(uw, 14, 11, 3.0).copy(); m[:, int(uw * q):] = 0
            r0 = uy - sa
            sl[r0:r0 + 14, ux:ux + uw] *= 1 - m[..., None] * (1 - HL) * 0.92
    blur = int(min(40, v * 0.5))                                       # 180° 快门：模糊 = 半帧位移
    if blur > 2:
        k = np.ones((blur, 1), np.float32) / blur
        sl = cv2.filter2D(sl, -1, k, borderType=cv2.BORDER_REPLICATE)
    # 投影（左右两边 + 顶/尾）
    sh_w = 44
    xs = np.arange(sh_w, dtype=np.float32)
    fall = np.exp(-xs / 14) * 0.42
    out[a:b, ST_X - sh_w:ST_X] *= (1 - fall[::-1])[None, :, None]
    out[a:b, ST_X + ST_W:ST_X + ST_W + sh_w] *= (1 - fall)[None, :, None]
    if yi > 0:
        n = min(50, yi); out[yi - n:yi, ST_X:ST_X + ST_W] *= (1 - np.exp(-np.arange(n, dtype=np.float32) / 16)[::-1] * 0.4)[:, None, None]
    if b < H:
        n = min(50, H - b); out[b:b + n, ST_X:ST_X + ST_W] *= (1 - np.exp(-np.arange(n, dtype=np.float32) / 16) * 0.4)[:, None, None]
    out[a:b, ST_X:ST_X + ST_W] = sl
    return out


# ------------------------------------------------------------------ 主合成
# 第3版：删掉“惊恐”复刻片（底片 12.517–16.067）和对应的音频，后面整体提前 3.55 秒。
DEL0, DEL1 = CUTS[2], CUTS[3]
DEL = DEL1 - DEL0
NFR = 2135 - int(round(DEL * 60))


def old_t(t):
    return t if t < DEL0 else t + DEL


def frame(tn):
    if abs(tn - DEL0) < MD:                                           # 不舍 → 期待（新的接点）
        cv = scene_morph(tn, 2, 4, DEL0)
        return (np.clip(cv, 0, 1) * 255 + 0.5).astype(np.uint8)
    t = old_t(tn)
    if SCAN0 <= t < FILM_END_T:
        cv = scene_film(t)
    elif any(abs(t - C) < MD for C in CUTS[:2]):
        k = min(range(2), key=lambda j: abs(t - CUTS[j]))
        cv = scene_morph(t, k)
    elif CV0 <= t < CV1:
        cv = scene_converge(t)
    elif SK0 <= t < SK1:
        cv = scene_skill(t)
    elif CP0 <= t < CP1:
        cv = scene_couple(t)
    else:
        cv = base(t)
    return (np.clip(cv, 0, 1) * 255 + 0.5).astype(np.uint8)


WAV3 = os.path.join(SEG, "检查", "开头底片_第6版.wav")


# ------------------------------------------------------------------ 第4版：新开场（方案 A）
# 口播 0–2.06“我把陈桂林影帝的演技练成了skill” → 2.28 插入原片“时间差不多咯”（画面+原声同一起点、1 倍速）→ 接原来的“轻蔑”。
#   0.00–1.30  胶片条：原片里他的几个表情从右往左滑过
#   1.30–1.62  “练成”：扫描线把胶片编译成琥珀字符画
#   1.52–1.80  字符胶片往中间收拢
#   1.78       “skill”：SKILL 大字砸下 → 字里透出原片第一帧 → 镜头穿过字母 I，2.26 原片铺满（停在第一帧）
#   2.28–3.88  原片连声带画一起播（台词 0.05–1.0 秒，口型对齐）
#   3.30–4.05  台词说完：扫描线把他扫成人脸网格 → 网格变形成“轻蔑”的脸 → 复刻片显形，接原来的画面
INS_AT, INS_LEN = 2.28, 1.60                  # 新时间轴：插入点、插入长度（= 原片 0–1.60 秒）
QM_N = QM_IN + INS_LEN                        # “轻蔑”在新时间轴的入点 4.05
NFR4 = NFR + int(round(INS_LEN * 60))
STRIP_SRC = [3.0, 2.0, 6.5, 12.1, 8.6, 13.0, 14.0]
FW, FH, FGAP = 448, 252, 28
T_LIAN, T_SK = 1.30, 1.78
I_FILL, I_ZOOM = (1.92, 2.04), (2.04, 2.26)
SCAN_B, MORPH_B = (3.30, 3.62), (3.60, 3.95)


@functools.lru_cache(maxsize=1)
def cd_reader():
    return Reader(r2.P_CD, W, H, r2.CD_PRE)


@functools.lru_cache(maxsize=16)
def cd_still(src):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{src:.4f}", "-i", r2.P_CD, "-vf",
                          r2.CD_PRE + f",scale={W}:{H}:flags=lanczos", "-frames:v", "1", "-f", "rawvideo",
                          "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(H, W, 3).astype(np.float32) / 255


def cd_frame(src):
    if src <= 0:
        return cd_still(0.0)
    return f32(cd_reader().get(src))


@functools.lru_cache(maxsize=8)
def strip_layer(rot=0):
    """一整条长胶片（原片表情重复 3 遍，按 rot 错开顺序），含片孔。返回 (彩色, 字符画, alpha)。"""
    srcs = (STRIP_SRC[rot:] + STRIP_SRC[:rot]) * 3
    n = len(srcs)
    mh = 46
    w, h = n * (FW + FGAP) + FGAP, FH + 2 * mh
    col = np.zeros((h, w, 3), np.float32) + np.array([0.06, 0.055, 0.05], np.float32)
    for k, src in enumerate(srcs):
        img = cv2.resize(cd_still(src), (FW, FH), interpolation=cv2.INTER_AREA)
        x = FGAP + k * (FW + FGAP)
        col[mh:mh + FH, x:x + FW] = img
    asc = col.copy()
    asc[mh:mh + FH] = r1.ascii_img(col[mh:mh + FH])
    asc[mh:mh + FH][np.broadcast_to((np.arange(w) % (FW + FGAP) < FGAP)[None, :, None], asc[mh:mh + FH].shape)] = 0.055
    a = np.ones((h, w), np.float32)
    hole = rr_fill(22, 15, 4)
    for x in range(14, w - 30, 44):                                 # 片孔
        for y in (15, h - 30):
            a[y:y + 15, x:x + 22] *= 1 - hole
    return col, asc, a


# 胶片像拉铁链一样从画面外被拽进来：第一条先出来，紧接着几条从不同方向、不同角度一起拽进来，互相交叉。
# 每条：(中心 cx, cy, 角度°, 缩放, 拉动方向 ±1 沿胶片轴, 开始时间, 拉进时长, 之后继续拖动速度 px/s, 错开)
# 都避开字幕区（x 300–1620 内 y≥880 保持干净）。
CHAINS = [
    (960, 470,  -7, 0.72, -1, 0.00, 0.30, 420, 0),   # 第一条：从右往左拽进来
    (220, 430, -70, 0.50, +1, 0.40, 0.26, 380, 3),   # 左侧，从上往下拽
    (960, 235,  13, 0.52, +1, 0.45, 0.24, 460, 5),   # 上方斜条，从左往右拽
    (1720, 430, 76, 0.50, -1, 0.49, 0.26, 400, 2),   # 右侧，从下往上拽
    (960, 712,   4, 0.48, -1, 0.56, 0.24, 440, 6),   # 下方，从右往左拽
]


@functools.lru_cache(maxsize=16)
def strip_scaled(rot, sc):
    col, asc, al = strip_layer(rot)
    h, w = al.shape
    sz = (int(round(w * sc)), int(round(h * sc)))
    rs = lambda im: cv2.resize(im, sz, interpolation=cv2.INTER_AREA)
    a = rs(al)
    return rs(col) * a[..., None], rs(asc) * a[..., None], a        # premultiplied


def _pull(p):
    """一下、再一下的拽：第一把拽 68%，顿一下，第二把拽到位、略微回弹。"""
    if p <= 0:
        return 0.0
    if p < 0.48:
        return 0.68 * eo(p / 0.48)
    if p < 0.58:
        return 0.68 + 0.02 * (p - 0.48) / 0.10
    return 0.70 + 0.30 * eback(min(1.0, (p - 0.58) / 0.42))


def _u_span(cx, cy, th):
    c, s_ = math.cos(th), math.sin(th)
    us = [(x - cx) * c + (y - cy) * s_ for x in (0, W) for y in (0, H)]
    return min(us), max(us)


def chain_pose(k, t):
    """返回 (仿射矩阵 strip像素→屏幕, 是否可见)。"""
    cx, cy, ang, sc, d, te, dur, vd, rot = CHAINS[k]
    if t < te:
        return None
    th = math.radians(ang)
    c, s_ = math.cos(th), math.sin(th)
    umin, umax = _u_span(cx, cy, th)
    _, _, al = strip_scaled(rot, sc)
    hs, ws = al.shape
    p = (t - te) / dur
    if d > 0:      # 头在 +u 端，往 +u 拉
        h0, h1 = umin - 10, umax + 260
    else:          # 头在 -u 端，往 -u 拉
        h0, h1 = umax + 10, umin - 260
    head = h0 + (h1 - h0) * _pull(p) + d * vd * (t - te)
    a = head - ws if d > 0 else head                                 # 胶片像素 0 在屏幕 u 上的位置
    # 每一把拽之后横向抖一下（铁链的颤）
    v_off = 0.0
    for tg in (te, te + 0.58 * dur):
        dt = t - tg
        if dt > 0:
            v_off += 7 * math.sin(2 * math.pi * 13 * dt) * math.exp(-dt * 11)
    # strip 像素 (px,qy) → u = a + px, v = qy - hs/2 + v_off
    tx = cx + c * a - s_ * (v_off - hs / 2)
    ty = cy + s_ * a + c * (v_off - hs / 2)
    return np.float32([[c, -s_, tx], [s_, c, ty]])


SH_GUARD = np.ones((H, W), np.float32)                             # 影子也不进字幕区
SH_GUARD[:, 300:1620] *= np.clip((880 - np.arange(H, dtype=np.float32)) / 30, 0, 1)[:, None]


def strips_canvas(t, asc_mix_x=None):
    """把所有胶片合成到整帧：返回 (颜色, alpha)。asc_mix_x：屏幕上这个 x 左边用字符画。"""
    P = np.zeros((H, W, 3), np.float32); A = np.zeros((H, W), np.float32)
    xs = np.arange(W, dtype=np.float32)
    for k in range(len(CHAINS)):
        M = chain_pose(k, t)
        if M is None:
            continue
        rot, sc = CHAINS[k][8], CHAINS[k][3]
        pc, pa_s, al = strip_scaled(rot, sc)
        # 运动模糊：在快门时间内多采几次
        M2 = chain_pose(k, t + 1 / 240)
        sp = 0.0 if M2 is None else float(np.hypot(*(M2[:, 2] - M[:, 2]))) * 240
        n = int(np.clip(sp * (0.5 / 60) / 6, 1, 14))
        lc = np.zeros((H, W, 3), np.float32); la = np.zeros((H, W), np.float32); ls = None
        for i in range(n):
            tt = t + (i / max(1, n - 1) - 0.5) * (0.5 / 60) if n > 1 else t
            Mi = chain_pose(k, tt) if n > 1 else M
            if Mi is None:
                continue
            lc += cv2.warpAffine(pc, Mi, (W, H), flags=cv2.INTER_LINEAR, borderValue=0)
            la += cv2.warpAffine(al, Mi, (W, H), flags=cv2.INTER_LINEAR, borderValue=0)
            if asc_mix_x is not None:
                w_ = cv2.warpAffine(pa_s, Mi, (W, H), flags=cv2.INTER_LINEAR, borderValue=0)
                ls = w_ if ls is None else ls + w_
        lc /= n; la /= n
        if ls is not None:
            ls /= n
            mm = (xs < asc_mix_x).astype(np.float32)[None, :, None]
            lc = lc * (1 - mm) + ls * mm
        # 压在下面那条上的影子
        sh = cv2.GaussianBlur(cv2.resize(la, (W // 4, H // 4)), (0, 0), 5)
        sh = cv2.resize(np.roll(np.roll(sh, 3, 0), 2, 1), (W, H)) * 0.45 * SH_GUARD
        P = P * (1 - sh[..., None]); A = A + sh * 0.6 * (1 - A)
        P = lc + P * (1 - la[..., None])
        A = la + A * (1 - la)
    return P, A


def scene_intro(t):
    cv = bg(t + 20.0)
    sc = prog(t, T_LIAN, T_LIAN + 0.32)
    sx = lerp(-60, W + 60, eio(sc))
    g = eio(prog(t, 1.52, T_SK + 0.04))
    tt = min(t, 1.60)                                                # 收拢时胶片停住
    if g > 0:
        P, A = strips_canvas(tt, asc_mix_x=W * 3)
    else:
        P, A = strips_canvas(tt, asc_mix_x=sx if sc > 0 else None)
    op = 1 - g ** 3
    if op > 0.003:
        if g > 0:                                                    # 收拢：往中间压扁、变亮、拉丝
            sxk, syk = lerp(1.0, 0.04, g), lerp(1.0, 0.25, g)
            M = np.float32([[sxk, 0, 960 * (1 - sxk)], [0, syk, 520 * (1 - syk)]])
            P = cv2.warpAffine(P, M, (W, H), flags=cv2.INTER_AREA); A = cv2.warpAffine(A, M, (W, H), flags=cv2.INTER_AREA)
            P = P + AMBER * A[..., None] * 0.6 * g
            k = int(1 + 40 * g) | 1
            P = cv2.blur(P, (k, 1)); A = cv2.blur(A, (k, 1))
        cv = cv * (1 - A[..., None] * op) + np.clip(P, 0, 1) * op
    if 0 < sc < 1:                                                    # 扫描线本体
        xx = np.arange(W, dtype=np.float32)
        band = np.exp(-((xx - sx) / 7) ** 2)[None, :, None] * 0.9 + np.exp(-((xx - sx) / 60) ** 2)[None, :, None] * 0.18
        yy = np.arange(H, dtype=np.float32)
        vm = ((yy > 40) & (yy < 860)).astype(np.float32)[:, None, None]
        cv = cv + band * vm * AMBER * (1 - cv)
    if g > 0:                                                         # 收拢时中间一团光
        yy, xx = np.mgrid[0:H:4, 0:W:4].astype(np.float32)
        gl = np.exp(-(((xx - 960) / (300 * (1 - 0.5 * g))) ** 2 + ((yy - 520) / (90 + 40 * g)) ** 2)) * 0.9 * g * (1 - eio(prog(t, T_SK, T_SK + 0.25)))
        gl = cv2.resize(gl, (W, H))[..., None]
        cv = cv + gl * AMBER * (1 - cv)
    if t < T_SK:
        return cv
    # SKILL：砸下 → 字里透出原片第一帧 → 穿过字母 I
    m0, pI = skill_mask()
    o, k = stamp(t, T_SK, 0.20, 0.30)
    zq = prog(t, *I_ZOOM)
    zs = math.exp(math.log(60.0) * zq ** 2.2)
    s_ = k * zs
    M = np.float32([[s_, 0, pI[0] * (1 - s_)], [0, s_, pI[1] * (1 - s_)]])
    m = cv2.warpAffine(m0, M, (W, H), flags=cv2.INTER_LINEAR) * o
    f = eio(prog(t, *I_FILL))
    fill = AMBER * (1 - f) + cd_still(0.0) * f
    if f < 1:
        fill = fill + (1 - f) * 0.10 * np.linspace(1, -0.4, H, dtype=np.float32)[:, None, None]
    glow = cv2.GaussianBlur(m, (0, 0), 14) * (0.55 * (1 - zq))
    cv = cv + (AMBER * glow[..., None]) * (1 - cv)
    cv = cv * (1 - m[..., None]) + fill * m[..., None]
    if f > 0:
        edge = np.clip(cv2.GaussianBlur(m, (0, 0), 1.6) - cv2.erode(m, np.ones((7, 7), np.uint8)), 0, 1) * (1 - zq)
        cv = cv * (1 - edge[..., None]) + AMBER * edge[..., None]
    if t >= I_ZOOM[1]:
        return cd_still(0.0).copy()
    return np.clip(cv, 0, 1)


def cd_lm(src):
    P = F.at("cd", src)
    return None if P is None else np.asarray(P, np.float32)


FACE_MODEL = "/tmp/claude-0/s/406207035541/scratchpad/models/face_landmarker.task"


@functools.lru_cache(maxsize=1)
def qm_lm():
    """底片里“轻蔑”第一帧（新时间轴 QM_N 那一帧）的人脸关键点，网格最后要对准它。"""
    path = os.path.join(SEG, "检查", "qm_first_lm.npy")
    if os.path.exists(path):
        return np.load(path)
    import mediapipe as mp
    from mediapipe.tasks.python import vision, BaseOptions
    det = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=FACE_MODEL)))
    img = (np.clip(base(old_t(QM_IN)), 0, 1) * 255 + 0.5).astype(np.uint8)
    r = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(img)))
    P = np.array([[l.x * W, l.y * H] for l in r.face_landmarks[0]], np.float32)
    np.save(path, P)
    return P


_GW, _GH = W // r1.CELL + 1, H // r1.CELL + 1
_RNG = np.random.default_rng(7)
_yy = np.linspace(0, 1, _GH, dtype=np.float32)[:, None]
REWRITE_THR = (0.85 * _yy + 0.15 * _RNG.random((_GH, _GW))).astype(np.float32)   # 字符改写：从上往下一道一道刷下来
RESOLVE_THR = (0.80 * _yy + 0.20 * _RNG.random((_GH, _GW))).astype(np.float32)   # 拼回彩色：同样从上往下


def face_ascii(img, P):
    """字符画：拉亮对比，脸那一圈亮、背景压暗，让脸一眼能认出来。"""
    g = img
    lo, hi = np.percentile(g, 3), np.percentile(g, 99.5)
    g = np.clip((g - lo) / max(1e-3, hi - lo), 0, 1)
    if P is not None:
        c = P[[10, 152]].mean(0); fw = np.hypot(*(P[454] - P[234])) * 0.85; fh = np.hypot(*(P[152] - P[10])) * 0.9
        yy, xx = np.mgrid[0:H:8, 0:W:8].astype(np.float32)
        e = np.exp(-(((xx - c[0]) / fw) ** 2 + ((yy - c[1]) / fh) ** 2) ** 2)
        wgt = cv2.resize(0.38 + 0.62 * e, (W, H))[..., None]
        g = g * wgt
    return r1.ascii_img(g)


def _cells(m):
    return cv2.resize(m, (_GW * r1.CELL, _GH * r1.CELL), interpolation=cv2.INTER_NEAREST)[:H, :W]


def _scramble(t):
    """乱码字符（每 2 帧换一次）。"""
    k = int(t * 30)
    g = np.random.default_rng(1000 + k).random((_GH, _GW)).astype(np.float32) * 0.9 + 0.1
    return r1.ascii_img(np.repeat(_cells(g)[..., None], 3, 2))


REW = (3.60, 3.86)     # 字符改写：陈桂林 → 轻蔑
RES = (3.84, 4.05)     # 字符拼回彩色画面


def scene_line(t):
    """原片台词（1 倍速，和插入的原声同一起点）→ 扫描线把他扫成字符画 → 字符逐格乱码、改写成下一镜“轻蔑”的脸 → 逐格拼回彩色，接下一镜。"""
    src = t - INS_AT
    s_ = min(src, INS_LEN - 1 / 60)
    film = cd_frame(s_)
    if t < SCAN_B[0]:
        return film
    nxt = base(old_t(max(QM_IN, t - INS_LEN)))
    # 陈桂林往下一镜的脸的位置靠（字符网格不动，脸在网格里挪过去）
    Pf, Pq = cd_lm(s_), qm_lm()
    q = eio(prog(t, REW[0] - 0.02, REW[0] + 0.16))
    if Pf is not None and q > 0:
        M = sim(face_geo(Pf), geo_lerp(face_geo(Pf), face_geo(Pq), q))
        film_a = cv2.warpAffine(film, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    else:
        film_a = film
    PA = None if Pf is None else (Pf if q <= 0 else (np.c_[Pf, np.ones(len(Pf))] @ M.T).astype(np.float32))
    A = face_ascii(film_a, PA)
    cv = A
    xx = np.arange(W, dtype=np.float32)
    if t < SCAN_B[1] + 0.02:                                          # 扫描：线左边变字符画
        sx = lerp(-80, W + 300, eio(prog(t, *SCAN_B)))
        mix = _cells(np.clip((sx - (np.arange(_GW) * r1.CELL)) / 140, 0, 1).astype(np.float32)[None, :].repeat(_GH, 0))
        cv = film * (1 - mix[..., None]) + A * mix[..., None]
        band = np.exp(-((xx - sx) / 7) ** 2)[None, :, None] * 0.9 + np.exp(-((xx - sx) / 60) ** 2)[None, :, None] * 0.18
        return np.clip(cv + band * AMBER * (1 - cv), 0, 1)
    # 改写：每格在自己的时刻先乱码 2~4 帧，再变成下一镜的字符
    p = prog(t, *REW) * 1.12
    st = np.clip((p - REWRITE_THR) / 0.12, 0, 1)
    if True:
        B = face_ascii(nxt, qm_lm())
        scr = (st > 0) & (st < 1)
        cs, cb = _cells(scr.astype(np.float32)), _cells((st >= 1).astype(np.float32))
        X = _scramble(t) if scr.any() else A
        cv = A * (1 - cs - cb)[..., None] + X * cs[..., None] + B * cb[..., None]
    # 拼回彩色：每格亮一下再变成画面
    r = prog(t, *RES) * 1.25
    if r > 0:
        sr = np.clip((r - RESOLVE_THR) / 0.25, 0, 1)
        flash = _cells((np.clip(1 - np.abs(sr - 0.12) / 0.12, 0, 1) * (sr < 1)).astype(np.float32)) * 0.6
        sc = _cells((1 - (1 - sr) ** 3).astype(np.float32))
        cv = cv * (1 - sc[..., None]) + nxt * sc[..., None]
        cv = cv + flash[..., None] * AMBER * 0.5 * (1 - cv)
    return np.clip(cv, 0, 1)


def frame4(N):
    """第4版时间轴。N ≥ QM_N+0.06 以后 = 第3版画面往后推 1.60 秒。"""
    if N < INS_AT:
        cv = scene_intro(N)
    elif N < QM_N + 0.06:
        cv = scene_line(N)
    else:
        tn = N - INS_LEN
        if tn < FILM_END_T:
            cv = base(old_t(tn))
        else:
            return frame(tn)
    return (np.clip(cv, 0, 1) * 255 + 0.5).astype(np.uint8)


def make_wav():
    """底片音频：删掉惊恐 12.517–16.067；在 2.28 插入原片 0–1.60 秒原声。接缝各 8 毫秒淡入淡出。"""
    sr = 44100
    dec = lambda path, extra=(): np.frombuffer(subprocess.run(
        ["ffmpeg", "-v", "error", "-i", path, *extra, "-f", "f32le", "-ac", "2", "-ar", str(sr), "-"],
        capture_output=True, check=True).stdout, np.float32).reshape(-1, 2).copy()
    a = dec(WAV)
    cd = dec(r2.P_CD, ("-t", f"{INS_LEN:.4f}"))[:int(round(INS_LEN * sr))]
    n = int(0.008 * sr)
    def fade(x, i=True, o=True):
        x = x.copy()
        if i: x[:n] *= np.linspace(0, 1, n, dtype=np.float32)[:, None]
        if o: x[-n:] *= np.linspace(1, 0, n, dtype=np.float32)[:, None]
        return x
    i0, i1 = int(round(DEL0 * sr)), int(round(DEL1 * sr))
    a = np.vstack([fade(a[:i0], i=False), fade(a[i1:], o=False)])
    k = int(round(INS_AT * sr))
    out = np.vstack([fade(a[:k], i=False), fade(cd, o=False), fade(a[k:], o=False)])
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ac", "2", "-ar", str(sr), "-i", "-",
                    "-c:a", "pcm_s16le", WAV3], input=out.tobytes(), check=True)
    return WAV3


def render_range(f0, f1, out):
    enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                            "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "15",
                            "-pix_fmt", "yuv420p", out], stdin=subprocess.PIPE)
    for k in range(f0, f1):
        enc.stdin.write(frame4(k / FPS).tobytes())
    enc.stdin.close(); enc.wait()


def main():
    from PIL import Image
    chk = os.path.join(SEG, "检查"); os.makedirs(chk, exist_ok=True)
    name = "开头_第6版"
    if "--still" in sys.argv:
        for v in sys.argv[sys.argv.index("--still") + 1:]:
            t = float(v)
            Image.fromarray(frame4(t)).save(os.path.join(chk, f"still_{t:06.2f}.png"))
        return
    if "--chunk" in sys.argv:
        i, n = int(sys.argv[-2]), int(sys.argv[-1])
        render_range(NFR4 * i // n, NFR4 * (i + 1) // n, os.path.join(chk, f"chunk_{i}.mp4"))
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
                    "-c:a", "aac", "-b:a", "192k", "-shortest", os.path.join(SEG, f"{name}_带音频预览.mp4")], check=True)
    print("done", out)


if __name__ == "__main__":
    main()
