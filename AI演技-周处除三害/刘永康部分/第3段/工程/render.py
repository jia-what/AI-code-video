"""第3段（口播 1:24.60–2:11.90）渲染工程：1920×1080 / 60fps，无声。

用法：
  python3 render.py                 # 4 进程并行渲染全段，拼接，生成口播预览
  python3 render.py --still 95.0    # 渲染口播时间 95.0 秒那一帧到 ../检查/
时间一律用“口播时间”。复用第 1、2 段的工具（../../第2段/工程/render.py → r2，r2.r1 = 第1段）。
注意：1:58.86（“喊出”之后）和 2:01.38（“戏谑喊”之后）由用户自己插原片“十”“六”，这里不留空、不放这两段。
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
import track as TR
import wl_track as WT
import eyes_track as ET
F = r2.F
from r2 import (W, H, FPS, L, place, place_c, put_text, draw_panel, cover, rr_fill, fnt, text, draw_line, shadow_alpha,
                clamp, prog, eo, eio, eback, lerp, AMBER, CREAM, GREY, SERIF, SANS, SANSB, Reader, f32, tag, stamp,
                text_wipe, full_grad, place_rot, partial, brk, view, clamp_center, face_center, rgba, scaled, pv_canvas,
                ink_spread, PAPER_IMG, INKC, BRNC, GREY_L, RED, PARTS, canvas_size)

ROOT, SRC = r1.ROOT, r1.SRC
T0, T1 = 84.60, 137.09                                  # 成片时间：口播 131.90 + 两处停顿 5.19 秒（见 v5.py）
NFR = int(round((T1 - T0) * FPS))
P_CD = r2.P_CD
CD_PRE = r2.CD_PRE                                      # 特写：裁掉底部 24%（硬字幕）
CD_WIDE = TR.CD_WIDE                                    # 全景：只裁到字幕上沿，人群留得多

# ------------------------------------------------------------------ 卡点（口播时间，已按音频逐字核对）
T_TISHICI, T_ZENME = 85.77, 86.71
T_DIER, T_GONGSHI = 87.27, 88.65
T_FORM = [89.11, 89.95, 90.97, 91.67]                  # 面部表演 / 肢体表演 / 克制 / 递进
T_CHAI = 92.07
T_SHOUXIAN, T_BUSHI, T_ZIGU, T_ERSHI, T_HUDONG = 93.91, 94.91, 95.57, 96.67, 97.83
T_HUAN, T_SISI = 98.71, 100.05
T_ZHELI, T_653, T_GUO = 101.23, [101.99, 102.41, 102.89], 104.37
T_ZHEN, T_KANJIAN = 105.23, 107.49
T_SUOYI, T_YANSHEN, T_QINGXU, T_SHIXIAN = 108.30, 109.83, 111.00, 111.68
T_CENGCI = 112.40
T_CHART = 112.80                                        # 眼神演示收走后，力度曲线入场
T_CHEN2, T_KUAZHANG = 113.95, 115.35
T_TA, T_HANCHU = 116.70, 118.45                        # 1:58.86 用户插“十”
T_ZAI, T_FANGMAN, T_XIXUE = 119.00, 119.32, 120.62    # 2:01.38 用户插“六”
T_ZHIDAO, T_ZUIHOU, T_YONGLI, T_XINGFEN = 121.72, 122.05, 124.25, 126.07
INSERTS = [118.86, 121.38]

# ------------------------------------------------------------------ 素材
RD = {}


def RR(name):
    if name not in RD:
        RD[name] = Reader(*{
            "bg": (r2.P_BG, W, H, ""), "bg2": (r2.P_BG, W, H, ""),
            "cd": (P_CD, W, H, CD_PRE),
            "cdw": (P_CD, W, H, CD_WIDE),
            "cd2": (P_CD, W, H, CD_PRE),                # 第二路特写（右侧小窗，和主画面同时用）
            "wa": (WT.P_WL, W, H, ""), "wa2": (WT.P_WL, W, H, ""),     # 眼神演示：鼓手（第二路用来慢放时做帧间混合）
            "wb": (WT.P_WL, W, H, ""), "wb2": (WT.P_WL, W, H, ""),     # 眼神演示：老师
            "wx": (WT.P_WL, W, H, ""),                                 # 交叉溶化用
            "cdw2": (P_CD, W, H, CD_WIDE),
            "y1": (ET.P_Y1, W, H, ET.Y1_CROP), "y1b": (ET.P_Y1, W, H, ET.Y1_CROP),
            "y2": (ET.P_Y2, W, H, ET.Y2_CROP), "y2b": (ET.P_Y2, W, H, ET.Y2_CROP),
        }[name])
    return RD[name]


def background(t):
    u = t % 23.0
    if u >= 1.0:
        return f32(RR("bg").get(u))
    a = f32(RR("bg2").get(u + 23.0)); b = f32(RR("bg").get(u))
    return a * (1 - u) + b * u


@functools.lru_cache(maxsize=8)
def cd_still(src, wide=False):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{src:.4f}", "-i", P_CD, "-vf",
                          (CD_WIDE if wide else CD_PRE) + f",scale={W}:{H}:flags=lanczos", "-frames:v", "1", "-f", "rawvideo",
                          "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(H, W, 3).copy()


def dot(cv, x, y, r, col, op=1.0):
    d = int(2 * r + 2)
    m = rr_fill(d, d, d // 2)
    place(cv, L(np.ones((d, d, 3), np.float32) * col * m[..., None], m), x - d / 2, y - d / 2, op=op)


def dashed(cv, p0, p1, q, col, w=4, op=1.0, dash=22, gap=14, phase=0.0, glow=0.0):
    """p0→p1 的虚线，画出前 q；phase 让虚线往前流动。"""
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


# ------------------------------------------------------------------ 84.60–87.6：SKILL.md 第 3 步亮起
DOC = r2.DOC


def doc_img(t):
    head, body = r1.doc_layers()
    img = np.concatenate([head, body[:DOC[3] - 150]], 0).copy()
    fade_old = eio(prog(t, 84.70, 85.30))                       # 前两步的高亮退掉
    for blk in [(2, 3), (4, 5)]:
        y0 = 150 + 30 + 70 * blk[0] - 10; y1 = 150 + 30 + 70 * blk[1] + 58
        a = 0.30 * (1 - fade_old)
        img[y0:y1, 40:DOC[2] - 40] = img[y0:y1, 40:DOC[2] - 40] * (1 - a) + AMBER * a
    y_dim = 150 + 30 + 70 * 6 - 12
    undim = eio(prog(t, T_TISHICI - 0.05, T_TISHICI + 0.35))
    dim = np.full(img.shape[0], 0.45, np.float32); dim[:y_dim] = 0
    yb = 150 + 30 + 70 * 8 - 12                                  # 第 3 步两行（标题 + 公式）亮起
    dim[y_dim:yb] *= 1 - undim
    img = img * (1 - dim[:, None, None]) + np.array([0.3, 0.29, 0.28], np.float32) * dim[:, None, None]
    q = eio(prog(t, T_TISHICI + 0.1, T_TISHICI + 0.6))
    if q > 0:
        y0, y1 = y_dim + 2, yb - 4
        x1 = int(lerp(40, DOC[2] - 40, q))
        img[y0:y1, 40:x1] = img[y0:y1, 40:x1] * 0.7 + AMBER * 0.3
    return img


FORM_ROW_Y = DOC[1] + 150 + 30 + 70 * 7 + 26                  # 公式那一行在屏幕上的 y


def beat_doc(cv, t):
    """84.60–87.35：接第2段的 AI 小角色和“前两步”卡片：第 3 步长出来（空着的提示词框），“怎么写”头顶冒问号，
    推进到空框，纸铺满画面，接第二招 PV。画法都在第2段 bot_scene()。"""
    if t >= 87.35:
        return cv
    return r2.bot_scene(cv, t)


# ------------------------------------------------------------------ 87.6–94.0：第二招 PV 标题 + 公式
PV_SRC = 1.95                                                   # 喊“十”时瞪大眼的特写
PV_DX = -330
FORM = ["面部表演", "肢体表演", "克制", "递进"]
FORM_ROWS = [(1060, 300), (1060, 430), (1060, 560), (1060, 690)]
FORM_SIZE = 104


@functools.lru_cache(maxsize=2)
def pv_person2(src):
    import ink as I
    img = cd_still(src)
    m = I.person_mask(img).astype(np.float32)
    o = I.ink(img, line_k=1.5, tone=(0.18, 0.40), cell=7.0)
    e = cv2.morphologyEx((m > 0.5).astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((6, 6))).astype(np.float32)
    e = cv2.GaussianBlur(e, (0, 0), 0.8)
    o = o * (1 - e[..., None]) + r2.INK3 * e[..., None]
    A = np.clip(m + e, 0, 1)
    return L((o * A[..., None]).astype(np.float32), A.astype(np.float32))


def pv_art(t):
    cv = PAPER_IMG.copy()
    place(cv, pv_person2(PV_SRC), PV_DX, 0)
    cv = cv * (1 - r2.VIG) + r2.I.AMB.astype(np.float32) * r2.VIG
    return cv


@functools.lru_cache(maxsize=2)
def _radial_at(cx, cy):
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    return np.sqrt((xx - cx) ** 2 + ((yy - cy) / 0.8) ** 2)


def spread_at(p, cx, cy):
    R = lerp(-150, 2500, p)
    m = np.clip((R - _radial_at(cx, cy) + r2.ink_noise() - 130) / 40, 0, 1)
    return m[..., None]


def beat_title(cv, t):
    if t < 87.35 or t >= 94.0:
        return cv
    art = pv_art(t)
    dev = eo(prog(t, 87.35, 87.85))
    art = PAPER_IMG * (1 - dev) + art * dev
    o, k = stamp(t, max(T_DIER, 87.42))
    if o > 0:
        put_text(art, "第二招", 1720, 90, 110, INKC, SERIF, vertical=True, op=o, s_=k, shadow=0)
    o, k = stamp(t, T_GONGSHI, 0.22, 0.15)
    if o > 0:
        put_text(art, "一个公式", 1064, 200, 64, BRNC, SANSB, op=o, s_=k, shadow=0)
    for i, s in enumerate(FORM):
        o, k = stamp(t, T_FORM[i], 0.22, 0.18)
        if o <= 0:
            continue
        x, y = FORM_ROWS[i]
        if i:
            put_text(art, "×", x, y, FORM_SIZE, tuple(AMBER * 0.9), SERIF, op=o, shadow=0)
            x += fnt(SERIF, FORM_SIZE).getlength("× ")
        put_text(art, s, x, y, FORM_SIZE, INKC, SERIF, op=o, s_=k, shadow=0)
    # 92.85 起：墨从眼睛化开，盖住标题和公式，露出原片（同一帧），接着原片开始播
    if t >= 92.85:
        m = spread_at(eio(prog(t, 92.85, 93.80)), 930 + PV_DX, 430)   # 从（左移后的）眼睛化开
        rim = m * (1 - m) * 3.2
        sh = PV_DX * (1 - eio(prog(t, 93.25, 93.80)))                 # 原片先跟着左移对齐，再滑回正位
        real = f32(cd_still(PV_SRC))
        if abs(sh) > 0.5:
            real = cv2.warpAffine(real, np.float32([[1, 0, sh], [0, 1, 0]]), (W, H), borderMode=cv2.BORDER_REPLICATE)
        art = art * (1 - m) + real * m
        art = art * (1 - rim * 0.55)
    return art


# ------------------------------------------------------------------ 93.8–105.4：拆解倒计时（原片 + 标注）
def cd_frame(src, wide=False):
    return f32(RR("cdw" if wide else "cd").get(src))


def face_pts(src):
    return F.at("cd", src)


def clip_src(t):
    """(镜头, 原片时间, 是否全景)。"""
    if t < 96.62:                                              # 十九八：自顾自数数？
        return "B", PV_SRC + (t - 93.80) * 0.84, False          # B 镜头 4.35 就切了，略放慢撑到 96.62
    if t < 98.40:                                              # 三：背对镜头面对人群（0.85 倍）
        return "H", 10.50 + (t - 96.62) * 0.84, True
    if t < T_SISI:                                             # 二、一：转头扫一圈
        return "I", 12.05 + (t - 98.40) * 1.0, False
    if t < T_653[0]:                                           # 四：死死盯住
        return "F", 8.52 + (t - T_SISI), False
    if t < T_653[1]:                                           # 6
        return "D", 6.55 + (t - T_653[0]), False
    if t < T_653[2]:                                           # 5
        return "E", 7.62 + (t - T_653[1]), True
    return "H3", 10.52 + (t - T_653[2]) * 0.58, True            # 3（慢放到 105.4）


def beat_clips(cv, t):
    if t < 93.80 or t >= 105.75:
        return cv
    shot, src, wide = clip_src(min(t, 105.40))
    fr = cd_frame(src, wide)
    out = fr.copy()
    # 105.40 起画面收走，进入“看见”动画
    ex = eio(prog(t, 105.40, 105.75))
    if shot == "B":
        lp = face_pts(src)
        o = eo(prog(t, T_ZIGU - 0.2, T_ZIGU + 0.1)) * (1 - eio(prog(t, 96.45, 96.62)))
        if o > 0 and lp is not None:
            lay = tag("自顾自地数数？", False, 56)
            x, y = lp[:, 0].max() + 60, lp[:, 1].min() + 80
            place(out, lay, x, y, op=o)
            sp = eio(prog(t, 96.05, 96.40))                    # “不是”→ 划掉
            if sp > 0:
                draw_line(out, [(x - 8, y + lay.h / 2), (x - 8 + (lay.w + 16) * sp, y + lay.h / 2)], 6, RED, o)
    elif shot == "H":
        hx, hy = TR.at("H_chen", src)
        hx, hy = hx, hy - 10
        crowd = ["H_c1", "H_c2", "H_c3", "H_guo", "H_c4"]
        for j, nm in enumerate(crowd):
            q = eo(prog(t, T_ERSHI + 0.05 + j * 0.10, T_ERSHI + 0.45 + j * 0.10))
            if q <= 0:
                continue
            px, py = TR.at(nm, src)
            dashed(out, (hx, hy), (px, py - 20), q, AMBER, 4, 0.9, phase=(t - T_ERSHI) * 1.6, glow=0.3)
            if q >= 1:
                dot(out, px, py - 20, 9, AMBER, 0.95)
        o, k = stamp(t, T_HUDONG, 0.24, 0.2)
        if o > 0:
            lay = tag("互动", True, 64)
            place(out, lay, hx - lay.w / 2 + lay.w * (1 - k) / 2, hy - 200 + lay.h * (1 - k) / 2, k, o)
    elif shot == "I":
        lp = face_pts(src)
        if lp is not None:
            draw_sweep(out, t, src, lp)
    elif shot == "F":
        lp = face_pts(src)
        if lp is not None:
            P = lp
            pts = P[np.array(list(F.EYE_L) + list(F.EYE_R)).ravel()]
            b0, b1 = pts.min(0) - 36, pts.max(0) + 36
            p = prog(t, T_SISI + 0.05, T_SISI + 0.35)
            k = 1 + 0.6 * (1 - eo(p))
            c = (b0 + b1) / 2; hb = (b1 - b0) / 2 * k
            brk(out, (c[0] - hb[0], c[1] - hb[1], c[0] + hb[0], c[1] + hb[1]), p, AMBER, 44, 5, eo(p), glow=0.4)
            o, ks = stamp(t, T_SISI + 0.25, 0.22, 0.15)
            if o > 0:
                lay = tag("死死盯住", True, 64)
                place(out, lay, c[0] - lay.w / 2, b0[1] - lay.h - 40, op=o)
    elif shot in ("D", "E", "H3"):
        mark_653(out, t, shot, src)
    if shot in ("D", "E", "H3"):
        draw_653(out, t)
    if ex > 0:
        s = 1 - 0.25 * ex
        sm = cv2.resize(out, (int(W * s), int(H * s)), interpolation=cv2.INTER_AREA)
        cv = cv.copy()
        place(cv, L(sm * (1 - ex), np.full(sm.shape[:2], 1 - ex, np.float32)), (W - sm.shape[1]) / 2, (H - sm.shape[0]) / 2)
        return cv
    return out


def draw_sweep(cv, t, src, lp):
    """环顾半周：右侧一个俯视小图——他在圆心，前方半圈是人群，视线扇形跟着头的朝向扫过去，扫过的弧留琥珀色。"""
    p = eo(prog(t, T_HUAN - 0.30, T_HUAN + 0.10))
    if p <= 0:
        return
    ang = _ang(src)
    cx, cy, R = 1610, 640, 220
    # 人群：前方半圈的小点
    for a in np.linspace(12, 168, 9):
        px, py = cx + R * math.cos(math.radians(a)), cy - R * math.sin(math.radians(a))
        hit = abs(a - ang) < 16
        dot(cv, px, py, 15 if hit else 12, AMBER if hit else GREY_L, p * (1.0 if hit else 0.75))
    # 扫过的弧
    lo, hi = sorted([_ang(12.05), ang])
    arc = [(cx + (R + 34) * math.cos(math.radians(a)), cy - (R + 34) * math.sin(math.radians(a))) for a in np.linspace(0, 180, 61)]
    draw_line(cv, partial(arc, p), 3, GREY_L, 0.5 * p)
    if hi - lo > 1:
        seg = [(cx + (R + 34) * math.cos(math.radians(a)), cy - (R + 34) * math.sin(math.radians(a))) for a in np.linspace(lo, hi, 30)]
        draw_line(cv, seg, 9, AMBER, p, glow=0.5)
    # 视线扇形
    wedge = [(cx, cy)] + [(cx + (R - 26) * math.cos(math.radians(a)), cy - (R - 26) * math.sin(math.radians(a)))
                          for a in np.linspace(ang - 15, ang + 15, 12)]
    poly = np.array(wedge, np.float32)
    x0, y0 = poly.min(0) - 4; x1, y1 = poly.max(0) + 4
    m = np.zeros((int(y1 - y0) + 1, int(x1 - x0) + 1), np.float32)
    cv2.fillPoly(m, [((poly - [x0, y0]) * 16).astype(np.int32)], 1.0, cv2.LINE_AA, shift=4)
    place(cv, L(np.ones(m.shape + (3,), np.float32) * AMBER * m[..., None] * 0.4, m * 0.4), x0, y0, op=p)
    dot(cv, cx, cy, 26, CREAM, p)
    put_text(cv, "他", cx, cy, 34, (0.15, 0.12, 0.10), SANSB, anchor="mm", op=p, shadow=0)
    o, k = stamp(t, T_HUAN, 0.24, 0.2)
    if o > 0:
        lay = tag("环顾半周", True, 64)
        place(cv, lay, cx - lay.w / 2, cy - R - 60 - lay.h, op=o)


def _ang(src):
    return clamp(90 - _yaw_at(round(src * 60) / 60) * 420, 15, 165)


@functools.lru_cache(maxsize=1024)
def _yaw_at(src):
    lp = face_pts(src)
    if lp is None:
        return 0.0
    le, re, nose = lp[33], lp[263], lp[1]
    return float((nose[0] - (le[0] + re[0]) / 2) / np.linalg.norm(re - le))


# 6 的镜头里他直视镜头，看不到对面是谁：左边弹出小窗（锅盖头正脸，取自“3”的全景），虚线从他眼睛连过去；
# 切到“5”时小窗飞进锅盖头背影的框里并淡掉，交代是同一个人。
GUO_SRC = 10.60
GUO_C = (1390, 822)                                            # 全景里锅盖头脸的中心（画面坐标）
GUO_CROP = (480, 360)
INSET = (70, 300, 440, 330)


@functools.lru_cache(maxsize=1)
def guo_img():
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{GUO_SRC:.4f}", "-i", P_CD, "-vf",
                          CD_WIDE + f",scale={W}:{H}:flags=lanczos", "-frames:v", "1", "-f", "rawvideo",
                          "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    fr = np.frombuffer(raw, np.uint8).reshape(H, W, 3)
    cw, ch = GUO_CROP
    x0 = int(clamp(GUO_C[0] - cw / 2, 0, W - cw)); y0 = int(clamp(GUO_C[1] - ch / 2, 0, H - ch))
    return f32(fr[y0:y0 + ch, x0:x0 + cw].copy())


def guo_inset(cv, t, src, g=None):
    a = eo(prog(t, T_653[0] + 0.02, T_653[0] + 0.16))
    fly = eio(prog(t, T_653[1], T_653[1] + 0.26))
    if a <= 0 or fly >= 1:
        return
    x, y, w, h = INSET
    k = lerp(0.86, 1.0, a)
    if g is not None:                                           # 飞进“5”里锅盖头背影的框
        tx, ty, tw, th = g[0] - 80, g[1] - 90, 160, 180
        x, y, w, h = lerp(x, tx, fly), lerp(y, ty, fly), lerp(w, tw, fly), lerp(h, th, fly)
    else:
        x, y, w, h = x + w * (1 - k) / 2, y + h * (1 - k) / 2, w * k, h * k
    op = a * (1 - fly)
    im = cv2.resize(guo_img(), (max(4, int(w)), max(4, int(h))), interpolation=cv2.INTER_AREA)
    draw_panel(cv, im, x, y, r=18, op=op, border=0.2, amber=0.9 * op)
    if g is None:
        # 小窗里框住锅盖头的脸
        brk(cv, (x + w * 0.27, y + h * 0.10, x + w * 0.73, y + h * 0.78), a, AMBER, 26, 4, op, glow=0.3)
        lp = face_pts(src)
        if lp is not None:
            e = lp[33] if lp[33][0] < lp[263][0] else lp[263]       # 画面左边那只眼
            q = eo(prog(t, T_653[0] + 0.06, T_653[0] + 0.26))
            dashed(cv, (e[0] - 40, e[1] + 10), (x + w + 14, y + h * 0.48), q, AMBER, 5, 0.9 * op,
                   phase=t * 1.6, glow=0.3)


def mark_653(cv, t, shot, src):
    """6/5/3：每个镜头里标出他冲着喊的人（锅盖头）。"""
    gl = eo(prog(t, T_GUO - 0.05, T_GUO + 0.25))               # “锅盖头”之后变琥珀色 + 聚光
    if shot == "D":                                             # 6：他盯着镜头喊 → 左边小窗放镜头这一侧的人（锅盖头正脸）
        guo_inset(cv, t, src)
        return
    if shot == "E":
        g = TR.at("E_guo", src); c = TR.at("E_chen", src)
        p = eo(prog(t, T_653[1], T_653[1] + 0.25))
        guo_inset(cv, t, src, g)
        dashed(cv, (c[0], c[1] + 10), (g[0] + 40, g[1]), p, AMBER, 5, 0.9, phase=t * 1.6, glow=0.3)
        brk(cv, (g[0] - 80, g[1] - 90, g[0] + 80, g[1] + 90), p, AMBER, 30, 4, p, glow=0.3)
        return
    g = TR.at("H_guo", src); c = TR.at("H_chen", src)
    if gl > 0:                                                  # 聚光：其他地方压暗
        yy, xx = np.mgrid[0:H:4, 0:W:4].astype(np.float32)
        d = np.sqrt((xx - g[0]) ** 2 + ((yy - g[1] - 60) / 1.15) ** 2)
        m = np.clip((d - 170) / 160, 0, 1) * 0.55 * gl
        m = cv2.resize(m, (W, H))[..., None]
        cv *= 1 - m
    p = eo(prog(t, T_653[2], T_653[2] + 0.25))
    col = AMBER
    dashed(cv, (c[0], c[1] + 30), (g[0], g[1] - 40), p, col, 5, 0.9, phase=t * 1.6, glow=0.3)
    k = 1 + 0.3 * (1 - gl)
    brk(cv, (g[0] - 90 * k, g[1] - 100 * k, g[0] + 90 * k, g[1] + 85 * k), max(p, gl), col, 34, 5, 1.0, glow=0.4)
    o, ks = stamp(t, T_GUO, 0.24, 0.2)
    if o > 0:
        lay = tag("锅盖头", True, 64)
        place(cv, lay, g[0] - lay.w / 2 + lay.w * (1 - ks) / 2, g[1] - 130 - lay.h + lay.h * (1 - ks) / 2, ks, o)


def draw_653(cv, t):
    """右上角数字：6 · 5 · 3 依次点亮（垫一块深色底，压在亮墙灯上也看得清）。"""
    o0 = eo(prog(t, T_653[0], T_653[0] + 0.2))
    if o0 > 0:
        w_, h_ = 430, 170
        m = rr_fill(w_, h_, 30)
        place(cv, L(np.zeros((h_, w_, 3), np.float32), m * 0.72), 1695 - w_ / 2, 190 - h_ / 2, op=o0)
    for i, (n, t0) in enumerate(zip("653", T_653)):
        o, k = stamp(t, t0, 0.20, 0.3)
        if o <= 0:
            continue
        cur = (i == 2 and t >= t0) or (i < 2 and t0 <= t < T_653[i + 1])
        x = 1560 + i * 140
        col = AMBER if cur else CREAM * 0.8
        put_text(cv, n, x, 190, 130 if cur else 96, tuple(col), SERIF, anchor="mm", op=o, s_=k, glow=0.3 if cur else 0)


# ------------------------------------------------------------------ 105.5–112.9：“看见”→ 眼神 = 情绪 + 视线（爆裂鼓手结尾的对视）
# 片段时间（素材包/眼神演示/爆裂鼓手-眼神片段.mp4）：A 鼓手中近景（镜头往下摇，眼睛入画）0.65–2.78；B 老师眼睛特写 2.78–4.28；
# C 鼓手特写含泪 4.28–5.62；D 老师特写 5.62–8.32；F 老师眯眼笑 9.78–10.78（10.4 以后糊，不用）。
#   105.55–107.28 全屏 A（0.66 倍）→ 107.28–107.58 缩成左窗，右窗老师滑进来；
#   107.49 “看见”：左窗换成 C，两道视线虚线箭头在两人眼睛之间来回；
#   109.42–109.82 左窗退出，右窗放大成全屏，B 溶到 D（同一机位）；“眼神 = 情绪 + 视线”面板在下方；
#   111.95 切到 F（老师眯眼笑），情绪值“审视”翻成“认可”，视线不变（还是盯住鼓手）。
SEE_IN, SEE_OUT = 105.55, 112.90
T_DUO = 111.95                                                 # 切到老师眯眼笑（情绪翻牌）
SP0, SP1 = 107.28, 107.58                                      # 进分屏
EX0, EX1 = 109.42, 109.82                                      # 出分屏，老师放大成全屏
XA = (107.43, 107.53)                                          # 左窗 A → C 交叉
XB = (109.55, 109.69)                                          # B → D 交叉
PANW, PANH, PANY = 880, 495, 250
LRECT = (60, PANY, PANW, PANH)
RRECT = (980, PANY, PANW, PANH)
MAP_A = [(105.55, 1.50), (107.48, 2.77)]
MAP_C = [(107.40, 4.29), (109.82, 5.60)]
MAP_B = [(107.25, 2.80), (109.69, 4.26)]
MAP_D = [(109.50, 5.64), (111.95, 8.02)]
MAP_F = [(111.95, 9.82), (112.95, 10.38)]


def _mp(m, t):
    xs, ys = zip(*m)
    return float(np.interp(t, xs, ys))


def wl_get(name, src, blend=True):
    """片段时间 src 的帧（float32）；blend：相邻两帧按小数部分混合，慢放不一卡一卡。"""
    a = math.floor(src * 60 + 1e-6) / 60; f = src * 60 - math.floor(src * 60 + 1e-6)
    fa = f32(RR(name).get(a))
    if not blend or f < 0.02:
        return fa
    fb = f32(RR(name + "2").get(a + 1 / 60))
    return fa * (1 - f) + fb * f


def lerp_rect(r0, r1, q):
    return tuple(lerp(u, v, q) for u, v in zip(r0, r1))


def put_rect(out, img, rect, op=1.0, rad=22):
    x, y, w, h = rect
    if w >= W - 0.5 and h >= H - 0.5 and abs(x) < 0.5 and abs(y) < 0.5:
        out[:] = out * (1 - op) + img * op
        return
    wi, hi = max(4, int(round(w))), max(4, int(round(h)))
    im = cv2.resize(img, (wi, hi), interpolation=cv2.INTER_AREA)
    draw_panel(out, im, x, y, r=rad, op=op, border=0.18)


def to_scr(P, rect):
    x, y, w, h = rect
    return np.array([x + P[0] * w / W, y + P[1] * h / H], np.float32)


def eye_brk(out, L_, R_, d, rect, k, col, op, glow):
    s = rect[2] / W
    hw, hh = 0.26 * d * s * k, 0.13 * d * s * k
    for P in (L_, R_):
        q = to_scr(P, rect)
        bx0 = max(rect[0] + 12, q[0] - hw); bx1 = min(rect[0] + rect[2] - 12, q[0] + hw)
        by0 = max(rect[1] + 12, q[1] - hh); by1 = min(rect[1] + rect[3] - 12, q[1] + hh)
        if bx1 - bx0 > 20 and by1 - by0 > 20:
            brk(out, (bx0, by0, bx1, by1), 1.0, col, 40 * max(s, 0.6), 5 if s > 0.7 else 4, op, glow=glow)


def roll(cv, old, new, q, x, y, size, col):
    """数值翻牌：旧的往上走、淡出，新的从下面上来。x 是中心。"""
    if q <= 0:
        put_text(cv, old, x, y, size, col, SANSB, anchor="mt", shadow=0.7)
        return
    if q >= 1:
        put_text(cv, new, x, y, size, col, SANSB, anchor="mt", shadow=0.7)
        return
    e = eio(q)
    put_text(cv, old, x, y - 40 * e, size, col, SANSB, anchor="mt", op=1 - e, shadow=0.7)
    put_text(cv, new, x, y + 40 * (1 - e), size, col, SANSB, anchor="mt", op=e, shadow=0.7)


def arrow(cv, p0, p1, q, col, w=5, op=1.0):
    p0, p1 = np.array(p0, np.float32), np.array(p1, np.float32)
    e = p0 + (p1 - p0) * q
    dashed(cv, p0, e, 1.0, col, w, op, glow=0.3)
    if q > 0.3:
        d = (p1 - p0) / max(np.linalg.norm(p1 - p0), 1e-6); n = np.array([-d[1], d[0]])
        draw_line(cv, [e - d * 26 + n * 16, e, e - d * 26 - n * 16], w, col, op, glow=0.3)


def beat_see(cv, t):
    if t < SEE_IN or t >= SEE_OUT:
        return cv
    fi = eio(prog(t, SEE_IN, SEE_IN + 0.30))
    fo = 1 - eio(prog(t, SEE_OUT - 0.35, SEE_OUT))
    out = cv.copy()
    see = prog(t, T_KANJIAN, T_KANJIAN + 0.35)
    col = GREY_L * (1 - see) + AMBER * see
    sp = eio(prog(t, SP0, SP1)); ex = eio(prog(t, EX0, EX1))
    # ---- 左：鼓手（A 全屏 → 左窗；“看见”时换成 C 特写）
    if t < EX1:
        if t < XA[1]:
            sa = _mp(MAP_A, t); fa = wl_get("wa", min(sa, 2.775))
            if t > XA[0]:
                x = eio(prog(t, *XA)); fa = fa * (1 - x) + wl_get("wx", _mp(MAP_C, t), False) * x
            srcA = sa if t < XA[0] + 0.05 else _mp(MAP_C, t)
        else:
            srcA = _mp(MAP_C, t); fa = wl_get("wa", srcA)
        rect = lerp_rect((0, 0, W, H), LRECT, sp)
        rect = (rect[0] - 1000 * ex, rect[1], rect[2], rect[3])
        put_rect(out, fa, rect, op=1 - ex, rad=22 * sp)
        L_, R_, d = WT.at(srcA)
        bo = eo(prog(t, 106.15, 106.55)) * (1 - ex)
        k = 1.0 + 0.35 * (1 - eback(see, 1.8)) if see > 0 else 1.0 + 0.04 * math.sin(t * 4)
        if bo > 0 and np.isfinite(d):
            eye_brk(out, L_, R_, d, rect, k, col, (0.6 + 0.4 * see) * bo, 0.4 * see)
        A_eyes = (to_scr(L_, rect), to_scr(R_, rect), d * rect[2] / W)
        lo = eo(prog(t, SP1 - 0.05, SP1 + 0.25)) * (1 - ex)
        if lo > 0:
            lay = tag("鼓手", False, 56)
            place(out, lay, rect[0] + rect[2] / 2 - lay.w / 2, PANY + PANH + 22, 1.0, lo)
    # ---- 右：老师（B 右窗 → 放大成全屏 D → 111.95 切 F）
    if t >= SP0:
        if t < XB[0]:
            srcB = _mp(MAP_B, t); fb = wl_get("wb", srcB)
        elif t < XB[1]:
            x = eio(prog(t, *XB)); srcB = _mp(MAP_D, t) if x > 0.5 else _mp(MAP_B, t)
            fb = wl_get("wb", _mp(MAP_B, t), False) * (1 - x) + wl_get("wx", _mp(MAP_D, t), False) * x
        elif t < T_DUO:
            srcB = _mp(MAP_D, t); fb = wl_get("wb", srcB, False)
        else:
            srcB = _mp(MAP_F, t); fb = wl_get("wb", srcB)
        slide = eo(prog(t, SP0 + 0.02, SP1 + 0.02))
        rect = (RRECT[0] + (1 - slide) * 980, RRECT[1], RRECT[2], RRECT[3])
        rect = lerp_rect(rect, (0, 0, W, H), ex)
        put_rect(out, fb, rect, op=1.0, rad=22 * (1 - ex))
        L2, R2, d2 = WT.at(srcB)
        s2 = rect[2] / W
        k = 1.0 + 0.35 * (1 - eback(see, 1.8)) if see > 0 else 1.0 + 0.04 * math.sin(t * 4)
        k2 = prog(t, T_YANSHEN, T_YANSHEN + 0.3)
        if k2 > 0:
            k *= 1 + 0.18 * (1 - eback(k2, 1.6))
        if np.isfinite(d2):
            eye_brk(out, L2, R2, d2, rect, k, col, (0.6 + 0.4 * see) * slide, 0.4 * see)
        lo = eo(prog(t, SP1 - 0.05, SP1 + 0.25)) * (1 - ex)
        if lo > 0:
            lay = tag("老师", False, 56)
            place(out, lay, rect[0] + rect[2] / 2 - lay.w / 2, PANY + PANH + 22, 1.0, lo)
        # ---- “看见”：两道视线在两人眼睛之间一来一回，两圈波纹
        if t < EX1 and t >= T_KANJIAN:
            go = 1 - eio(prog(t, EX0 - 0.15, EX0 + 0.10))
            a0, a1, ad = A_eyes
            b0, b1, bd = to_scr(L2, rect), to_scr(R2, rect), d2 * s2
            pa = np.array([a1[0] + 0.30 * ad, (a0[1] + a1[1]) / 2])          # 鼓手右眼框外
            pb = np.array([b0[0] - 0.30 * bd, (b0[1] + b1[1]) / 2])          # 老师左眼框外
            for j, (p0, p1, dy) in enumerate([(pa, pb, -20), (pb, pa, 20)]):
                q = eo(prog(t, T_KANJIAN + 0.06 + j * 0.16, T_KANJIAN + 0.40 + j * 0.16))
                if q > 0 and go > 0:
                    arrow(out, (p0[0], p0[1] + dy), (p1[0], p1[1] + dy), q, AMBER, 5, go)
            for j in range(2):
                q = prog(t, T_KANJIAN + 0.05 + j * 0.18, T_KANJIAN + 0.75 + j * 0.18)
                if 0 < q < 1:
                    for P, dd in ((a0, ad), (a1, ad), (b0, bd), (b1, bd)):
                        r = lerp(0.08, 0.42, eo(q)) * dd
                        ring = [(P[0] + r * math.cos(u), P[1] + r * 0.62 * math.sin(u)) for u in np.linspace(0, 2 * math.pi, 73)]
                        draw_line(out, ring, 4, AMBER, (1 - q) * 0.9, glow=0.4)
    o, ks = stamp(t, T_KANJIAN, 0.24, 0.2)
    o *= 1 - eio(prog(t, EX0 - 0.15, EX0 + 0.15))
    if o > 0:
        put_text(out, "看见", 960, 135, 170, tuple(AMBER), SERIF, anchor="mm", op=o, s_=ks, glow=0.3)
    # ---- 公式面板（放在下方，眼睛在画面上半）：眼神 = 情绪 + 视线
    po = eo(prog(t, T_YANSHEN - 0.05, T_YANSHEN + 0.25))
    if po > 0:
        DY = 560
        PX0, PY0, PH_ = 380, 40 + DY, 300
        g1 = eio(prog(t, T_QINGXU - 0.15, T_QINGXU + 0.10)); g2 = eio(prog(t, T_SHIXIAN - 0.25, T_SHIXIAN + 0.05))
        PW_ = int(lerp(lerp(440, 760, g1), 1160, g2))
        m = rr_fill(PW_, PH_, 36)
        place(out, L(np.zeros((PH_, PW_, 3), np.float32), m * 0.62), PX0, PY0, op=po)
        o, k_ = stamp(t, T_YANSHEN, 0.24, 0.15)
        put_text(out, "眼神", 440, 78 + DY, 120, tuple(CREAM), SERIF, op=o, s_=k_)
        put_text(out, "=", 700, 88 + DY, 110, tuple(GREY_L), SERIF, op=eo(prog(t, T_YANSHEN + 0.25, T_YANSHEN + 0.45)))
        for lab, t0, cx, v0, v1 in [("情绪", T_QINGXU, 940, "审视", "认可"), ("视线", T_SHIXIAN, 1330, "盯住鼓手", "盯住鼓手")]:
            o, k_ = stamp(t, t0, 0.22, 0.25)
            if o <= 0:
                continue
            lay = tag(lab, True, 92)
            place(out, lay, cx - lay.w * k_ / 2, 86 + DY + lay.h * (1 - k_) / 2, k_, o)
            vo = eo(prog(t, t0 + 0.12, t0 + 0.40))
            if vo > 0:
                if v0 == v1:
                    put_text(out, v0, cx, 86 + DY + lay.h + 18, 54, tuple(CREAM), SANSB, anchor="mt", op=vo, shadow=0.7)
                else:
                    roll(out, v0, v1, prog(t, T_DUO, T_DUO + 0.30), cx, 86 + DY + lay.h + 18, 54, tuple(CREAM))
        if prog(t, T_SHIXIAN - 0.2, T_SHIXIAN) > 0:
            put_text(out, "+", 1135, 96 + DY, 100, tuple(GREY_L), SERIF, op=eo(prog(t, T_SHIXIAN - 0.2, T_SHIXIAN)))
    # 情绪：沿上眼睑描一道弧（审视 → 认可：眯眼笑，弧压低、压扁）；视线：瞳孔上的准星（一直盯着鼓手）
    if t >= EX1:
        L2, R2, d2 = WT.at(srcB)
        q = eo(prog(t, T_QINGXU + 0.05, T_QINGXU + 0.45))
        lid = eio(prog(t, T_DUO, T_DUO + 0.35))
        if q > 0:
            for P in (L2, R2):
                r = 0.17 * d2
                arc = [(P[0] + r * 1.25 * math.cos(a), P[1] - 0.02 * d2 + 0.06 * d2 * lid - r * (1 - 0.55 * lid) * math.sin(a))
                       for a in np.linspace(math.radians(160), math.radians(20), 40)]
                draw_line(out, partial(arc, q), 5, AMBER, 0.95, glow=0.4)
        q = eo(prog(t, T_SHIXIAN + 0.05, T_SHIXIAN + 0.35))
        if q > 0:
            for P in (L2, R2):
                r = 0.07 * d2 * (1 + 0.3 * (1 - q))
                for a in range(4):
                    ang = a * math.pi / 2
                    draw_line(out, [(P[0] + r * math.cos(ang), P[1] + r * math.sin(ang)),
                                    (P[0] + 1.8 * r * math.cos(ang), P[1] + 1.8 * r * math.sin(ang))], 4, AMBER, q, glow=0.3)
    return cv * (1 - fi * fo) + out * (fi * fo)


# ------------------------------------------------------------------ 112.8–131.9：层次感 —— 左边力度曲线（十 → 一），右边原片
NUMS = "十九八七六五四三二一"
CH_FULL = (170, 200, 1420, 600)        # 曲线区 x, y, w, h（数字标在下面）；第37句总结时放大回来
CH_LEFT = (80, 200, 820, 520)
# 每个数字的“力度”（0 底，1 顶）——按原片表演：十加重 → 九到六放慢、压着戏谑 → 最后四秒一路往上
LEVEL = [0.45, 0.34, 0.30, 0.26, 0.24, 0.29, 0.38, 0.52, 0.67, 0.80]   # 顶点也压在“嘶吼”线下面：克制
# 原片里每个数字喊出的时间（按原片音频起音）
NUM_ON = [1.88, 2.88, 3.70, 4.48, 6.52, 7.55, 8.48, 10.50, 12.05, 13.90]
# 右侧小窗：口播时间 → 原片时间（分段线性，段与段之间是硬切）
PANEL_MAP = [
    [(T_CHART, 0.05), (T_TA, 1.62), (117.30, 1.80), (118.86, 2.75)],     # “时间差不多咯”慢放 → 十（拉长）
    [(118.86, 2.75), (120.10, 4.33)],                                    # 九、八（略快）
    [(120.10, 6.10), (121.38, 7.38)],                                    # 跳过人群镜头 → 六落在“戏谑”
    [(121.38, 7.45), (T_ZUIHOU, 8.12)],                                  # 五（全景）
    [(T_ZUIHOU, 8.50), (T_ZUIHOU + 0.80, 9.30)],                         # 四
    [(T_ZUIHOU + 0.80, 10.55), (T_ZUIHOU + 1.50, 11.25)],                # 三（全景）
    [(T_ZUIHOU + 1.50, 12.00), (T_ZUIHOU + 4.32, 14.82)],                # 二、一，之后定格
]
T_QXZY, T_KEZHI2, T_CENGCENG, T_BAOFA, T_SUOYOU, T_DIAOMAN = 126.70, 127.24, 127.90, 129.48, 130.51, 131.45
STEP_T = [T_CENGCENG + j * 0.17 for j in range(5)]          # 五根力量柱依次砸上来
T_SUM = T_QXZY                                                     # 第37句：小窗收走，曲线放大做总结


def panel_src(t):
    seg = PANEL_MAP[0]
    for s_ in PANEL_MAP:
        if t >= s_[0][0]:
            seg = s_
    xs, ys = zip(*seg)
    return float(np.interp(t, xs, ys))


def is_wide(src):
    return 4.35 <= src < 5.283 or 7.5 <= src < 8.467 or 10.5 <= src < 12.0


def up_at(src):
    """原片时间 → 曲线进度（第几个数字，浮点；-1 = 还没开始数）。"""
    if src < NUM_ON[0]:
        return -1.0
    i = max(k for k in range(10) if src >= NUM_ON[k])
    return i - 1 + clamp((src - NUM_ON[i]) / 0.45)              # 喊出这个数的 0.45 秒里，曲线走到它的点上


def chart_up(t):
    if t >= T_SUM:
        return 9.0
    return up_at(panel_src(t))


def _current_num(t):
    if t >= T_SUM:
        return -1
    src = panel_src(t)
    return max([k for k in range(10) if src >= NUM_ON[k]], default=-1)


def num_x(i, t):
    """数字的横向位置（0..1）。“放慢节奏”时九到六之间拉开一点。"""
    sp = eio(prog(t, T_FANGMAN, T_FANGMAN + 0.6)) * (1 - eio(prog(t, T_ZUIHOU, T_ZUIHOU + 0.45)))
    wts = np.ones(9)
    wts[0:4] *= 1 + 0.2 * sp
    wts[4:] *= 1 - 0.15 * sp
    xs = np.concatenate([[0], np.cumsum(wts)]) / wts.sum()
    return 0.05 + 0.92 * xs[i]


def chart_rect(t):
    return r2.rect_lerp(CH_LEFT, CH_FULL, eio(prog(t, T_SUM + 0.10, T_SUM + 0.60)))


def to_xy(rect, u, v):
    x, y, w, h = rect
    return x + w * u, y + h * (1 - v)


def level_at(u):
    if u < 0:
        return 0.0
    n = int(min(8, math.floor(u)))
    return lerp(LEVEL[n], LEVEL[min(9, n + 1)], u - n) if u < 9 else LEVEL[9]


def curve_pts(rect, t, up):
    pts = [to_xy(rect, num_x(0, t), 0)]
    if up < 0:                                                   # 十：一下子顶上去（加重语气）
        q = eback(clamp(up + 1), 1.4)
        b = pts[0]; top = to_xy(rect, num_x(0, t), LEVEL[0])
        return np.array([b, (b[0], lerp(b[1], top[1], q))], np.float32)
    n = int(math.floor(up))
    for i in range(0, n + 1):
        pts.append(to_xy(rect, num_x(i, t), LEVEL[i]))
    if up > n and n < 9:
        a = up - n
        pts.append(to_xy(rect, lerp(num_x(n, t), num_x(n + 1, t), a), lerp(LEVEL[n], LEVEL[n + 1], a)))
    return smooth_poly(pts)


def beat_chart(cv, t):
    if t < T_CHART:
        return
    pin = eo(prog(t, T_CHART + 0.10, T_CHART + 0.50))
    rect = chart_rect(t)
    x, y, w, h = rect
    full = eio(prog(t, T_SUM + 0.10, T_SUM + 0.60))
    # 坐标轴
    axc = np.array([0.55, 0.53, 0.50], np.float32)
    draw_line(cv, [(x, y + h), (x + w * pin, y + h)], 4, axc, 1.0)
    draw_line(cv, [(x, y + h), (x, y + h - h * pin)], 4, axc, 1.0)
    put_text(cv, "力度", x - 10, y - 74, 56, tuple(GREY_L), SANSB, op=pin)
    cur = _current_num(t)
    for i, n in enumerate(NUMS):
        o = eo(prog(t, T_CHART + 0.15 + i * 0.05, T_CHART + 0.45 + i * 0.05))
        if o <= 0:
            continue
        px, py = to_xy(rect, num_x(i, t), 0)
        col = AMBER if cur == i else CREAM * 0.85
        sz = int(lerp(50, 60, full))
        put_text(cv, n, px, py + 18, sz + (6 if cur == i else 0), tuple(col), SERIF, anchor="mt", op=o)
    # 夸张邪魅的嘶吼：一条顶格的灰色虚线，然后划掉
    if t >= T_KUAZHANG:
        q = eio(prog(t, T_KUAZHANG, T_KUAZHANG + 0.5))
        fo = 1 - 0.6 * eio(prog(t, T_TA - 0.4, T_TA))
        fo = fo + (0.75 - fo) * eio(prog(t, T_KEZHI2 - 0.2, T_KEZHI2 + 0.2))   # 讲“克制”时虚线重新亮一点
        p0, p1 = to_xy(rect, 0, 0.97), to_xy(rect, 1, 0.97)
        dashed(cv, p0, p1, q, GREY_L, 5, 0.8 * fo)
        lay = tag("夸张邪魅的嘶吼", False, 52)
        lx, ly = (p0[0] + p1[0]) / 2 - lay.w / 2, p0[1] + 22
        o = eo(prog(t, T_KUAZHANG + 0.1, T_KUAZHANG + 0.4)) * (1 - 0.6 * eio(prog(t, T_TA - 0.4, T_TA))) \
            * (1 - eio(prog(t, T_ZUIHOU, T_ZUIHOU + 0.4)))
        if o > 0:
            place(cv, lay, lx, ly, op=o)
            sp = eio(prog(t, T_KUAZHANG + 0.9, T_KUAZHANG + 1.2))
            if sp > 0:
                draw_line(cv, [(lx - 8, ly + lay.h / 2), (lx - 8 + (lay.w + 16) * sp, ly + lay.h / 2)], 6, RED, o)
                for d_ in (1, -1):
                    draw_line(cv, [(lx + lay.w + 30, ly + lay.h / 2 - 22 * d_), (lx + lay.w + 74, ly + lay.h / 2 + 22 * d_)], 6, RED, o * sp)
    up = chart_up(t)
    # 第37句：胃口吊满 —— 曲线下面从左往右灌满
    fq = prog(t, T_SUOYOU, T_DIAOMAN)                            # 液面从底部往上涨，带一道亮边
    if fq > 0 and up >= 9:
        sm = curve_pts(rect, t, 9.0)
        base_y = y + h
        pg = np.array(list(sm) + [(sm[-1][0], base_y), (sm[0][0], base_y)], np.float32)
        x0_, y0_ = pg.min(0) - 2; x1_, y1_ = pg.max(0) + 2
        mm = np.zeros((int(y1_ - y0_) + 1, int(x1_ - x0_) + 1), np.float32)
        cv2.fillPoly(mm, [((pg - [x0_, y0_]) * 16).astype(np.int32)], 1.0, cv2.LINE_AA, shift=4)
        lvl_y = lerp(base_y, y1_ - (y1_ - y0_) * 1.02, eio(fq)) - y0_     # 液面（局部坐标）
        yy_ = np.arange(mm.shape[0], dtype=np.float32)[:, None]
        xx_ = np.arange(mm.shape[1], dtype=np.float32)[None, :]
        wave = 8 * math.sin(t * 9) * np.sin(xx_ / 70 + t * 6) * (1 - fq)
        below = np.clip((yy_ - (lvl_y + wave)) / 3, 0, 1)
        edge = np.clip(1 - np.abs(yy_ - (lvl_y + wave)) / 5, 0, 1) * (fq < 1)
        pulse = 1 + 0.6 * math.exp(-max(0.0, t - T_DIAOMAN) / 0.15) if t >= T_DIAOMAN else 1.0
        gy = np.linspace(1.0, 0.4, mm.shape[0], dtype=np.float32)[:, None]
        a_ = mm * (below * gy * 0.45 * pulse + edge * 0.9)
        a_ = np.clip(a_, 0, 1)
        place(cv, L(np.ones(mm.shape + (3,), np.float32) * AMBER * a_[..., None], a_), x0_, y0_)
    # 第37句：一层层往上推 —— 五到一，一根根力量柱砸上来（越往后越亮）
    if t >= T_CENGCENG - 0.05:
        bw_ = w * 0.92 / 9 * 0.56
        for j in range(5, 10):
            t0 = STEP_T[j - 5]
            q = prog(t, t0, t0 + 0.20)
            if q <= 0:
                continue
            hq = eback(q, 2.2)
            px, base = to_xy(rect, num_x(j, t), 0)
            _, top = to_xy(rect, 0, LEVEL[j] * hq - 0.035)
            hh_ = int(max(2, base - top)); ww_ = int(bw_)
            a0 = lerp(0.22, 0.62, (j - 5) / 4)
            flash = math.exp(-max(0.0, t - t0 - 0.12) / 0.10) if t >= t0 + 0.12 else 0.0
            col_ = AMBER * (1 + 0.5 * flash)
            gy = np.linspace(1.0, 0.35, hh_, dtype=np.float32)[:, None, None]
            m = np.ones((hh_, ww_, 1), np.float32) * gy * a0
            place(cv, L(np.ones((hh_, ww_, 3), np.float32) * col_ * m, m[..., 0]), px - ww_ / 2, base - hh_)
            draw_line(cv, [(px - ww_ / 2, base - hh_), (px + ww_ / 2, base - hh_)], 6, CREAM, 0.9, glow=0.5 * (1 + flash))
        o, k = stamp(t, STEP_T[2], 0.22, 0.25)
        if o > 0:
            a = to_xy(rect, num_x(5, t), LEVEL[5])
            lay = tag("一层层往上推", True, 64)
            place(cv, lay, a[0] - lay.w - 30 + lay.w * (1 - k) / 2, a[1] + 40 + lay.h * (1 - k) / 2, k, o)
    # 真实曲线
    if up > -1:
        sm = curve_pts(rect, t, up)
        draw_line(cv, sm, 7, AMBER, 1.0, glow=0.5)
        dot(cv, sm[-1][0], sm[-1][1], 12, AMBER, 1.0)
    # 节点标签（第37句开始时前两个先退掉，给台阶让位置）
    off = 1 - eio(prog(t, T_SUM, T_SUM + 0.3))
    for i, lab, t0, op_ in [(0, "加重语气", T_HANCHU - 0.2, off), (4, "放慢 · 戏谑", T_XIXUE, off),
                            (9, "兴奋", T_XINGFEN, 1 - eio(prog(t, T_BAOFA - 0.2, T_BAOFA))), (9, "爆发点", T_BAOFA, 1.0)]:
        o, k = stamp(t, t0, 0.22, 0.2)
        o *= op_
        if o <= 0:
            continue
        px, py = to_xy(rect, num_x(i, t), LEVEL[i])
        lay = tag(lab, True, 56 if i < 9 else (76 if lab == "爆发点" else 64))
        if i == 9 and full > 0.5:                               # 放大以后：顶点标签放在点的右边
            lx, ly = px + 30, py - lay.h / 2
        elif i == 9:                                            # 压缩在左边时：放在点的左边
            lx, ly = px - lay.w - 28, py - lay.h / 2
        else:
            lx, ly = clamp(px - lay.w / 2, x + 10, x + w - lay.w), py - lay.h - 34
        place(cv, lay, lx + lay.w * (1 - k) / 2, ly + lay.h * (1 - k) / 2, k, o)
    # 爆发点：顶点炸开一圈短线
    q = prog(t, T_BAOFA, T_BAOFA + 0.45)
    if q > 0:
        px, py = to_xy(rect, num_x(9, t), LEVEL[9])
        if q < 1:
            for a in np.linspace(0, 2 * math.pi, 14, endpoint=False):
                r0, r1 = lerp(20, 90, eo(q)), lerp(40, 190, eo(q))
                draw_line(cv, [(px + r0 * math.cos(a), py + r0 * math.sin(a)), (px + r1 * math.cos(a), py + r1 * math.sin(a))],
                          7, AMBER, 1 - q, glow=0.6)
        for k_, (d0, dur, amp) in enumerate([(0.0, 0.55, 1.0), (0.10, 0.70, 0.5)]):   # 两道冲击波
            qq = prog(t, T_BAOFA + d0, T_BAOFA + d0 + dur)
            if 0 < qq < 1:
                r = lerp(20, 1500, eo(qq))
                ring = [(px + r * math.cos(a), py + r * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 181)]
                draw_line(cv, ring, int(lerp(10, 3, qq)), AMBER, (1 - qq) * 0.8 * amp, glow=0.5)
        dot(cv, px, py, lerp(34, 14, eo(min(1.0, q * 2))), CREAM, 1.0)
    # 克制：顶点和嘶吼线之间留着的余量
    q = eo(prog(t, T_KEZHI2, T_KEZHI2 + 0.35))
    if q > 0:
        lidq = prog(t, T_KEZHI2, T_KEZHI2 + 0.45)
        press = 14 * math.sin(math.pi * min(1.0, lidq * 1.6)) * (1 - lidq)
        p0, p1 = to_xy(rect, 0, 0.97), to_xy(rect, 1, 0.97)
        draw_line(cv, [(p0[0], p0[1] + press), (p0[0] + (p1[0] - p0[0]) * eo(lidq), p1[1] + press)], 6, CREAM, 0.85, glow=0.3)
        px, py = to_xy(rect, num_x(9, t), LEVEL[9]); _, cy = to_xy(rect, 0, 0.97)
        cy += press
        xa = px - 70
        y0, y1 = py - 10, cy + 10
        ym = lerp(y0, y1, q)
        draw_line(cv, [(xa, y0), (xa, ym)], 4, CREAM, 0.9)
        for yy_, sgn in ((y0, 1), (ym, -1)):
            draw_line(cv, [(xa - 12, yy_ - 12 * sgn), (xa, yy_), (xa + 12, yy_ - 12 * sgn)], 4, CREAM, 0.9 * (q if sgn < 0 else 1))
        lay = tag("克制", True, 56)
        place(cv, lay, xa - lay.w - 20, (y0 + y1) / 2 - lay.h / 2, op=q)
    # 胃口吊满
    o, k = stamp(t, T_DIAOMAN, 0.24, 0.2)
    if o > 0:
        o, k = stamp(t, T_DIAOMAN, 0.16, 0.5)
        put_text(cv, "胃口吊满", x + w * 0.40, y + h * 0.20, 128, tuple(AMBER), SERIF, anchor="mm", op=o, s_=k, glow=0.45)
    # 最后四秒括号
    if t >= T_ZUIHOU:
        q = eo(prog(t, T_ZUIHOU + 0.3, T_ZUIHOU + 0.6)) * (1 - eio(prog(t, T_SUM, T_SUM + 0.3)))
        a, b = to_xy(rect, num_x(6, t) - 0.03, 0), to_xy(rect, num_x(9, t) + 0.03, 0)
        yb = a[1] + 100
        if q > 0:
            draw_line(cv, [(a[0], yb - 14), (a[0], yb), (lerp(a[0], b[0], q), yb)] + ([(b[0], yb), (b[0], yb - 14)] if q >= 1 else []),
                      4, AMBER, q)
            put_text(cv, "最后四秒", (a[0] + b[0]) / 2, yb + 12, 52, tuple(AMBER), SANSB, anchor="mt", op=q, shadow=0.6)


def smooth_poly(pts):
    pts = np.array(pts, np.float32)
    if len(pts) < 3:
        return pts
    out = [pts[0]]
    for i in range(len(pts) - 1):                              # 简单的 Catmull-Rom
        p0 = pts[max(0, i - 1)]; p1 = pts[i]; p2 = pts[i + 1]; p3 = pts[min(len(pts) - 1, i + 2)]
        for s in np.linspace(0, 1, 12)[1:]:
            s2, s3 = s * s, s * s * s
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * s + (2 * p0 - 5 * p1 + 4 * p2 - p3) * s2 + (-p0 + 3 * p1 - 3 * p2 + p3) * s3))
    return np.array(out, np.float32)


def beat_panel(cv, t):
    """右侧原片小窗 + 面部肌肉 / 声量两条表（层次感一开始就在，第37句时收走）。"""
    if t < T_CHART or t >= T_SUM + 0.5:
        return
    p = eo(prog(t, T_CHART + 0.15, T_CHART + 0.55)) * (1 - eio(prog(t, T_SUM, T_SUM + 0.45)))
    if p <= 0:
        return
    src = panel_src(t)
    fr = cd_frame(src, is_wide(src))
    PX, PY, PW, PH = 960, 120, 900, 506
    img = cv2.resize(fr, (PW, PH), interpolation=cv2.INTER_AREA)
    dx = 60 * (1 - eo(prog(t, T_CHART + 0.15, T_CHART + 0.55))) + 120 * eio(prog(t, T_SUM, T_SUM + 0.45))
    draw_panel(cv, img, PX + dx, PY, r=18, border=0.2, amber=0.6, op=p)
    cur = _current_num(t)
    if cur >= 0:
        lay = tag(NUMS[cur], True, 64)
        place(cv, lay, PX + dx + 26, PY + 26, op=p)
    u = up_at(src)
    v = 0.12 if u <= -1 else clamp((level_at(max(0.0, u)) - 0.18) / 0.70)
    v = v * (0.95 + 0.05 * math.sin(t * 23))                    # 一点抖动，像实时电平
    for k_, (lab, off) in enumerate([("面部肌肉", 0.0), ("声量", 0.05)]):
        yy = PY + PH + 34 + k_ * 84
        put_text(cv, lab, PX + dx, yy - 4, 56, tuple(CREAM), SANSB, op=p)
        bx, bw, bh = PX + dx + 270, PW - 270, 34
        m = rr_fill(bw, bh, 10)
        place(cv, L(np.full((bh, bw, 3), 0.22, np.float32) * m[..., None], m), bx, yy + 8, op=p)
        vv = clamp(v - off)
        fw = max(2, int(bw * vv))
        mm = rr_fill(fw, bh, 10)
        grad = np.linspace(0, 1, fw, dtype=np.float32)[None, :, None]
        colr = AMBER * (1 - grad * (vv > 0.8)) + RED * grad * (vv > 0.8)
        place(cv, L(np.broadcast_to(colr, (bh, fw, 3)) * mm[..., None], mm), bx, yy + 8, op=p)
    o, k = stamp(t, T_YONGLI, 0.22, 0.2)
    if o > 0:
        f_ = fnt(SERIF, 60).getlength("越喊越用力")
        put_text(cv, "越喊越用力", PX + dx + PW - f_, PY + PH + 200, 60, tuple(AMBER), SERIF, op=o * p, s_=k)


@functools.lru_cache(maxsize=1)
def _vig():
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    d = np.sqrt(((xx - W / 2) / (W * 0.62)) ** 2 + ((yy - H * 0.45) / (H * 0.62)) ** 2)
    return np.clip(d - 0.35, 0, 1)[..., None].astype(np.float32)


def shake(t):
    """几次很短的震动：力量柱每砸一下轻震，爆发点重震，吊满中震。0.25 秒内衰减干净。"""
    dx = dy = 0.0
    for t0, amp, vert in [(st + 0.12, 5, True) for st in STEP_T] + [(T_BAOFA, 14, False), (T_DIAOMAN, 7, True)]:
        u = t - t0
        if 0 <= u < 0.28:
            e = amp * math.exp(-u / 0.07)
            dy += e * math.cos(u * 70)
            if not vert:
                dx += e * math.sin(u * 83 + 1.3)
    return dx, dy


def sum_fx(cv, t):
    if t < T_SUM:
        return cv
    dark = 0.30 * eio(prog(t, T_SUM, T_SUM + 0.6)) + 0.20 * eio(prog(t, T_CENGCENG, T_BAOFA))
    dark -= 0.15 * eio(prog(t, T_BAOFA, T_BAOFA + 0.3))
    cv = cv * (1 - _vig() * dark)
    dx, dy = shake(t)
    zs = 1.0
    if t >= T_BAOFA:
        u = t - T_BAOFA
        zs += 0.04 * math.exp(-u / 0.12) * min(1.0, u / 0.03)
    if abs(dx) > 0.05 or abs(dy) > 0.05 or zs > 1.0005:
        px, py = to_xy(CH_FULL, num_x(9, t), LEVEL[9])           # 以爆发点为中心推
        M = np.float32([[zs, 0, (1 - zs) * px + dx], [0, zs, (1 - zs) * py + dy]])
        cv = cv2.warpAffine(cv, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    if t >= T_BAOFA:
        f = 0.38 * math.exp(-(t - T_BAOFA) / 0.07)
        if f > 0.004:
            cv = cv * (1 - f) + np.array([1.0, 0.86, 0.62], np.float32) * f
    return cv


def beat_kuazhang_hint(cv, t):
    """层次感从哪来：曲线区中间的“层次感？”。"""
    o = eo(prog(t, T_CHART + 0.2, T_CHART + 0.5)) * (1 - eio(prog(t, T_CHEN2 + 0.1, T_CHEN2 + 0.4)))
    if o > 0:
        x, y, w, h = CH_LEFT
        put_text(cv, "层次感？", x + w / 2, y + h * 0.45, 130, tuple(AMBER), SERIF, anchor="mm", op=o, glow=0.3)


# ------------------------------------------------------------------ 合成（第5版：93.80 以后全部换成 v5.py）
import v5
v5.M = sys.modules[__name__]


def frame(t):
    cv = np.ascontiguousarray(background(t))
    if t < 93.80:
        cv = beat_doc(cv, t)
        cv = beat_title(cv, t)
    else:
        if t < 101.55:
            v5.sec_chai(cv, t)
        v5.sec_tri(cv, t)
        v5.sec_see(cv, t)
        v5.sec_level(cv, t)
    return (np.clip(cv, 0, 1) * 255 + 0.5).astype(np.uint8)


def render_range(a, b, out):
    enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                            "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "15",
                            "-pix_fmt", "yuv420p", "-r", str(FPS), out], stdin=subprocess.PIPE)
    for k in range(a, b):
        enc.stdin.write(frame(T0 + k / FPS).tobytes())
    enc.stdin.close(); enc.wait()


def preview_audio(video, dst, a=T0, b=T1):
    """口播在 v5.G1_AT / v5.G2_AT 停住（插静音），停顿里放原片的“十九八七”“六五”；最后四秒原片声压低垫在口播下面。
    a, b 是成片时间（只预览一段时用）。"""
    vo = os.path.join(ROOT, "我的部分音频.wav")
    g1, g2 = v5.G1_AT, v5.G2_AT
    fc = (f"[1:a]atrim={T0}:{g1},asetpts=N/SR/TB[p0];[1:a]atrim={g1}:{g2},asetpts=N/SR/TB[p1];"
          f"[1:a]atrim={g2}:{v5.T1_OUT - v5.G1 - v5.G2 + 0.3},asetpts=N/SR/TB[p2];"
          f"aevalsrc=0:d={v5.G1}:s=48000:c=stereo[s1];aevalsrc=0:d={v5.G2}:s=48000:c=stereo[s2];"
          "[p0]aresample=48000,aformat=channel_layouts=stereo[q0];[p1]aresample=48000,aformat=channel_layouts=stereo[q1];"
          "[p2]aresample=48000,aformat=channel_layouts=stereo[q2];"
          "[q0][s1][q1][s2][q2]concat=n=5:v=0:a=1[vo];")
    film = [(1.82, 5.05, g1, 1.0), (6.44, 8.40, g2 + v5.G1, 1.0), (8.40, 14.83, g2 + v5.G1 + v5.G2, 0.30)]
    for i, (s0, s1, at, vol) in enumerate(film):
        d = int(round((at - T0) * 1000))
        fc += (f"[2:a]atrim={s0}:{s1},asetpts=N/SR/TB,aresample=48000,aformat=channel_layouts=stereo,"
               f"afade=t=in:d=0.04,afade=t=out:st={s1 - s0 - 0.06}:d=0.06,volume={vol},adelay={d}|{d}[f{i}];")
    fc += (f"[vo][f0][f1][f2]amix=inputs=4:normalize=0:duration=first,"
           f"atrim={a - T0}:{b - T0},asetpts=N/SR/TB[aout]")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", video, "-i", vo, "-i", P_CD, "-filter_complex", fc,
                    "-map", "0:v", "-map", "[aout]", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest", dst],
                   check=True)


def main():
    chk = os.path.join(SEG, "检查"); os.makedirs(chk, exist_ok=True)
    name = "第5版"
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
    preview_audio(out, os.path.join(SEG, f"{name}_口播预览.mp4"))
    print("done", out)


if __name__ == "__main__":
    main()
