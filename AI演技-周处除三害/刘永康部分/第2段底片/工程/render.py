"""第2段底片版（用户重剪的 底片2，0–90.9 秒）渲染工程：1920×1080 / 60fps，无声。

底片 = ../底片/底片2.mp4（4K，用户剪好的版本，超过 GitHub 上限不提交）。有画面的地方原样保留，只补两段黑屏：
  ① 0–2.55   “第一招 像演员一样理解动机”：沿用第2段的标题风格（接开头结尾的金线 → 纸从中线打开 → 网点插画 + 竖排标题
              → 墨从眼睛化开露出原片）。插画就用底片 2.55 秒那一帧画，人物位置和下一个镜头完全对上。
  ② 45.90–47.63  人群镜头 → 陈桂林特写（原片）→ 琥珀扫描线把原片“重写”成 AI 复刻。
              底片 47.63 以后就是第2段第3版的画面（底片时间 = 口播时间 + 6.283），这里直接用第2段工程算出同一时刻的画面，保证接得上。

用法：
  python3 render.py                 # 4 进程并行渲染，拼接，生成带底片音频的预览
  python3 render.py --still 1.2     # 渲染底片 1.2 秒那一帧到 ../检查/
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
I = r2.I
from r2 import (W, H, FPS, L, place, put_text, draw_line, clamp, prog, eo, eio, lerp, AMBER, SERIF, Reader, f32, stamp,
                PAPER_IMG, VIG, INKC, INK3)

BASE = os.path.join(SEG, "底片", "底片2.mp4")
WAV = os.path.join(SEG, "底片", "底片2.wav")
NFR = 5453
T_END = NFR / 60

# ------------------------------------------------------------------ 卡点（底片时间）
TITLE_END = 153 / 60                 # 2.550：底片第一个原片镜头（“时间差不多啰”）
T_DIYI, T_XIANG, T_LIJIE = 0.02, 0.48, 1.52     # 第一招 / 像演员一样 / 理解动机（按底片音频）
INK0 = 1.88                          # 墨从眼睛化开
BR0, BR1 = 2754 / 60, 2858 / 60      # 45.900–47.633 黑屏
D2_OFF = 6.283                       # 底片 47.63 以后 = 第2段第3版，底片时间 - 6.283 = 口播时间
XF0, XF1 = BR0, BR0 + 0.36           # 人群 → 特写 推近叠化

RD = {}


def RR(name):
    if name not in RD:
        RD[name] = Reader(*{"base": (BASE, W, H, "")}[name])
    return RD[name]


def base(t):
    return f32(RR("base").get(t))


@functools.lru_cache(maxsize=4)
def base_frame(i):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{i / 60 + 0.002:.4f}", "-i", BASE, "-vf",
                          f"scale={W}:{H}:flags=lanczos", "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(H, W, 3).copy()


# ------------------------------------------------------------------ ① 标题（第2段同款）
@functools.lru_cache(maxsize=1)
def real_img():
    """底片 2.55 秒原片第一帧（标题结束时墨化开露出来的就是它）。"""
    return base_frame(153)


@functools.lru_cache(maxsize=1)
def eye_center():
    import lm_one
    P = lm_one.landmarks(real_img())
    return float((P[33][0] + P[263][0]) / 2), float((P[33][1] + P[263][1]) / 2)


@functools.lru_cache(maxsize=1)
def pv_person():
    """网点插画：先把硬字幕抹掉，再按第2段同样的参数出墨线 + 网点。"""
    img = real_img().copy()
    sub = np.zeros(img.shape[:2], np.uint8)
    reg = img[880:1060, 560:1360].astype(np.int16)
    m = ((reg.min(2) > 200) | (reg.max(2) < 40)).astype(np.uint8) * 255
    m = cv2.dilate(m, np.ones((9, 9), np.uint8))
    sub[880:1060, 560:1360] = m
    img = cv2.inpaint(img, sub, 9, cv2.INPAINT_TELEA)
    m = I.person_mask(img).astype(np.float32)
    o = I.ink(img, line_k=1.5, tone=(0.18, 0.40), cell=7.0)
    e = cv2.morphologyEx((m > 0.5).astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((6, 6))).astype(np.float32)
    e = cv2.GaussianBlur(e, (0, 0), 0.8)
    o = o * (1 - e[..., None]) + INK3 * e[..., None]
    A = np.clip(m + e, 0, 1)
    return L((o * A[..., None]).astype(np.float32), A.astype(np.float32))


@functools.lru_cache(maxsize=1)
def pv_art():
    cv = PAPER_IMG.copy()
    place(cv, pv_person(), 0, 0)
    return cv * (1 - VIG) + I.AMB.astype(np.float32) * VIG


@functools.lru_cache(maxsize=1)
def radial():
    cx, cy = eye_center()
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    return np.sqrt((xx - cx) ** 2 + ((yy - cy) / 0.8) ** 2)


def ink_spread(p):
    R = lerp(-150, 2350, p)
    m = np.clip((R - radial() + r2.ink_noise() - 130) / 40, 0, 1)
    return m[..., None]


TITLES = [("第一招", T_DIYI, 1500, 120, 96), ("像演员一样", T_XIANG, 150, 170, 88), ("理解动机", T_LIJIE, 1640, 110, 180)]


def scene_title(t):
    cv = np.ascontiguousarray(r2.background(23.0 + t))           # 接开头结尾：灰场背景 + 中线金线
    op_paper = eio(prog(t, 0.0, 0.32))
    art = pv_art()
    dev = eo(prog(t, 0.06, 0.50))
    art = PAPER_IMG * (1 - dev) + art * dev
    art = art.copy()
    for s, t0, x, y, size in TITLES:                              # 竖排标题画在纸上，墨化开时一起被“吃掉”
        o, k = stamp(t, t0)
        if o > 0:
            put_text(art, s, x, y, size, INKC, SERIF, vertical=True, op=o, s_=k, shadow=0)
    if t >= INK0:
        m = ink_spread(eio(prog(t, INK0, TITLE_END - 1 / 60)))
        rim = m * (1 - m) * 3.2
        art = art * (1 - m) + f32(real_img()) * m
        art = art * (1 - rim * 0.55)
    half = 540 * op_paper
    y0, y1 = int(round(540 - half)), int(round(540 + half))
    out = cv.copy()
    if y1 > y0:
        out[y0:y1] = art[y0:y1]
    if t < 0.62:                                                  # 两道纸边（开头结尾的金线从 x=1056 往左展开再上下分开）
        lo = 1 - prog(t, 0.36, 0.62)
        xs = lerp(1056, -40, eo(prog(t, 0.0, 0.16)))
        for yy in (540 - half, 540 + half):
            draw_line(out, [(xs, yy), (W + 40, yy)], 4, AMBER, lo, glow=0.9 * lo)
    return out


# ------------------------------------------------------------------ ② 人群 → 特写原片 → 扫描线 → AI 复刻
def seg2_frame(t):
    return f32(r2.frame(t - D2_OFF))


def zoom_about(img, s, cx, cy):
    M = np.float32([[s, 0, cx * (1 - s)], [0, s, cy * (1 - s)]])
    return cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101)


def scene_bridge(t):
    cur = seg2_frame(t)
    if t >= XF1:
        return cur
    q = prog(t, XF0, XF1)
    crowd = f32(base_frame(2753))                                 # 人群镜头最后一帧，往里推
    e = eio(q)
    a = crowd if q <= 0 else zoom_about(crowd, 1 + 0.30 * e, 960, 430)
    b = zoom_about(cur, 1.18 - 0.18 * e, 960, 430)
    sa, sb = 9 * e, 9 * (1 - e)                                   # 推近时前一镜头虚掉、后一镜头对上焦
    if sa > 0.3:
        a = cv2.GaussianBlur(a, (0, 0), sa)
    if sb > 0.3:
        b = cv2.GaussianBlur(b, (0, 0), sb)
    k = clamp((q - 0.10) / 0.75); k = k * k * (3 - 2 * k)
    return a * (1 - k) + b * k


# ------------------------------------------------------------------ 主合成
def frame(t):
    i = int(round(t * 60))
    if i < 153:
        cv = scene_title(t)
    elif 2754 <= i < 2858:
        cv = scene_bridge(t)
    else:
        cv = base(t)
    return (np.clip(cv, 0, 1) * 255 + 0.5).astype(np.uint8)


def render_range(f0, f1, out):
    enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                            "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "15",
                            "-pix_fmt", "yuv420p", out], stdin=subprocess.PIPE)
    for k in range(f0, f1):
        enc.stdin.write(frame(k / FPS).tobytes())
    enc.stdin.close(); enc.wait()


def main():
    from PIL import Image
    chk = os.path.join(SEG, "检查"); os.makedirs(chk, exist_ok=True)
    name = "第2段底片_第1版"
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
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", out, "-i", WAV, "-map", "0:v", "-map", "1:a", "-c:v", "copy",
                    "-c:a", "aac", "-b:a", "192k", "-shortest", os.path.join(SEG, f"{name}_带音频预览.mp4")], check=True)
    print("done", out)


if __name__ == "__main__":
    main()
