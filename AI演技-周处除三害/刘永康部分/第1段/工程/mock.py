"""第1段 画面方案的关键帧草图（静帧 mock，不是成片）。

运行：python3 mock.py  →  输出到 ../方案草图/
"""
import os, subprocess, io
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter, ImageEnhance
import cv2

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))  # AI演技-周处除三害
SRC = os.path.join(ROOT, "素材包")
OUT = os.path.join(os.path.dirname(__file__), "..", "方案草图")
os.makedirs(OUT, exist_ok=True)
W, H = 1920, 1080

AMBER = (240, 168, 72)
CREAM = (243, 236, 222)
SERIF = "/usr/share/fonts/opentype/noto/NotoSerifCJK-Black.ttc"
SANS = "/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc"
SANSB = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"


def font(path, size, idx=2):
    return ImageFont.truetype(path, size, index=idx if path.endswith("ttc") else 0)


def grab(path, t, w=None, h=None):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(t), "-i", path, "-frames:v", "1",
                          "-f", "image2pipe", "-vcodec", "png", "-"], capture_output=True, check=True).stdout
    im = Image.open(io.BytesIO(raw)).convert("RGB")
    if w:
        im = im.resize((w, h), Image.LANCZOS)
    return im


def cover(im, w, h, cx=0.5, cy=0.5, zoom=1.0, crop_bottom=0.0):
    """按 cover 方式裁切到 w×h；crop_bottom 先切掉底部比例（去原片硬字幕）。"""
    iw, ih = im.size
    im = im.crop((0, 0, iw, int(ih * (1 - crop_bottom))))
    iw, ih = im.size
    s = max(w / iw, h / ih) * zoom
    nw, nh = int(iw * s), int(ih * s)
    im = im.resize((nw, nh), Image.LANCZOS)
    x = int((nw - w) * cx); y = int((nh - h) * cy)
    return im.crop((x, y, x + w, y + h))


def rounded_mask(w, h, r):
    m = Image.new("L", (w * 2, h * 2), 0)
    ImageDraw.Draw(m).rounded_rectangle((0, 0, w * 2 - 1, h * 2 - 1), r * 2, fill=255)
    return m.resize((w, h), Image.LANCZOS)


def paste_panel(base, im, x, y, r=18, border=True, shadow=True, dim=0.0):
    w, h = im.size
    if shadow:
        sh = Image.new("RGBA", (w + 120, h + 120), (0, 0, 0, 0))
        ImageDraw.Draw(sh).rounded_rectangle((60, 70, 60 + w, 70 + h), r, fill=(0, 0, 0, 170))
        sh = sh.filter(ImageFilter.GaussianBlur(28))
        base.alpha_composite(sh, (x - 60, y - 60))
    if dim:
        im = ImageEnhance.Brightness(im).enhance(1 - dim)
    base.paste(im, (x, y), rounded_mask(w, h, r))
    if border:
        d = ImageDraw.Draw(base)
        d.rounded_rectangle((x, y, x + w - 1, y + h - 1), r, outline=(255, 255, 255, 46), width=2)


def vtext(base, s, x, y, size, color=AMBER, gap=0.02, fnt=SERIF, glow=True):
    f = font(fnt, size)
    layer = Image.new("RGBA", base.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    yy = y
    for ch in s:
        d.text((x, yy), ch, font=f, fill=color + (255,))
        yy += int(size * (1 + gap))
    if glow:
        g = layer.filter(ImageFilter.GaussianBlur(14))
        base.alpha_composite(Image.eval(g, lambda v: v // 2) if False else g)
    sh = Image.new("RGBA", base.size, (0, 0, 0, 0))
    ImageDraw.Draw(sh)
    base.alpha_composite(layer)


def htext(base, s, x, y, size, color=CREAM, fnt=SERIF, anchor="la", alpha=255):
    d = ImageDraw.Draw(base)
    d.text((x, y), s, font=font(fnt, size), fill=color + (alpha,), anchor=anchor)


def bg(t=3.0):
    im = grab(os.path.join(SRC, "动态灰场背景.mp4"), t).convert("RGBA")
    return im


def safe_guide(base):
    """在草图上画出字幕保护区（成片里不会有）。"""
    d = ImageDraw.Draw(base)
    for x in range(300, 1620, 24):
        d.line((x, 900, x + 12, 900), fill=(255, 80, 80, 150), width=2)
        d.line((x, 1040, x + 12, 1040), fill=(255, 80, 80, 150), width=2)
    d.text((310, 960), "字幕保护区（草图标注，成片里没有）", font=font(SANS, 34), fill=(255, 110, 110, 190))


def label(base, txt):
    d = ImageDraw.Draw(base)
    d.rectangle((0, 0, W, 58), fill=(0, 0, 0, 170))
    d.text((24, 8), txt, font=font(SANS, 34), fill=(255, 230, 120, 255))


def corner_brackets(base, box, L=46, w=5, col=AMBER):
    d = ImageDraw.Draw(base)
    x0, y0, x1, y1 = box
    for (px, py, sx, sy) in [(x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1)]:
        d.line((px, py, px + sx * L, py), fill=col + (255,), width=w)
        d.line((px, py, px, py + sy * L), fill=col + (255,), width=w)


CLIPS5 = [("轻蔑", "开头的5个情绪片段/轻蔑-1(1).mov", 1.25, 0.50),
          ("委屈", "开头的5个情绪片段/委屈-1.mov", 3.0, 0.50),
          ("不舍", "开头的5个情绪片段/不舍-1.mov", 3.4, 0.50),
          ("惊恐", "开头的5个情绪片段/惊恐-1.mov", 0.6, 0.50),
          ("期待", "开头的5个情绪片段/期待-1.mov", 3.1, 0.50)]
COUNTDOWN = os.path.join(SRC, "倒计时原片/倒计时原片-60帧不跳帧.mp4")


def editor(base, x, y, w, h, lines, cursor_line=None, title="陈桂林.skill"):
    win = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(win)
    d.rounded_rectangle((0, 0, w - 1, h - 1), 22, fill=(20, 21, 24, 238), outline=(255, 255, 255, 40), width=2)
    d.rounded_rectangle((0, 0, w - 1, 70), 22, fill=(32, 33, 37, 255))
    d.rectangle((0, 48, w - 1, 70), fill=(32, 33, 37, 255))
    for i, c in enumerate([(236, 95, 90), (240, 190, 80), (98, 200, 110)]):
        d.ellipse((26 + i * 34, 24, 46 + i * 34, 44), fill=c + (255,))
    d.text((140, 14), title, font=font(SANSB, 36), fill=CREAM + (255,))
    fy = 100
    for i, segs in enumerate(lines):
        d.text((26, fy + 6), f"{i + 1}", font=font(MONO, 30), fill=(110, 110, 110, 255))
        xx = 80
        for txt, col in segs:
            f = font(SANS, 42)
            d.text((xx, fy), txt, font=f, fill=col + (255,))
            xx += int(d.textlength(txt, font=f))
        if cursor_line == i:
            d.rectangle((xx + 4, fy + 6, xx + 22, fy + 54), fill=AMBER + (255,))
        fy += 66
    sh = Image.new("RGBA", (w + 100, h + 100), (0, 0, 0, 0))
    ImageDraw.Draw(sh).rounded_rectangle((50, 60, 50 + w, 60 + h), 22, fill=(0, 0, 0, 180))
    base.alpha_composite(sh.filter(ImageFilter.GaussianBlur(24)), (x - 50, y - 50))
    base.alpha_composite(win, (x, y))


KEY = (150, 150, 160); STR = (236, 200, 140); PUN = (200, 200, 200)


def ascii_face(im, cell=16):
    """把画面转成琥珀色字符画。"""
    g = np.asarray(im.convert("L").resize((im.width // cell, im.height // cell), Image.BILINEAR)).astype(float)
    chars = " .:-=+*#%@演技"
    out = Image.new("RGBA", im.size, (14, 14, 16, 255))
    d = ImageDraw.Draw(out)
    f = font(MONO, cell + 2)
    for j in range(g.shape[0]):
        for i in range(g.shape[1]):
            v = g[j, i] / 255
            ch = chars[min(len(chars) - 3, int(v * (len(chars) - 2)))]
            a = int(60 + 195 * v)
            d.text((i * cell, j * cell - 2), ch, font=f, fill=(AMBER[0], AMBER[1], AMBER[2], a))
    return out


# ---------------------------------------------------------------- 帧
def f01():
    b = bg(0.5)
    film = cover(grab(COUNTDOWN, 12.22), W, H, cy=0.28, zoom=1.0, crop_bottom=0.24)
    b.alpha_composite(film.convert("RGBA"))
    vg = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ImageDraw.Draw(vg).rectangle((0, 0, W, H), fill=(0, 0, 0, 0))
    vtext(b, "陈桂林", 1600, 150, 170, color=CREAM)
    label(b, "① 0:00.0–0:01.2  冷开场：原片陈桂林全屏，从 12.0s 起播，开口就是嘶吼（已裁掉原片硬字幕）")
    safe_guide(b); return b


def f02():
    b = bg(1.4)
    pw, ph = 1060, 720
    film = cover(grab(COUNTDOWN, 12.6), pw, ph, cy=0.25, crop_bottom=0.24)
    asc = ascii_face(film)
    cut = int(ph * 0.55)
    mix = film.convert("RGBA").copy()
    mix.paste(asc.crop((0, 0, pw, cut)), (0, 0))
    d = ImageDraw.Draw(mix)
    d.rectangle((0, cut - 3, pw, cut + 3), fill=AMBER + (255,))
    glow = Image.new("RGBA", mix.size, (0, 0, 0, 0))
    ImageDraw.Draw(glow).rectangle((0, cut - 10, pw, cut + 10), fill=AMBER + (160,))
    mix.alpha_composite(glow.filter(ImageFilter.GaussianBlur(12)))
    paste_panel(b, mix.convert("RGB"), 90, 110)
    editor(b, 1200, 170, 640, 560, [
        [("name", KEY), (": ", PUN), ("陈桂林·演技", STR)],
        [("from", KEY), (": ", PUN), ("周处除三害", STR)],
        [("emotions", KEY), (":", PUN)],
        [("  - ", PUN), ("轻蔑", CREAM)],
        [("  - ", PUN), ("委屈", CREAM)],
        [("  - ", PUN)],
    ], cursor_line=5)
    label(b, "② 0:01.2–0:02.1 「练成了skill」：扫描线把表演“编译”成字符，右侧编辑器逐字打出 skill")
    safe_guide(b); return b


def accordion(focus, t_bg=4.0):
    b = bg(t_bg)
    x0, x1, y0, ph = 80, 1840, 100, 780
    gap = 16
    big = 880
    small = (x1 - x0 - big - gap * 4) // 4
    x = x0
    for i, (name, rel, t, cx) in enumerate(CLIPS5):
        w = big if i == focus else small
        im = cover(grab(os.path.join(SRC, rel), t), w, ph, cx=0.5, cy=0.3, zoom=1.0 if i == focus else 1.25)
        paste_panel(b, im, x, y0, dim=0.0 if i == focus else 0.45, shadow=(i == focus))
        if i == focus:
            ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            od = ImageDraw.Draw(ov)
            for k in range(260):
                od.line((x + k, y0, x + k, y0 + ph), fill=(0, 0, 0, int(150 * (1 - k / 260))))
            b.alpha_composite(ov)
            vtext(b, name, x + 40, y0 + 150, 200)
            d = ImageDraw.Draw(b)
            d.rounded_rectangle((x, y0, x + w - 1, y0 + ph - 1), 18, outline=AMBER + (255,), width=4)
        else:
            vtext(b, name, x + w // 2 - 28, y0 + ph - 150, 56, color=(200, 195, 185), glow=False)
        x += w + gap
    return b


def f03():
    b = accordion(1)
    label(b, "③ 0:02.1–0:06.8  五种情绪：手风琴面板，念到哪个词哪条展开（此帧＝委屈 @0:03.36）")
    safe_guide(b); return b


def f04():
    b = bg(6.0)
    name, rel, t, _ = CLIPS5[4]
    pw, ph = 1000, 780
    face = cover(grab(os.path.join(SRC, rel), t), pw, ph, cy=0.3)
    paste_panel(b, face, 90, 100)
    corner_brackets(b, (90 + 300, 100 + 250, 90 + 740, 100 + 420))
    corner_brackets(b, (90 + 380, 100 + 470, 90 + 660, 100 + 580), L=34, w=4)
    htext(b, "细节", 90 + 760, 100 + 250, 64, color=AMBER, fnt=SERIF)
    # 层次：三级台阶
    d = ImageDraw.Draw(b)
    sx, sy = 1190, 840
    steps = [(0.4, 0.95), (1.6, 0.7), (3.4, 0.45)]
    pts = [(sx, sy)]
    for k, (tt, fr) in enumerate(steps):
        th = cover(grab(os.path.join(SRC, rel), tt), 200, 200, cy=0.25, zoom=1.15)
        px, py = sx + k * 210, sy - 170 - k * 190
        paste_panel(b, th, px, py, r=14, dim=0.25 * (2 - k) / 2)
        pts += [(px, py + 200 + 8), (px + 210, py + 200 + 8)]
    d.line(pts[1:], fill=AMBER + (255,), width=5, joint="curve")
    vtext(b, "层次", 1790, 120, 110)
    label(b, "④ 0:06.9–0:09.4 「细节和层次」：角框推到眼和嘴；旁边三级台阶，每级一张越来越强的表情")
    safe_guide(b); return b


def f05():
    """三招预告卡：每张卡放这一招对应的真实素材（卡内是循环播放的视频）。"""
    b = bg(9.0)
    cw, ch, gap = 540, 770, 50
    x0 = (W - cw * 3 - gap * 2) // 2
    pics = [
        ("理解动机", cover(grab(COUNTDOWN, 2.0), cw - 24, 470, cy=0.3, zoom=1.15, crop_bottom=0.24)),
        ("表演公式", cover(grab(os.path.join(SRC, "案例-哭的程度/仰头抽泣-1.mov"), 2.0), cw - 24, 470, cy=0.25, zoom=1.1)),
        ("资产质量", None),
    ]
    # 第三招：白衣服 | 红衣服 左右对半
    wl = cover(grab(os.path.join(SRC, "资产演示/白衣服.mp4"), 3.0), (cw - 24) // 2, 470, cx=0.45, cy=0.3, zoom=1.05)
    rd = cover(grab(os.path.join(SRC, "资产演示/红衣服.mp4"), 3.0), (cw - 24) - (cw - 24) // 2, 470, cx=0.45, cy=0.3, zoom=1.05)
    split = Image.new("RGB", (cw - 24, 470)); split.paste(wl, (0, 0)); split.paste(rd, ((cw - 24) // 2, 0))
    ImageDraw.Draw(split).line(((cw - 24) // 2, 0, (cw - 24) // 2, 470), fill=AMBER, width=4)
    pics[2] = ("资产质量", split)
    for i, (n, (title, pic)) in enumerate(zip("一二三", pics)):
        lit = i == 2  # 此帧：刚亮到第三张
        x, y = x0 + i * (cw + gap), 95 - (24 if lit else 0)
        card = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
        cd = ImageDraw.Draw(card)
        cd.rounded_rectangle((0, 0, cw - 1, ch - 1), 26, fill=(26, 25, 24, 245),
                             outline=AMBER + (255 if lit else 90,), width=4 if lit else 2)
        card.paste(pic, (12, 12), rounded_mask(cw - 24, 470, 18))
        cd.text((40, 512), "第" + n + "招", font=font(SANS, 56), fill=(AMBER if lit else (190, 184, 175)) + (255,))
        cd.text((40, 600), title, font=font(SERIF, 104), fill=(CREAM if lit else (225, 219, 208)) + (255,))
        sh = Image.new("RGBA", (cw + 100, ch + 100), (0, 0, 0, 0))
        ImageDraw.Draw(sh).rounded_rectangle((50, 66, 50 + cw, 66 + ch), 26, fill=(0, 0, 0, 180))
        b.alpha_composite(sh.filter(ImageFilter.GaussianBlur(24)), (x - 50, y - 50))
        b.alpha_composite(card, (x, y))
    label(b, "⑤ 0:09.4–0:11.2 「三招」：三张招式卡依次发出，卡里放这一招对应的素材（此帧＝第三张刚亮）")
    safe_guide(b); return b


def f06():
    b = bg(12.0)
    im = cover(grab(os.path.join(SRC, "../喜怒哀惧/怒.mp4"), 2.5), W, H, cy=0.3)
    b.alpha_composite(im.convert("RGBA"))
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0)); od = ImageDraw.Draw(ov)
    for k in range(700):
        od.line((W - k, 0, W - k, H), fill=(0, 0, 0, int(170 * (1 - k / 700) ** 1.5)))
    b.alpha_composite(ov)
    htext(b, "怒", 1480, 160, 420, color=AMBER)
    # 四格进度
    d = ImageDraw.Draw(b)
    for i, c in enumerate("喜怒哀惧"):
        cx = 1500 + i * 86
        d.text((cx, 720), c, font=font(SERIF, 62), fill=(AMBER if i == 1 else (150, 145, 140)) + (255,))
    label(b, "⑥ 0:11.4–0:14.4 「喜怒哀惧」：全屏快切，严格卡字（喜@12.00 怒@12.26 哀@12.92 惧@13.62）")
    safe_guide(b); return b


def plastic(im):
    a = np.asarray(im).astype(np.uint8)
    s = a
    for _ in range(4):
        s = cv2.bilateralFilter(s, 15, 60, 30)
    hsv = cv2.cvtColor(s, cv2.COLOR_RGB2HSV).astype(float)
    hsv[..., 1] *= 0.55; hsv[..., 2] = np.clip(hsv[..., 2] * 1.08 + 12, 0, 255)
    s = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB).astype(float)
    g = cv2.GaussianBlur(cv2.cvtColor(s.astype(np.uint8), cv2.COLOR_RGB2GRAY), (0, 0), 6).astype(float)
    spec = np.clip((g - 170) * 3.5, 0, 255)[..., None]
    s = np.clip(s + spec * 0.55, 0, 255)
    return Image.fromarray(s.astype(np.uint8))


def f07():
    b = bg(15.0)
    pw, ph = 1360, 780
    real = cover(grab(os.path.join(SRC, "../喜怒哀惧/喜.mp4"), 3.2), pw, ph, cx=0.35, cy=0.3)
    fake = plastic(real)
    # 揭膜：对角线以上是塑料，以下是真实
    m = Image.new("L", (pw, ph), 0)
    md = ImageDraw.Draw(m)
    md.polygon([(0, 0), (pw * 0.78, 0), (pw * 0.18, ph), (0, ph)], fill=255)
    mix = real.copy(); mix.paste(fake, (0, 0), m)
    mix = mix.convert("RGBA")
    # 卷起的膜边
    curl = Image.new("RGBA", (pw, ph), (0, 0, 0, 0)); cd = ImageDraw.Draw(curl)
    cd.polygon([(pw * 0.78, 0), (pw * 0.18, ph), (pw * 0.30, ph), (pw * 0.93, 0)], fill=(235, 228, 222, 150))
    cd.line([(pw * 0.78, 0), (pw * 0.18, ph)], fill=(255, 255, 255, 230), width=3)
    mix.alpha_composite(curl.filter(ImageFilter.GaussianBlur(1.5)))
    paste_panel(b, mix.convert("RGB"), 90, 100)
    vtext(b, "塑料感", 1560, 130, 150, color=(170, 165, 160), glow=False)
    d = ImageDraw.Draw(b)
    d.line((1550, 140, 1730, 600), fill=AMBER + (255,), width=10)
    htext(b, "告别", 1555, 650, 120, color=AMBER)
    label(b, "⑦ 0:15.6–0:18.4 「告别僵硬塑料感」：塑料壳（磨皮+蜡光+去色）像膜一样从一角揭开")
    safe_guide(b); return b


def f08():
    b = bg(19.0)
    pw, ph = 1240, 790
    page = Image.new("RGBA", (pw, ph), (0, 0, 0, 0))
    pd = ImageDraw.Draw(page)
    pd.rounded_rectangle((0, 0, pw - 1, ph - 1), 20, fill=(244, 238, 226, 255))
    pd.text((60, 46), "专业演员级演技 SKILL.md", font=font(SERIF, 66), fill=(40, 34, 28, 255))
    pd.line((60, 140, pw - 60, 140), fill=(200, 160, 100, 255), width=3)
    body = ["（这里放真实的 skill 正文，等你发来后替换）",
            "第 1 步：读剧本，理解处境与动机",
            "第 2 步：推导每个节拍的心理过程",
            "第 3 步：面部表演 × 肢体表演 × 克制 × 递进",
            "眼神 = 情绪 + 视线；嘴巴 = 情绪 + 微动作",
            "反向限制：不五官扭曲，下巴不成 U 字型……"]
    for i, s in enumerate(body):
        pd.text((60, 180 + i * 88), s, font=font(SANS, 44), fill=(70, 62, 54, 255) if i else (170, 120, 60, 255))
    sh = Image.new("RGBA", (pw + 120, ph + 120), (0, 0, 0, 0))
    ImageDraw.Draw(sh).rounded_rectangle((60, 80, 60 + pw, 80 + ph), 20, fill=(0, 0, 0, 190))
    b.alpha_composite(sh.filter(ImageFilter.GaussianBlur(30)), (340 - 60, 70 - 60))
    b.alpha_composite(page, (340, 70))
    # 领取标签
    tag = Image.new("RGBA", (300, 120), (0, 0, 0, 0)); td = ImageDraw.Draw(tag)
    td.rounded_rectangle((0, 0, 299, 119), 60, fill=AMBER + (255,))
    td.text((150, 58), "免费领取", font=font(SANSB, 54), fill=(30, 24, 18, 255), anchor="mm")
    tag = tag.rotate(8, expand=True, resample=Image.BICUBIC)
    b.alpha_composite(tag, (1430, 40))
    label(b, "⑧ 0:18.5–0:21.3 「演技skill准备好了」：skill 文档飞到中央、缓慢上滚，挂“领取”标签")
    safe_guide(b); return b


def thumb(d, cx, cy, s, col):
    d.rounded_rectangle((cx - s * 0.55, cy - s * 0.05, cx - s * 0.32, cy + s * 0.6), int(s * 0.06), fill=col)
    d.rounded_rectangle((cx - s * 0.26, cy - s * 0.05, cx + s * 0.5, cy + s * 0.6), int(s * 0.14), fill=col)
    d.polygon([(cx - s * 0.26, cy + 0.02 * s), (cx - s * 0.05, cy - s * 0.55), (cx + s * 0.12, cy - s * 0.5), (cx + s * 0.05, cy - s * 0.02)], fill=col)


def star(d, cx, cy, r, col):
    import math
    pts = []
    for k in range(10):
        rr = r if k % 2 == 0 else r * 0.45
        a = -math.pi / 2 + k * math.pi / 5
        pts.append((cx + rr * math.cos(a), cy + rr * math.sin(a)))
    d.polygon(pts, fill=col)


def f09():
    b = bg(21.0)
    d = ImageDraw.Draw(b)
    for i, (cx, lit) in enumerate([(W // 2 - 220, True), (W // 2 + 220, False)]):
        d.ellipse((cx - 150, 400 - 150, cx + 150, 400 + 150), fill=(AMBER if lit else (40, 39, 38)) + (255,), outline=AMBER + (255,), width=4)
        col = (30, 24, 18, 255) if lit else AMBER + (255,)
        if i == 0: thumb(d, cx, 400, 170, col)
        else: star(d, cx, 400, 95, col)
    # 鼠标指针
    cx, cy = W // 2 + 250, 440
    d.polygon([(cx, cy), (cx, cy + 110), (cx + 30, cy + 82), (cx + 52, cy + 128), (cx + 72, cy + 118), (cx + 50, cy + 74), (cx + 88, cy + 70)], fill=(250, 250, 250, 255), outline=(20, 20, 20, 255))
    htext(b, "点赞", W // 2 - 220, 600, 70, color=AMBER, anchor="ma")
    htext(b, "收藏", W // 2 + 220, 600, 70, color=CREAM, anchor="ma")
    d.line((200, 820, W - 200, 820), fill=AMBER + (120,), width=3)
    label(b, "⑨ 0:21.5–0:22.8 「点赞收藏我们开讲」：鼠标依次点两个按钮，金线横扫过去接第2段")
    safe_guide(b); return b


if __name__ == "__main__":
    frames = [f01, f02, f03, f04, f05, f06, f07, f08, f09]
    ims = []
    for fn in frames:
        im = fn().convert("RGB")
        p = os.path.join(OUT, fn.__name__ + ".jpg")
        im.save(p, quality=90); ims.append(im); print(p)
    # 总览
    tw, th = 640, 360
    sheet = Image.new("RGB", (tw * 3, th * 3), (0, 0, 0))
    for i, im in enumerate(ims):
        sheet.paste(im.resize((tw, th), Image.LANCZOS), ((i % 3) * tw, (i // 3) * th))
    sheet.save(os.path.join(OUT, "00_总览.jpg"), quality=90)
