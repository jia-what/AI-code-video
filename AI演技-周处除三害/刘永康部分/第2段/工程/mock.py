"""第2段 方案草图：关键帧静帧（不是成片）。输出到 ../方案草图/。"""
import os, sys, subprocess, functools
import numpy as np, cv2
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import importlib.util                                   # 复用第1段的合成/文字工具
_spec = importlib.util.spec_from_file_location("r1", os.path.join(HERE, "..", "..", "第1段", "工程", "render.py"))
r1 = importlib.util.module_from_spec(_spec); sys.modules["r1"] = r1; _spec.loader.exec_module(r1)
import ink as I
from r1 import (W, H, L, place, place_c, put_text, draw_panel, cover, rr_fill, rr_ring, fnt, AMBER, CREAM,
                    GREY, SERIF, SANS, SANSB, shadow_alpha)

SRC = r1.SRC
OUT = os.path.join(HERE, "..", "方案草图"); os.makedirs(OUT, exist_ok=True)
CD = os.path.join(SRC, "倒计时原片/倒计时原片-60帧不跳帧.mp4")
QM = os.path.join(SRC, "他轻蔑、戏谑地开始倒数，越喊越大声.mp4")
CRY = os.path.join(SRC, "夸张哭泣视频制作.mp4")
INKC = tuple(float(c) for c in I.INK)
CD_PRE = "crop=iw:ih*0.76:0:0,crop=ih*16/9:ih"
CRY_PRE = "crop=iw*0.62:ih*0.77:iw*0.17:ih*0.09"        # 水印会从右下跳到左上，居中裁掉两处


@functools.lru_cache(maxsize=64)
def grab(path, t, pre="", w=1920, h=1080):
    vf = (pre + "," if pre else "") + f"scale={w}:{h}:flags=lanczos"
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{t:.3f}", "-i", path, "-frames:v", "1", "-vf", vf,
                          "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(h, w, 3).copy()


def bg(t=0.0):
    return np.ascontiguousarray(r1.R("bg").get(t).astype(np.float32) / 255)


def save(cv, name, label):
    im = Image.fromarray((np.clip(cv, 0, 1) * 255 + 0.5).astype(np.uint8))
    im.save(os.path.join(OUT, name + ".jpg"), quality=92)
    print(name, label)


def rgba_layer(im):
    a = np.asarray(im, np.float32) / 255
    return L(a[..., :3] * a[..., 3:4], a[..., 3].copy())


# ------------------------------------------------------------------ PV（墨线网点）
def ink_frame(img, vign=0.7):
    m = I.person_mask(img)
    o = I.ink(img, line_k=1.5, tone=(0.18, 0.40), cell=7.0)
    o = o * m[..., None] + I.PAPER * (1 - m[..., None])
    e = cv2.morphologyEx((m > 0.5).astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((6, 6))).astype(np.float32)
    e = cv2.GaussianBlur(e, (0, 0), 0.8)
    o = o * (1 - e[..., None]) + I.INK * e[..., None]
    if vign > 0:
        v = (I.paper_vignette(H, W) * vign)[..., None]
        o = o * (1 - v) + I.AMB * v
    return o.astype(np.float32), m


def scale_layer(tilt, size=1.0):
    """墨线天平。tilt>0：左盘下沉。"""
    S = 2; w, h = int(1180 * size), int(760 * size)
    im = Image.new("RGBA", (w * S, h * S), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    ink = (26, 20, 16, 255); amb = (232, 150, 60, 255)
    cx = w * S / 2; top = 90 * S * size; lw = int(12 * S * size)
    d.line((cx, top, cx, h * S - 60 * S * size), fill=ink, width=lw)                      # 立柱
    d.polygon([(cx - 150 * S * size, h * S - 40 * S * size), (cx + 150 * S * size, h * S - 40 * S * size),
               (cx, h * S - 120 * S * size)], fill=ink)                                    # 底座
    import math
    a = math.radians(-12 * tilt); bl = 360 * S * size
    lx, ly = cx - bl * math.cos(a), top - bl * math.sin(a)
    rx, ry = cx + bl * math.cos(a), top + bl * math.sin(a)
    d.line((lx, ly, rx, ry), fill=ink, width=lw)                                            # 横梁
    d.ellipse((cx - 26 * S * size, top - 26 * S * size, cx + 26 * S * size, top + 26 * S * size), fill=amb, outline=ink, width=lw // 2)
    for (px, py, col) in [(lx, ly, amb), (rx, ry, ink)]:
        pw, drop = 150 * S * size, 250 * S * size
        d.line((px, py, px - pw, py + drop), fill=ink, width=lw // 2)
        d.line((px, py, px + pw, py + drop), fill=ink, width=lw // 2)
        d.chord((px - pw - 20 * S * size, py + drop - 70 * S * size, px + pw + 20 * S * size, py + drop + 70 * S * size),
                0, 180, fill=col, outline=ink, width=lw // 2)
    return rgba_layer(im.resize((w, h), Image.LANCZOS))


# ------------------------------------------------------------------ 剧本纸
SCRIPT = ["第 37 场  内景  灵修会大厅  日",
          "",
          "陈桂林站在人群中央，看着满地白衣。",
          "",
          "陈桂林",
          "    时间差不多咯。",
          "    （开始倒数）十——九——八——"]


def script_page(notes=(), gauge=None, blanks=False, w=1180, h=800, title_hl=0.0):
    S = 2
    im = Image.new("RGBA", (w * S, h * S), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    d.rounded_rectangle((0, 0, w * S - 1, h * S - 1), 14 * S, fill=(246, 239, 224, 255))
    y = 50
    for ln in SCRIPT:
        f = fnt(SANSB if ln == "陈桂林" else SANS, 40 * S)
        d.text((60 * S, y * S), ln, font=f, fill=(70, 62, 52, 255)); y += 58
    # 演员批注（琥珀色），右栏
    d.line((60 * S, 470 * S, (w - 60) * S, 470 * S), fill=(214, 196, 168, 255), width=2 * S)
    d.text((60 * S, 490 * S), "开拍前想清楚：", font=fnt(SANSB, 44 * S), fill=(150, 96, 30, 255))
    y = 560
    for i, q in enumerate(notes):
        d.text((60 * S, y * S), f"{'①②③'[i]} {q}", font=fnt(SERIF, 60 * S), fill=(40, 32, 24, 255))
        if blanks:
            x0 = 60 + fnt(SERIF, 60).getlength(f"① {q}") + 30
            d.line((x0 * S, (y + 62) * S, (x0 + 220) * S, (y + 62) * S), fill=(150, 96, 30, 255), width=3 * S)
        y += 76
    if gauge is not None:
        gx, gy, gw = 640, 728, 470
        d.line((gx * S, gy * S, (gx + gw) * S, gy * S), fill=(120, 100, 80, 255), width=4 * S)
        for k in range(11):
            x = gx + gw * k / 10
            d.line((x * S, (gy - 12) * S, x * S, (gy + 12) * S), fill=(120, 100, 80, 255), width=3 * S)
        x = gx + gw * gauge / 10
        d.polygon([(x * S, (gy - 18) * S), ((x - 20) * S, (gy - 52) * S), ((x + 20) * S, (gy - 52) * S)], fill=(232, 150, 60, 255))
        d.text(((x) * S, (gy - 58) * S), f"{gauge} 分", font=fnt(SANSB, 40 * S), fill=(150, 96, 30, 255), anchor="mb")
    return rgba_layer(im.resize((w, h), Image.LANCZOS))


# ------------------------------------------------------------------ 对话界面
CHAT = (210, 60, 1500, 820)          # x, y, w, h（底边 880，避开字幕带）


def chat_window(user_msg=None, typing=None, attach=None):
    x0, y0, w, h = CHAT
    S = 2
    im = Image.new("RGBA", (w * S, h * S), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    d.rounded_rectangle((0, 0, w * S - 1, h * S - 1), 26 * S, fill=(30, 29, 28, 248), outline=(70, 66, 60, 255), width=2 * S)
    d.rounded_rectangle((0, 0, w * S - 1, 84 * S), 26 * S, fill=(40, 38, 36, 255))
    d.rectangle((0, 60 * S, w * S - 1, 84 * S), fill=(40, 38, 36, 255))
    for i, c in enumerate([(236, 106, 94), (244, 190, 80), (98, 196, 98)]):
        d.ellipse(((30 + i * 36) * S, 28 * S, (54 + i * 36) * S, 52 * S), fill=c + (255,))
    d.text((w * S / 2, 42 * S), "和 AI 对话", font=fnt(SANS, 34 * S), fill=(200, 194, 186, 255), anchor="mm")
    # 输入框
    d.rounded_rectangle((40 * S, (h - 140) * S, (w - 40) * S, (h - 36) * S), 22 * S, fill=(44, 42, 40, 255),
                        outline=(240, 168, 72, 200) if typing else (80, 76, 70, 255), width=3 * S)
    if typing:
        d.text((80 * S, (h - 88) * S), typing + "▏", font=fnt(SANS, 56 * S), fill=(240, 234, 222, 255), anchor="lm")
    if attach:
        for i, a in enumerate(attach):
            ax = 80 + i * 300
            d.rounded_rectangle((ax * S, (h - 300) * S, (ax + 270) * S, (h - 170) * S), 16 * S, fill=(246, 239, 224, 255))
            d.text(((ax + 135) * S, (h - 235) * S), a, font=fnt(SANSB, 46 * S), fill=(60, 50, 40, 255), anchor="mm")
    if user_msg:
        f = fnt(SANS, 60 * S); tw = f.getlength(user_msg) / S
        bx1 = w - 60; bx0 = bx1 - tw - 90
        d.rounded_rectangle((bx0 * S, 120 * S, bx1 * S, 230 * S), 30 * S, fill=(240, 168, 72, 255))
        d.text(((bx0 + 45) * S, 175 * S), user_msg, font=f, fill=(30, 24, 18, 255), anchor="lm")
    return rgba_layer(im.resize((w, h), Image.LANCZOS))


def ai_avatar(cv, x, y, r=34):
    S = 2; im = Image.new("RGBA", (r * 2 * S, r * 2 * S), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    d.ellipse((0, 0, r * 2 * S - 1, r * 2 * S - 1), fill=(240, 168, 72, 255))
    d.text((r * S, r * S), "AI", font=fnt(SANSB, int(r * 0.9) * S), fill=(30, 24, 18, 255), anchor="mm")
    place(cv, rgba_layer(im.resize((r * 2, r * 2), Image.LANCZOS)), x, y)


def tag(s, size=56, lit=True):
    S = 2; f = fnt(SANSB, size * S); tw = f.getlength(s) / S
    w, h = int(tw + size * 0.9), int(size * 1.55)
    im = Image.new("RGBA", (w * S, h * S), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    d.rounded_rectangle((0, 0, w * S - 1, h * S - 1), h * S // 2,
                        fill=(240, 168, 72, 240) if lit else (60, 57, 54, 235))
    d.text((w * S / 2, h * S / 2), s, font=f, fill=(30, 24, 18, 255) if lit else (225, 218, 206, 255), anchor="mm")
    return rgba_layer(im.resize((w, h), Image.LANCZOS))


def chain(cv, items, y=54, x=90, lit_last=True):
    """顶部动机链：tag → tag → …"""
    for i, s in enumerate(items):
        lay = tag(s, 52, lit=(i == len(items) - 1) and lit_last)
        place(cv, lay, x, y)
        x += lay.w
        if i < len(items) - 1:
            put_text(cv, "→", x + 14, y + 6, 56, tuple(AMBER), SANSB, shadow=0.6)
            x += 84


def vgrad(cv, side="R", width=820, strength=0.75):
    place(cv, r1.side_grad(side, width, strength), 0, 0)


def footage(t, path=CD, pre=CD_PRE, zoom=1.0, cx=0.5, cy=0.5):
    return cover(grab(path, t, pre), W, H, cx, cy, zoom)


# ================================================================== 关键帧
def f01():   # 23.9 第一招 PV 标题
    img = grab(CD, 2.6, CD_PRE)
    o, _ = ink_frame(img)
    cv = cover((o * 255).astype(np.uint8), W, H, 0.62, 0.5, 1.0)
    cv = np.ascontiguousarray(cv)
    put_text(cv, "第一招", 1500, 120, 96, INKC, SERIF, vertical=True, shadow=0)
    put_text(cv, "理解动机", 1640, 110, 180, INKC, SERIF, vertical=True, shadow=0)
    put_text(cv, "像演员一样", 150, 170, 88, INKC, SERIF, vertical=True, shadow=0)
    save(cv, "f01_23.9_第一招", "PV 标题")


def f02():   # 25.6 墨从眼睛化开 → 真人
    img = grab(CD, 0.30, CD_PRE)
    o, _ = ink_frame(img)
    real = img.astype(np.float32) / 255
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    r = np.sqrt(((xx - 930) / 1.0) ** 2 + ((yy - 430) / 0.8) ** 2)
    noise = cv2.GaussianBlur(np.random.default_rng(3).random((H // 8, W // 8)).astype(np.float32), (0, 0), 2)
    noise = cv2.resize(noise, (W, H)) * 260
    m = np.clip((620 - r + noise - 130) / 40, 0, 1)[..., None]
    cv = o * (1 - m) + real * m
    save(cv, "f02_25.6_墨化开", "PV → 原片（同一构图）")


def f03():   # 27.9 倒数
    cv = footage(2.15); vgrad(cv, "R", 700, 0.7)
    put_text(cv, "倒数", 1640, 200, 150, tuple(AMBER), SERIF, vertical=True, glow=0.3)
    save(cv, "f03_27.9_倒数", "原片 + 强调字")


def f04():   # 31.8 报仇（掏枪）
    cv = footage(6.2, zoom=1.0); vgrad(cv, "R", 760, 0.75)
    put_text(cv, "报仇", 1640, 230, 170, tuple(AMBER), SERIF, vertical=True, glow=0.3)
    chain(cv, ["差点被弄死"], lit_last=False)
    save(cv, "f04_31.8_报仇", "原片特写 + 动机链开始")


def f05():   # 35.4 洗脑
    cv = footage(11.0); vgrad(cv, "R", 760, 0.75)
    put_text(cv, "洗脑", 1640, 230, 170, tuple(AMBER), SERIF, vertical=True, glow=0.3)
    chain(cv, ["差点被弄死", "回来报仇", "杀完BOSS"], lit_last=False)
    save(cv, "f05_35.4_洗脑", "原片白衣信众")


def f06():   # 38.6 10 秒钟逃命
    cv = footage(4.75); vgrad(cv, "R", 820, 0.78)
    cx, cy, R0 = 1560, 470, 190
    S = 2; im = Image.new("RGBA", (R0 * 2 * S + 40, R0 * 2 * S + 40), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    c = R0 * S + 20
    d.ellipse((c - R0 * S, c - R0 * S, c + R0 * S, c + R0 * S), outline=(255, 255, 255, 70), width=10 * S)
    d.arc((c - R0 * S, c - R0 * S, c + R0 * S, c + R0 * S), -90, -90 + 360 * 0.85, fill=(240, 168, 72, 255), width=14 * S)
    lay = rgba_layer(im.resize((R0 * 2 + 20, R0 * 2 + 20), Image.LANCZOS))
    place_c(cv, lay, cx, cy)
    put_text(cv, "10", cx, cy - 20, 190, tuple(CREAM), SERIF, anchor="mm")
    put_text(cv, "秒钟逃命", cx, cy + 300, 76, tuple(AMBER), SERIF, anchor="mm")
    chain(cv, ["差点被弄死", "回来报仇", "全员被洗脑", "“好心”给10秒"])
    save(cv, "f06_38.6_10秒", "原片逃命人群 + 倒计时圈")


def f07():   # 42.6 动机链被压成一句提示词
    cv = bg(5)
    # 被压扁的动机链（残影，往中间吸）
    for i, s in enumerate(["差点被弄死", "回来报仇", "全员被洗脑", "“好心”给10秒"]):
        lay = tag(s, 52, lit=False)
        place_c(cv, lay, 420 + i * 360, 290 + (i % 2) * 18, s=0.92 - 0.04 * i, op=0.35)
    bx, by, bw, bh = 150, 440, 1620, 170
    S = 2; im = Image.new("RGBA", (bw * S, bh * S), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    d.rounded_rectangle((0, 0, bw * S - 1, bh * S - 1), 30 * S, fill=(36, 34, 32, 250), outline=(240, 168, 72, 220), width=3 * S)
    f = fnt(SANS, 64 * S); x = 60 * S
    for seg, hl in [("他", 0), ("轻蔑", 1), ("、", 0), ("戏谑", 1), ("地开始倒数，越喊越大声", 0)]:
        d.text((x, bh * S / 2), seg, font=f, fill=(240, 168, 72, 255) if hl else (240, 234, 222, 255), anchor="lm")
        x += f.getlength(seg)
    d.text((x + 6 * S, bh * S / 2), "▏", font=f, fill=(240, 234, 222, 255), anchor="lm")
    place(cv, rgba_layer(im.resize((bw, bh), Image.LANCZOS)), bx, by)
    put_text(cv, "提示词", bx + 10, by - 100, 64, tuple(GREY), SANSB)
    save(cv, "f07_42.6_压成一句", "动机链 → 一句干巴巴的提示词")


def f08():   # 46.3 AI 只会演出刻板僵硬的反派
    cv = bg(9)
    img = cover(grab(QM, 1.6), 1240, 698)
    draw_panel(cv, img, 120, 110, r=22, border=0.25)
    put_text(cv, "AI 复刻", 150, 130, 56, tuple(CREAM), SANSB, shadow=0.8)
    put_text(cv, "刻板", 1460, 150, 150, tuple(GREY), SERIF, vertical=True)
    put_text(cv, "僵硬", 1640, 330, 150, tuple(GREY), SERIF, vertical=True)
    save(cv, "f08_46.3_刻板僵硬", "反面：轻蔑戏谑复刻片")


def f09():   # 51.0 原片 vs AI 对比（愤怒）
    cv = bg(12)
    pw, ph = 860, 700
    a = cover(grab(CD, 12.35, CD_PRE), pw, ph, 0.5, 0.35, 1.15)
    b = cover(grab(QM, 2.2), pw, ph, 0.5, 0.3, 1.15)
    draw_panel(cv, a, 80, 150, r=22, amber=1.0, border=0)
    draw_panel(cv, b, 980, 150, r=22, border=0.2, dim=0.92)
    put_text(cv, "原片", 100, 50, 64, tuple(AMBER), SANSB)
    put_text(cv, "AI 只写了“轻蔑”", 1000, 50, 64, tuple(GREY), SANSB)
    place(cv, r1.left_grad(pw, ph, 520, 0.0), 80, 150)
    # 关键词：左侧逐个落下，前面的缩成小字
    put_text(cv, "胜券在握 · 狡黠", 120, 620, 56, tuple(CREAM), SANSB, shadow=0.9)
    put_text(cv, "愤怒", 110, 680, 130, tuple(AMBER), SERIF, glow=0.3, shadow=0.9)
    put_text(cv, "轻蔑", 1010, 700, 110, tuple(GREY), SERIF, shadow=0.9)
    save(cv, "f09_51.0_对比", "左原片（关键词随口播落下）/ 右 AI 复刻")


def f10():   # 55.8 审判 / 正义（PV）
    img = grab(CD, 9.4, CD_PRE)
    o, m = ink_frame(img, vign=0)
    cv = np.ones((H, W, 3), np.float32) * I.PAPER
    v = (I.paper_vignette(H, W) * 0.7)[..., None]
    cv = cv * (1 - v) + I.AMB * v
    person = L((o * m[..., None]).astype(np.float32), m.astype(np.float32))
    place(cv, person, -380, 0, s=1.0)
    sc = scale_layer(tilt=1.0, size=0.72)
    place_c(cv, sc, 1240, 430)
    put_text(cv, "审判", 1650, 110, 190, INKC, SERIF, vertical=True, shadow=0)
    put_text(cv, "正义", 950, 640, 96, tuple(float(c) for c in I.BRN), SERIF, shadow=0)
    cv = np.ascontiguousarray(cv)
    save(cv, "f10_55.8_审判", "PV：他心里的天平")


def f11():   # 63.4 开拍前想清楚（剧本批注 + 几分）
    cv = bg(18)
    pg = script_page(notes=["什么反应？", "为什么？", "演到几分？"], gauge=6)
    sa, pad = shadow_alpha(pg.w, pg.h, 14)
    place(cv, L(np.zeros(sa.shape + (3,), np.float32), sa * 0.6), 370 - pad, 60 - pad + 18)
    place(cv, pg, 370, 60)
    put_text(cv, "情绪动机", 120, 120, 110, tuple(AMBER), SERIF, vertical=True, glow=0.2)
    save(cv, "f11_63.4_三个问题", "演员的剧本批注")


def f12():   # 68.9 对话：哭得很大声 → 最大值
    cv = bg(21)
    place(cv, chat_window(user_msg="哭得很大声"), CHAT[0], CHAT[1])
    ai_avatar(cv, CHAT[0] + 50, CHAT[1] + 270)
    img = cover(grab(CRY, 4.4, CRY_PRE, 1190, 832), 640, 448)
    draw_panel(cv, img, CHAT[0] + 140, CHAT[1] + 262, r=18, border=0.2, shadow=0.3)
    # 演技强度表：拉满
    gx, gy = CHAT[0] + 900, CHAT[1] + 250
    put_text(cv, "表演幅度", gx, gy, 56, tuple(CREAM), SANSB)
    for k in range(10):
        on = True
        col = AMBER if k < 8 else np.array([230, 90, 60], np.float32) / 255
        S = 1; lay = L(np.ones((34, 300, 3), np.float32) * (col if on else 0.25), np.ones((34, 300), np.float32))
        place(cv, lay, gx, gy + 470 - k * 40)
    put_text(cv, "拉满", gx + 320, gy + 100, 80, (0.9, 0.36, 0.24), SERIF)
    save(cv, "f12_68.9_哭得很大声", "对话界面：AI 直接演到最大值（已裁掉水印）")


def f13():   # 71.6 可咱又不是演员
    cv = bg(23)
    pg = script_page(notes=["什么反应？", "为什么？", "演到几分？"], blanks=True)
    place(cv, pg, 370, 60, op=0.95)
    put_text(cv, "？", 1430, 250, 300, tuple(AMBER), SERIF, glow=0.3)
    save(cv, "f13_71.6_想不出来", "批注空着，大问号")


def f14():   # 76.2 把剧本丢给它
    cv = bg(25)
    place(cv, chat_window(typing="帮我分析这段戏", attach=["片段 · 1 页", "整集 · 46 页"]), CHAT[0], CHAT[1])
    ai_avatar(cv, CHAT[0] + 50, CHAT[1] + 130)
    put_text(cv, "无所不知的 AI", CHAT[0] + 130, CHAT[1] + 128, 60, tuple(CREAM), SANSB)
    save(cv, "f14_76.2_丢剧本", "剧本页/整集落进输入框")


def f15():   # 80.4 AI 先吃透剧情、推导心理、再设计表演
    cv = bg(27)
    place(cv, chat_window(), CHAT[0], CHAT[1])
    ai_avatar(cv, CHAT[0] + 50, CHAT[1] + 130)
    y = CHAT[1] + 140
    for i, (s, st) in enumerate([("吃透剧情", 2), ("推导人物心理过程", 2), ("设计表演", 1)]):
        col = tuple(CREAM) if st == 2 else tuple(AMBER)
        put_text(cv, ("✓ " if st == 2 else "… ") + s, CHAT[0] + 140, y + i * 130, 80, col, SERIF if True else SANS)
    save(cv, "f15_80.4_AI三步", "AI 回复逐条出现")


def f16():   # 83.9 skill 的前两步
    cv = bg(29)
    head, body = r1.doc_layers()
    x, y = 340, 70
    hb = np.concatenate([head, body[:640]], 0)
    draw_panel(cv, hb, x, y, r=16, border=0.0)
    # 高亮第1步、第2步
    for k, line in enumerate(r1.SKILL_BODY[:9]):
        if line.startswith("## 第 1 步") or line.startswith("## 第 2 步") or line.startswith("## 第1步") or line.startswith("## 第2步"):
            yy = y + 150 + 30 + 70 * k
            hl = L(np.ones((62, 1120, 3), np.float32) * AMBER * 0.35, np.ones((62, 1120), np.float32) * 0.35)
            place(cv, hl, x + 50, yy - 4)
    put_text(cv, "前两步", 1620, 160, 120, tuple(AMBER), SERIF, vertical=True, glow=0.3)
    save(cv, "f16_83.9_前两步", "SKILL.md 前两步高亮")


def sheet():
    fs = sorted(f for f in os.listdir(OUT) if f.startswith("f"))
    ims = [Image.open(os.path.join(OUT, f)).resize((640, 360)) for f in fs]
    cols = 4; rows = (len(ims) + cols - 1) // cols
    S = Image.new("RGB", (640 * cols, 360 * rows), (0, 0, 0))
    for i, im in enumerate(ims):
        S.paste(im, ((i % cols) * 640, (i // cols) * 360))
    S.save(os.path.join(OUT, "00_总览.jpg"), quality=88)


if __name__ == "__main__":
    want = sys.argv[1:]
    for fn in [f01, f02, f03, f04, f05, f06, f07, f08, f09, f10, f11, f12, f13, f14, f15, f16]:
        if not want or fn.__name__ in want:
            fn()
    sheet()
