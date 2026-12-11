"""关键静帧拼图：python3 sheets.py"""
import os
from PIL import Image, ImageDraw, ImageFont
HERE = os.path.dirname(os.path.abspath(__file__)); SEG = os.path.dirname(HERE)
CHK = os.path.join(SEG, "检查"); OUT = os.path.join(SEG, "静帧_第1版")
F = ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", 30, index=2)
F2 = ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc", 24, index=2)
SHEETS = [
    ("1_第一招标题", "0–2.55 黑屏：沿用第2段标题风格。开头结尾的金线展开成纸边 → 网点插画 + 竖排标题 → 墨从眼睛化开，露出下一镜头的原片（插画就是用这一帧画的，位置完全对上）",
     [(0.15, "金线上下分开，纸打开"), (0.80, "第一招 · 像演员一样"), (1.60, "理解动机"), (2.00, "墨从眼睛化开"),
      (2.15, "原片露出来"), (2.35, "接底片 2.55 的原片镜头")]),
    ("2_人群转特写转AI复刻", "45.90–47.63 黑屏：人群镜头推近、虚焦 → 陈桂林特写（原片）对焦 → 琥珀扫描线把原片“重写”成 AI 复刻，接底片 47.63",
     [(45.95, "人群镜头最后一帧往里推"), (46.05, "虚焦叠化"), (46.15, "特写对上焦"), (46.30, "原片特写（如果把这段剧情…）"),
      (47.00, "原片特写（…直接写成）"), (47.50, "47.20 起扫描线往下扫成 AI 复刻，接底片")]),
]
for name, cap, items in SHEETS:
    cw, ch = 640, 360
    M = Image.new("RGB", (cw * 3 + 40, 90 + (ch + 55) * 2), (24, 24, 24)); d = ImageDraw.Draw(M)
    d.text((15, 12), cap[:60], font=F2, fill=(240, 200, 140)); d.text((15, 45), cap[60:], font=F2, fill=(240, 200, 140))
    for i, (t, lab) in enumerate(items):
        x, y = 10 + (i % 3) * (cw + 10), 90 + (i // 3) * (ch + 55)
        M.paste(Image.open(os.path.join(CHK, f"still_{t:06.2f}.png")).resize((cw, ch), Image.LANCZOS), (x, y))
        d.text((x + 5, y + ch + 8), f"{t:.2f}s  {lab}", font=F, fill=(255, 255, 255))
    M.save(os.path.join(OUT, name + ".jpg"), quality=90); print(name)
