"""关键静帧拼图：python3 sheets.py"""
import os
from PIL import Image, ImageDraw, ImageFont
HERE = os.path.dirname(os.path.abspath(__file__)); SEG = os.path.dirname(HERE)
CHK = os.path.join(SEG, "检查"); OUT = os.path.join(SEG, "静帧_第2版")
F = ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", 30, index=2)
F2 = ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc", 24, index=2)
SHEETS = [
    ("1_原片转复刻片", "1.77–2.45 黑屏：扫描线把原片扫成人脸网格 → 网格变形成“轻蔑”的脸 → 复刻片显形（口播“练成了skill”）",
     [(1.70, "原片最后一帧"), (1.90, "扫描线扫过，留下人脸网格"), (2.20, "网格变形到复刻片的脸"), (2.50, "复刻片显形，网格淡出")]),
    ("2_复刻片之间的转场", "四个硬切改成“人脸对齐叠化”：两边的脸先对准位置、大小，再交叉淡化，每处 0.4 秒（下面是 轻蔑→委屈）",
     [(4.75, "切点前 0.18 秒"), (4.88, "脸开始对齐"), (4.98, "叠化中"), (5.12, "委屈")]),
    ("3_五个片段汇聚", "19.83–22.17 黑屏：“期待”满屏缩进第 5 格，其他四格依次进场；“细节”沿五官外沿描细线（不压住五官），“层次”眉/眼/嘴三层拉开依次点亮",
     [(20.05, "期待缩小，其他四格进场"), (20.90, "细节：描出五官"), (21.75, "层次：三层拉开、依次点亮"), (22.05, "收场，接你的三招卡片")]),
    ("4_僵硬塑料感对比", "28.08–31.08 黑屏：四宫格收到左边，右边放情侣吵架反面案例；三张脸框出来打“=”（同一个哭法），“僵硬塑料感”盖章",
     [(28.50, "四宫格收到左边，反面案例进场"), (29.20, "AI 人物：框出三张脸"), (30.30, "= 同一个哭法；僵硬塑料感"), (30.85, "整体退场，接 SKILL.md")]),
]
for name, cap, items in SHEETS:
    cw, ch = 960, 540
    M = Image.new("RGB", (cw * 2 + 30, 90 + (ch + 60) * 2), (24, 24, 24)); d = ImageDraw.Draw(M)
    d.text((15, 25), cap, font=F2, fill=(240, 200, 140))
    for i, (t, lab) in enumerate(items):
        x, y = 10 + (i % 2) * (cw + 10), 90 + (i // 2) * (ch + 60)
        M.paste(Image.open(os.path.join(CHK, f"still_{t:06.2f}.png")).resize((cw, ch), Image.LANCZOS), (x, y))
        d.text((x + 5, y + ch + 10), f"{t:.2f}s  {lab}", font=F, fill=(255, 255, 255))
    M.save(os.path.join(OUT, name + ".jpg"), quality=90)
    print(name)
