import sys, os
from PIL import Image, ImageDraw, ImageFont
CHK = sys.argv[1]; OUT = sys.argv[2]
F = ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", 30, index=2)
SHEETS = {
 "1_原片倒数到AI复刻": [(27.0, "原片1倍速播（口播26.20=原片0秒）"), (36.0, "动机链+关键词不挡脸"), (38.8, "“好心”给10秒"),
                     (40.5, "39.3后只留原片：二、一"), (41.25, "扫描线：原片→AI复刻"), (43.0, "AI复刻全屏1倍速"),
                     (46.6, "刻板/僵硬，定格褪色"), (47.55, "收成左右对比")],
 "2_表情对比": [(49.4, "胜券在握：嘴角"), (50.4, "狡黠：眼神"), (51.2, "愤怒：眉头"), (52.3, "漫不经心：嘴角"),
              (52.95, "原片放大成全屏"), (54.0, "（审判段未改）")],
 "3_剧本页与对话": [(57.9, "荧光笔划过台词"), (59.55, "盖“情绪动机”章"), (62.6, "钢笔逐条写问题"), (63.6, "刻度回弹到6分"),
               (66.6, "大窗口：打字"), (69.2, "哭到最大值，拉满"), (71.3, "答案栏蹦出问号"), (72.4, "剧本缩成卡片，窗口滑进")],
 "4_丢给AI与流水线": [(73.9, "无所不知的AI"), (75.0, "剧本被丢进拖放区"), (76.5, "片段"), (77.15, "一整集砸进来"),
                  (78.9, "①吃透剧情：划出剧情点"), (80.4, "②剧情点飞上心理曲线"), (81.5, "③设计表演：小窗播原片"), (83.6, "SKILL.md 前两步")],
}
os.makedirs(OUT, exist_ok=True)
for name, items in SHEETS.items():
    tw, th = 960, 540; cols = 2; rows = (len(items) + 1) // 2
    sh = Image.new("RGB", (tw * cols, (th + 50) * rows), (18, 18, 18)); d = ImageDraw.Draw(sh)
    for k, (t, cap) in enumerate(items):
        im = Image.open(os.path.join(CHK, f"still_{t:06.2f}.png")).convert("RGB").resize((tw, th), Image.LANCZOS)
        x, y = (k % cols) * tw, (k // cols) * (th + 50)
        sh.paste(im, (x, y + 50))
        m, s = divmod(t, 60)
        d.text((x + 14, y + 8), f"{int(m)}:{s:05.2f}  {cap}", font=F, fill=(240, 200, 140))
    sh.save(os.path.join(OUT, f"{name}.jpg"), quality=88)
