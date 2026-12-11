import sys, os
from PIL import Image, ImageDraw, ImageFont
CHK = sys.argv[1]; OUT = sys.argv[2]
F = ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", 30, index=2)
SHEETS = {
 "1_第二招公式": [(85.2, "SKILL.md：第3步亮起"), (86.85, "“怎么写？”"), (88.2, "第二招（换了一帧：喊“十”瞪眼）"),
               (91.95, "一个公式：四项依次盖章"), (92.9, "（去掉顶部公式条）墨开始化开"), (93.3, "墨盖过标题，露出原片")],
 "2_拆解倒计时": [(96.3, "“不是自顾自地数数”：划掉"), (98.2, "互动：视线连向人群"), (99.6, "环顾半周：俯视小图，视线扫过半圈"),
               (100.9, "死死盯住：框住眼睛"), (102.2, "6：视线指向画外"), (102.65, "5：标出背对镜头的锅盖头"),
               (103.3, "3：慢放，视线落到他身上"), (104.7, "锅盖头：聚光+标签")],
 "3_看见_眼神": [(106.4, "预告片：闭眼慢放（5秒后，无水印）"), (107.62, "“看见”：猛地睁眼，框弹开+波纹"),
               (108.2, "睁着眼（之后眨眼、换景别）"), (109.95, "“眼神”：框收紧，公式面板出来"),
               (111.3, "情绪：描出上眼睑，值“好奇”"), (111.85, "+视线：瞳孔上的准星=直视镜头"),
               (112.3, "眼睛往右下躲开：值翻成“心虚 / 往下躲开”"), (112.75, "收走，进层次感")],
 "4_层次感": [(113.2, "层次感？力度坐标"), (116.0, "夸张邪魅的嘶吼：一直顶格"), (118.6, "十：加重语气（1:58.86 你插原片）"),
            (120.9, "九到六拉开=放慢，六：戏谑（2:01.38 插原片）"), (122.4, "最后四秒：右边播原片四"),
            (123.4, "三：全景"), (124.8, "二：越喊越用力"), (126.3, "一：兴奋，顶点仍在嘶吼线下")],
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
