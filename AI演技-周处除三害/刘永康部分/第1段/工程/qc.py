"""成片自查：帧数/时长、帧间跳变扫描、每 0.5 秒接触表。用法：python3 qc.py ../第1版.mp4"""
import sys, os, subprocess, json
import numpy as np
from PIL import Image, ImageDraw

path = sys.argv[1]
out = os.path.join(os.path.dirname(os.path.abspath(path)), "检查")
info = json.loads(subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-show_entries",
                                  "stream=nb_read_frames,r_frame_rate,width,height:format=duration", "-of", "json", path],
                                 capture_output=True, text=True).stdout)
print(info)
w, h = 480, 270
raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-vf", f"scale={w}:{h}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                     capture_output=True).stdout
fr = np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3).astype(np.float32)
d = np.abs(np.diff(fr, axis=0)).mean(axis=(1, 2, 3))
med = np.median(d)
print("frames", len(fr), "median diff", round(float(med), 2))
# 孤立尖峰：比前后都大很多的单帧变化（硬切点会被列出，需对照镜头表人工判断）
for i in range(1, len(d) - 1):
    if d[i] > 12 and d[i] > 3 * max(d[i - 1], d[i + 1], 1):
        print(f"spike {(i + 1) / 60:7.3f}s  diff={d[i]:.1f}")
# 接触表
ts = np.arange(0, len(fr) / 60, 0.5)
cols = 6
sheet = Image.new("RGB", (cols * w, ((len(ts) + cols - 1) // cols) * h))
for k, t in enumerate(ts):
    im = Image.fromarray(fr[min(len(fr) - 1, int(t * 60))].astype(np.uint8))
    ImageDraw.Draw(im).text((6, 6), f"{t:.1f}", fill=(255, 255, 0))
    sheet.paste(im, ((k % cols) * w, (k // cols) * h))
sheet.save(os.path.join(out, "接触表.jpg"), quality=85)
