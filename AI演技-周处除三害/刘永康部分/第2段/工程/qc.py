"""成片自查：帧数/时长、帧间跳变扫描、每秒接触表（时间按口播时间显示）。
用法：python3 qc.py ../第1版.mp4 [起始口播时间，默认 23.0] [接触表间隔秒，默认 1.0]"""
import sys, os, subprocess, json
import numpy as np
from PIL import Image, ImageDraw

path = sys.argv[1]
t0 = float(sys.argv[2]) if len(sys.argv) > 2 else 23.0
step = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
out = os.path.join(os.path.dirname(os.path.abspath(path)), "检查")
info = json.loads(subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-show_entries",
                                  "stream=nb_read_frames,r_frame_rate,width,height:format=duration", "-of", "json", path],
                                 capture_output=True, text=True).stdout)
print(info)
w, h = 480, 270
p = subprocess.Popen(["ffmpeg", "-v", "error", "-i", path, "-vf", f"scale={w}:{h}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                     stdout=subprocess.PIPE)
n = w * h * 3
prev = None; d = []; thumbs = []; k = 0
while True:
    buf = p.stdout.read(n)
    if len(buf) < n:
        break
    f = np.frombuffer(buf, np.uint8).reshape(h, w, 3)
    if prev is not None:
        d.append(float(np.abs(f.astype(np.int16) - prev.astype(np.int16)).mean()))
    if abs((k / 60) / step - round((k / 60) / step)) < 1e-6:
        thumbs.append((k / 60, f.copy()))
    prev = f; k += 1
d = np.array(d)
print("frames", k, "median diff", round(float(np.median(d)), 2))
for i in range(1, len(d) - 1):
    if d[i] > 12 and d[i] > 3 * max(d[i - 1], d[i + 1], 1):
        print(f"spike 口播 {t0 + (i + 1) / 60:7.3f}s  diff={d[i]:.1f}")
cols = 6
sheet = Image.new("RGB", (cols * w, ((len(thumbs) + cols - 1) // cols) * h))
for j, (t, f) in enumerate(thumbs):
    im = Image.fromarray(f)
    ImageDraw.Draw(im).text((6, 6), f"{t0 + t:.1f}", fill=(255, 255, 0))
    sheet.paste(im, ((j % cols) * w, (j // cols) * h))
sheet.save(os.path.join(out, "接触表.jpg"), quality=85)
