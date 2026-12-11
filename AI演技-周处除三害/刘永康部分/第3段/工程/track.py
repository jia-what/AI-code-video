"""全景镜头里的人头跟踪（模板匹配），给“锅盖头”和陈桂林的视线标记用。

python3 track.py     # 生成 ../检查/tracks.json（render.py 缺缓存时自动调用）
坐标系：倒计时原片按 CD_WIDE 裁切（只裁掉底部硬字幕）后缩放到 1920×1080。
"""
import os, json, subprocess
import numpy as np, cv2

HERE = os.path.dirname(os.path.abspath(__file__))
SEG = os.path.dirname(HERE)
P_CD = os.path.join(HERE, "..", "..", "..", "素材包", "倒计时原片", "倒计时原片-60帧不跳帧.mp4")
CD_WIDE = "crop=iw:ih*0.815:0:0,crop=ih*16/9:ih"
CACHE = os.path.join(SEG, "检查", "tracks.json")
# 名字: (镜头起, 镜头止, 第一帧头部中心, 半径)
TARGETS = {
    "E_guo": (7.50, 8.467, (575, 265), 70),     # 五：背对镜头的锅盖头
    "E_chen": (7.50, 8.467, (920, 245), 60),    # 五：陈桂林
    "H_guo": (10.50, 12.0, (1380, 735), 70),    # 三：陈桂林右边低着头的锅盖头
    "H_chen": (10.50, 12.0, (920, 545), 80),    # 三：陈桂林后脑勺
    "H_c1": (10.50, 12.0, (305, 825), 45),      # 三：人群（“互动”连线用）
    "H_c2": (10.50, 12.0, (485, 790), 45),
    "H_c3": (10.50, 12.0, (610, 780), 45),
    "H_c4": (10.50, 12.0, (1560, 830), 45),
}


def frames(t0, t1):
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-ss", f"{t0:.3f}", "-t", f"{t1 - t0:.3f}", "-i", P_CD, "-vf",
                          CD_WIDE + ",scale=1920:1080", "-f", "rawvideo", "-pix_fmt", "gray", "-"], stdout=subprocess.PIPE)
    n = 1920 * 1080; out = []
    while True:
        b = p.stdout.read(n)
        if len(b) < n:
            break
        out.append(np.frombuffer(b, np.uint8).reshape(1080, 1920))
    p.wait()
    return out


def track(t0, t1, xy, R):
    g = frames(t0, t1)
    x, y = xy
    tpl = g[0][y - R:y + R, x - R:x + R].astype(np.float32)
    pts = [(x, y)]
    for k in range(1, len(g)):
        px, py = pts[-1]; S = 60
        x0, y0 = max(0, px - R - S), max(0, py - R - S)
        win = g[k][y0:min(1080, py + R + S), x0:min(1920, px + R + S)].astype(np.float32)
        r = cv2.matchTemplate(win, tpl, cv2.TM_CCOEFF_NORMED)
        _, _, _, ml = cv2.minMaxLoc(r)
        nx, ny = x0 + ml[0] + R, y0 + ml[1] + R
        pts.append((int(nx), int(ny)))
        if k % 6 == 0 and R <= ny <= 1080 - R and R <= nx <= 1920 - R:
            tpl = 0.7 * tpl + 0.3 * g[k][ny - R:ny + R, nx - R:nx + R].astype(np.float32)
    a = np.array(pts, np.float32)                        # 前后 3 帧平滑
    k = np.ones(7) / 7
    sm = np.stack([np.convolve(np.pad(a[:, i], 3, mode="edge"), k, mode="valid") for i in range(2)], 1)
    return sm.tolist()


def build():
    res = {n: {"t0": v[0], "pts": track(*v)} for n, v in TARGETS.items()}
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    json.dump(res, open(CACHE, "w"))
    return res


_T = None


def at(name, src):
    global _T
    if _T is None:
        if not os.path.exists(CACHE):
            build()
        _T = json.load(open(CACHE))
    d = _T[name]
    i = int(np.clip(round((src - d["t0"]) * 60), 0, len(d["pts"]) - 1))
    return d["pts"][i]


if __name__ == "__main__":
    for n, v in build().items():
        print(n, len(v["pts"]), [round(c) for c in v["pts"][0]], [round(c) for c in v["pts"][-1]])
