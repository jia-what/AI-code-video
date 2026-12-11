"""PRAGMATA 预告眼神片段：逐帧跟踪两个瞳孔（模糊后找最暗点；闭眼时沿用上一个位置）。
坐标是 1920×1080 画面坐标；时间用原预告片时间（片段 0 秒 = 原片 5.0 秒）。
缓存 ../检查/prag_eyes.json；at(src) 返回 ((lx,ly),(rx,ry),open)。
"""
import os, json, subprocess
import numpy as np, cv2

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
P_PRAG = os.path.join(ROOT, "素材包", "眼神演示", "PRAGMATA预告-眼神片段.mp4")
PRAG_OFF = 5.0                                   # 片段 0 秒 = 原预告 5.0 秒
CACHE = os.path.join(HERE, "..", "检查", "prag_eyes.json")
W, H = 1920, 1080
INIT_T = 10.0
INIT = [(389, 641), (1249, 626)]                 # 10.0 秒 MediaPipe 虹膜点


def frames():
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", P_PRAG, "-vf", f"fps=30,scale={W}:{H}", "-f", "rawvideo",
                          "-pix_fmt", "gray", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, H, W)


def build():
    fr = frames()
    n = len(fr)
    ts = PRAG_OFF + np.arange(n) / 30.0
    out = np.zeros((n, 2, 2), np.float32); op = np.zeros((n, 2), np.float32)
    i0 = int(round((INIT_T - PRAG_OFF) * 30))

    def step(i, prev):
        g = cv2.GaussianBlur(fr[i], (0, 0), 7).astype(np.float32)
        res = []
        for k, (x, y) in enumerate(prev):
            R = 70
            x0, y0 = int(max(0, x - R)), int(max(0, y - R)); x1, y1 = int(min(W, x + R)), int(min(H, y + R))
            win = g[y0:y1, x0:x1]
            mn = float(win.min()); yy, xx = np.unravel_index(np.argmin(win), win.shape)
            dark = mn < 60
            if dark:
                res.append(((x0 + xx) * 0.6 + x * 0.4, (y0 + yy) * 0.6 + y * 0.4, 1.0))
            else:
                res.append((x, y, 0.0))
        return res

    for rng in (range(i0, n), range(i0, -1, -1)):
        prev = list(INIT)
        for i in rng:
            r = step(i, prev)
            for k in range(2):
                out[i, k] = r[k][:2]; op[i, k] = r[k][2]
            prev = [(r[k][0], r[k][1]) for k in range(2)]
    # 平滑
    for k in range(2):
        for c in range(2):
            out[:, k, c] = cv2.GaussianBlur(out[:, k, c].reshape(-1, 1), (1, 0), 1.5).ravel()
    json.dump({"t": ts.tolist(), "p": out.tolist(), "open": op.tolist()}, open(CACHE, "w"))


_D = None


def load():
    global _D
    if _D is None:
        if not os.path.exists(CACHE):
            build()
        d = json.load(open(CACHE))
        _D = (np.array(d["t"]), np.array(d["p"], np.float32), np.array(d["open"], np.float32))
    return _D


def at(src):
    t, p, o = load()
    i = int(np.clip(round((src - PRAG_OFF) * 30), 0, len(t) - 1))
    return p[i, 0], p[i, 1], float(o[i].mean())


if __name__ == "__main__":
    build()
    t, p, o = load()
    for s in np.arange(5.0, 13.6, 0.5):
        l, r, op = at(s)
        print(f"{s:5.1f}  L {l.round()}  R {r.round()}  open {op:.1f}")
