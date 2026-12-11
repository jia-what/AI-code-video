"""眼神演示素材的跟踪缓存（../检查/eyes_track.npz）。

眼神1.mov 男主镜头（0–3.05 秒）：MediaPipe 478 点，坐标系 = crop=1920:1080:330:0 之后的 1920×1080。
眼神2.mov 眼睛特写（1.03–3.70 秒）：清楚的那只眼（画面左上）模板匹配跟踪，坐标系 = crop=1920:1080:540:0。
python3 eyes_track.py
"""
import os, sys, subprocess
import numpy as np, cv2

HERE = os.path.dirname(os.path.abspath(__file__))
SEG = os.path.dirname(HERE)
SRC = os.path.join(HERE, "..", "..", "..", "素材包", "眼神演示")
P_Y1 = os.path.join(SRC, "眼神1.mov")
P_Y2 = os.path.join(SRC, "眼神2.mov")
Y1_CROP = "crop=1920:1080:330:0"
Y2_CROP = "crop=1920:1080:540:0"
CACHE = os.path.join(SEG, "检查", "eyes_track.npz")
Y1_END = 3.05
Y2_RANGE = (1.04, 3.69)
ECU_EYE0 = (722, 432)                      # 1.30 秒时清楚那只眼的瞳孔中心（裁切后坐标）


def frames(path, vf, t0, t1, gray=False):
    pix = "gray" if gray else "rgb24"; c = 1 if gray else 3
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-ss", f"{t0:.3f}", "-t", f"{t1 - t0:.3f}", "-i", path, "-vf", vf,
                          "-f", "rawvideo", "-pix_fmt", pix, "-"], stdout=subprocess.PIPE)
    n = 1920 * 1080 * c
    while True:
        b = p.stdout.read(n)
        if len(b) < n:
            break
        yield np.frombuffer(b, np.uint8).reshape((1080, 1920) if gray else (1080, 1920, 3))
    p.wait()


def stab(pts, fps=60.0, s_rigid=0.05, s_shape=0.12):
    sys.path.insert(0, os.path.join(HERE, "..", "..", "第2段", "工程"))
    import face as F
    return F._stab(pts, fps, s_rigid, s_shape)


def build():
    import mediapipe as mp
    from mediapipe.tasks.python import vision, BaseOptions
    sys.path.insert(0, os.path.join(HERE, "..", "..", "第2段", "工程"))
    import face as F
    det = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=F.MODEL), num_faces=1))
    out = []
    for img in frames(P_Y1, Y1_CROP, 0.0, Y1_END):
        r = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(img)))
        out.append([[q.x * 1920, q.y * 1080] for q in r.face_landmarks[0]] if r.face_landmarks else None)
    y1 = np.full((len(out), 478, 2), np.nan, np.float32)
    for i, o in enumerate(out):
        if o is not None:
            y1[i] = o
    y1 = F._stab(y1, 60.0, 0.05, 0.12)
    # 特写：从 1.30 秒那帧取模板，前后各自跟踪
    g = list(frames(P_Y2, Y2_CROP, *Y2_RANGE, gray=True))
    k0 = int(round((1.30 - Y2_RANGE[0]) * 60))
    x, y = ECU_EYE0; R = 110
    tpl = g[k0][y - R:y + R, x - R:x + R].astype(np.float32)
    pos = np.zeros((len(g), 2), np.float32)
    for order in (range(k0, len(g)), range(k0, -1, -1)):
        px, py = x, y
        for k in order:
            S = 40
            x0, y0 = px - R - S, py - R - S
            win = g[k][y0:py + R + S, x0:px + R + S].astype(np.float32)
            r = cv2.matchTemplate(win, tpl, cv2.TM_CCOEFF_NORMED)
            _, mv, _, ml = cv2.minMaxLoc(r)
            if mv > 0.45:
                px, py = x0 + ml[0] + R, y0 + ml[1] + R
            pos[k] = (px, py)
    # 平滑
    k = np.exp(-0.5 * (np.arange(-12, 13) / 5.0) ** 2); k /= k.sum()
    pp = np.pad(pos, ((12, 12), (0, 0)), mode="edge")
    pos = np.stack([np.convolve(pp[:, j], k, "valid") for j in range(2)], 1).astype(np.float32)
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    np.savez_compressed(CACHE, y1=y1, ecu=pos)


_C = None


def load():
    global _C
    if _C is None:
        if not os.path.exists(CACHE):
            build()
        z = np.load(CACHE)
        _C = {"y1": z["y1"], "ecu": z["ecu"]}
    return _C


def y1_at(src):
    a = load()["y1"]
    return a[int(np.clip(round(src * 60), 0, len(a) - 1))]


def ecu_at(src):
    a = load()["ecu"]
    return a[int(np.clip(round((src - Y2_RANGE[0]) * 60), 0, len(a) - 1))]


if __name__ == "__main__":
    build(); c = load()
    print("y1", c["y1"].shape, "ecu", c["ecu"].shape, c["ecu"][::30].round())
