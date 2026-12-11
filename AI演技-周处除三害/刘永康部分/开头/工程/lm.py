"""开头用到的人脸关键点缓存（MediaPipe FaceLandmarker，478 点，坐标按 1920×1080 画面 / 情侣片按 1280×720）。

python3 lm.py   # 生成 ../检查/lm_开头.npz
"""
import os, subprocess
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SEG = os.path.dirname(HERE)
ROOT = os.path.abspath(os.path.join(SEG, "..", ".."))
SRC = os.path.join(ROOT, "素材包")
CACHE = os.path.join(SEG, "检查", "lm_开头.npz")
MODEL = "/tmp/claude-0/s/406207035541/scratchpad/models/face_landmarker.task"
BASE = os.path.join(SEG, "底片", "开头底片.mp4")
EMO = ["轻蔑-1(1)", "委屈-1", "不舍-1", "惊恐-1", "期待-1"]
P_EMO = [os.path.join(SRC, "开头的5个情绪片段", e + ".mov") for e in EMO]
P_CP = os.path.join(SRC, "情侣吵架表演反面案例生成.mp4")


def frames(path, w, h, ss=None, t=None):
    cmd = ["ffmpeg", "-v", "error"] + (["-ss", str(ss)] if ss is not None else []) + ["-i", path] + \
          (["-t", str(t)] if t is not None else []) + ["-vf", f"scale={w}:{h}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    n = w * h * 3
    while True:
        b = p.stdout.read(n)
        if len(b) < n:
            break
        yield np.frombuffer(b, np.uint8).reshape(h, w, 3)
    p.wait()


def detect(path, w, h, nf=1, **kw):
    import mediapipe as mp
    from mediapipe.tasks.python import vision, BaseOptions
    det = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL), num_faces=nf))
    out = []
    for img in frames(path, w, h, **kw):
        r = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(img)))
        a = np.full((nf, 478, 2), np.nan, np.float32)
        fl = sorted(r.face_landmarks, key=lambda f: np.mean([q.x for q in f]))[:nf]
        for i, f in enumerate(fl):
            a[i] = [[q.x * w, q.y * h] for q in f]
        out.append(a)
    return np.array(out)


CP_PANELS = [(0, 426), (426, 853), (853, 1280)]


def detect_crop(path, x0, x1):
    import mediapipe as mp
    from mediapipe.tasks.python import vision, BaseOptions
    det = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL), num_faces=1))
    out = []
    w, h = (x1 - x0) * 2, 1440
    for img in frames(path, 1280, 720):
        c = np.ascontiguousarray(__import__("cv2").resize(img[:, x0:x1], (w, h), interpolation=2))
        r = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=c))
        a = np.full((478, 2), np.nan, np.float32)
        if r.face_landmarks:
            a[:] = [[q.x * w, q.y * h] for q in r.face_landmarks[0]]
        out.append(a)
    return np.array(out)


def smooth(P, k=2):
    Q = P.copy()
    for i in range(len(P)):
        a, b = max(0, i - k), min(len(P), i + k + 1)
        Q[i] = np.nanmean(P[a:b], axis=0)
    return Q


def build():
    d = {}
    for i, p in enumerate(P_EMO):
        d[f"e{i}"] = smooth(detect(p, 1920, 1080)[:, 0])
        print(EMO[i], d[f"e{i}"].shape, np.isnan(d[f"e{i}"][:, 0, 0]).sum())
    d["film"] = detect(BASE, 1920, 1080, ss=1.55, t=0.25)[:, 0]          # 底片开头原片最后几帧（60fps，1.55 起）
    print("film", d["film"].shape, np.isnan(d["film"][:, 0, 0]).sum())
    cps = []
    for k, (x0, x1) in enumerate(CP_PANELS):                         # 三联画：每格单独裁出来放大 2 倍再检测
        a = detect_crop(P_CP, x0, x1)
        a = a / 2.0; a[..., 0] += x0
        cps.append(smooth(a)); print("cp", k, np.isnan(a[:, 0, 0]).sum())
    d["cp"] = np.stack(cps, 1)
    np.savez_compressed(CACHE, **d)


_D = None


def get(k):
    global _D
    if _D is None:
        if not os.path.exists(CACHE):
            build()
        _D = dict(np.load(CACHE))
    return _D[k]


if __name__ == "__main__":
    build()
