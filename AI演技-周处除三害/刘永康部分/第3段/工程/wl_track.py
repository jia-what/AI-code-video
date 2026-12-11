"""爆裂鼓手眼神片段：逐帧跟踪两只眼（MediaPipe FaceLandmarker 虹膜点；特写里认不出脸的帧用最暗点跟踪补上）。
坐标是 1920×1080 画面坐标；时间是片段时间（60fps）。
缓存 ../检查/wl_eyes.npz；at(src) 返回 (左眼, 右眼, 两眼角距离)。左/右指画面左右。
"""
import os, subprocess
import numpy as np, cv2

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
P_WL = os.path.join(ROOT, "素材包", "眼神演示", "爆裂鼓手-眼神片段.mp4")
CACHE = os.path.join(HERE, "..", "检查", "wl_eyes.npz")
MODEL = "/tmp/claude-0/s/406207035541/scratchpad/models/face_landmarker.task"
W, H, FPS = 1920, 1080, 60
# 镜头（片段时间）：A 鼓手中近景 / B 老师眼睛特写 / C 鼓手特写含泪 / D 老师特写 / E 鼓手笑 / F 老师眯眼笑
SHOTS = [0.65, 2.783, 4.283, 5.617, 8.317, 9.783, 10.783]


def frames():
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", P_WL, "-vf", f"scale={W}:{H}", "-f", "rawvideo",
                          "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3)


def build():
    import mediapipe as mp
    from mediapipe.tasks.python import vision, BaseOptions
    det = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL), num_faces=1))
    fr = frames()
    n = len(fr)
    P = np.full((n, 2, 2), np.nan, np.float32); D = np.full(n, np.nan, np.float32)
    for i in range(n):
        for s in (1.0, 0.5):                                  # 特写太大时缩小再认
            img = fr[i] if s == 1.0 else cv2.copyMakeBorder(cv2.resize(fr[i], None, fx=s, fy=s), H // 4, H // 4, W // 4, W // 4, cv2.BORDER_CONSTANT)
            r = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(img)))
            if r.face_landmarks:
                h_, w_ = img.shape[:2]
                q = np.array([[a.x * w_, a.y * h_] for a in r.face_landmarks[0]], np.float32)
                if s != 1.0:
                    q = (q - [W // 4, H // 4]) / s
                a, b = q[468], q[473]
                if a[0] > b[0]:
                    a, b = b, a
                P[i] = [a, b]; D[i] = np.linalg.norm(q[33] - q[263])
                break
    np.savez(CACHE, p=P, d=D)
    print("detected", np.isfinite(D).sum(), "/", n)


_D = None


def load():
    global _D
    if _D is None:
        if not os.path.exists(CACHE):
            build()
        z = np.load(CACHE)
        p, d = z["p"].copy(), z["d"].copy()
        n = len(d)
        # 每个镜头内：缺的帧线性补上，再轻微平滑（不跨镜头）
        cuts = [0] + [int(round(c * FPS)) for c in SHOTS] + [n]
        for i0, i1 in zip(cuts[:-1], cuts[1:]):
            i1 = min(i1, n)
            if i1 - i0 < 2:
                continue
            ok = np.isfinite(d[i0:i1])
            if ok.sum() < 2:
                continue
            x = np.arange(i0, i1)
            for arr in [d] + [p[:, k, c] for k in range(2) for c in range(2)]:
                v = np.interp(x, x[ok], arr[i0:i1][ok])
                arr[i0:i1] = cv2.GaussianBlur(v.reshape(-1, 1).astype(np.float32), (1, 0), 1.5).ravel()
        _D = (p, d)
    return _D


def at(src):
    """线性插值到小数帧。"""
    p, d = load()
    f = float(np.clip(src * FPS, 0, len(d) - 1)); i = int(f); j = min(i + 1, len(d) - 1); u = f - i
    q = p[i] * (1 - u) + p[j] * u
    return q[0], q[1], float(d[i] * (1 - u) + d[j] * u)


if __name__ == "__main__":
    build()
