"""人脸关键点缓存：倒计时原片（裁切后 1920×1080）和 AI 复刻片（1280×720）逐帧 478 点。

python3 face.py      # 生成 ../检查/landmarks.npz（render.py 缺缓存时也会自动调用）
对比段的表情标记跟着这些点走；同一镜头内前后各 2 帧平滑，跨剪辑点不平滑。
"""
import os, subprocess
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SEG = os.path.dirname(HERE)
SRC = os.path.join(HERE, "..", "..", "..", "素材包")
CACHE = os.path.join(SEG, "检查", "landmarks.npz")
MODEL = "/tmp/claude-0/s/406207035541/scratchpad/models/face_landmarker.task"
CD_PRE = "crop=iw:ih*0.76:0:0,crop=ih*16/9:ih"
CD_CUTS = [4.35, 5.283, 7.5, 8.467, 10.5, 12.0]                      # 原片镜头切点（秒，60 帧不跳帧版）

# 轮廓（MediaPipe FaceMesh 索引）
LIPS = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146, 61]
LIP_UP = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291]
EYE_L = [33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7, 33]
EYE_R = [263, 466, 388, 387, 386, 385, 384, 398, 362, 382, 381, 380, 374, 373, 390, 249, 263]
BROW_L = [70, 63, 105, 66, 107]
BROW_R = [336, 296, 334, 293, 300]


def _frames(path, vf, w, h):
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-i", path, "-vf", vf + f",scale={w}:{h}", "-f", "rawvideo",
                          "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    n = w * h * 3
    while True:
        b = p.stdout.read(n)
        if len(b) < n:
            break
        yield np.frombuffer(b, np.uint8).reshape(h, w, 3)
    p.wait()


def _detect(path, vf, w, h):
    import mediapipe as mp
    from mediapipe.tasks.python import vision, BaseOptions
    if not os.path.exists(MODEL):
        os.makedirs(os.path.dirname(MODEL), exist_ok=True)
        import urllib.request
        urllib.request.urlretrieve("https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/"
                                   "float16/latest/face_landmarker.task", MODEL)
    det = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL), num_faces=1))
    out = []
    for img in _frames(path, vf, w, h):
        r = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(img)))
        if r.face_landmarks:
            out.append([[q.x * w, q.y * h] for q in r.face_landmarks[0]])
        else:
            out.append(None)
    pts = np.full((len(out), 478, 2), np.nan, np.float32)
    for i, o in enumerate(out):
        if o is not None:
            pts[i] = o
    return pts


def _smooth(pts, fps, cuts):
    shot = np.searchsorted(np.array(cuts) * fps, np.arange(len(pts)), side="right")
    res = pts.copy()
    for i in range(len(pts)):
        js = [j for j in range(i - 2, i + 3) if 0 <= j < len(pts) and shot[j] == shot[i] and not np.isnan(pts[j, 0, 0])]
        if js:
            res[i] = pts[js].mean(0)
    return res


def build():
    cd = _smooth(_detect(os.path.join(SRC, "倒计时原片/倒计时原片-60帧不跳帧.mp4"), CD_PRE, 1920, 1080), 60, CD_CUTS)
    qm = _smooth(_detect(os.path.join(SRC, "他轻蔑、戏谑地开始倒数，越喊越大声.mp4"), "null", 1280, 720), 24, [])
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    np.savez_compressed(CACHE, cd=cd, qm=qm)
    return cd, qm


_LM = None


def load():
    global _LM
    if _LM is None:
        if not os.path.exists(CACHE):
            build()
        z = np.load(CACHE)
        _LM = {"cd": (z["cd"], 60.0), "qm": (z["qm"], 24.0)}
        if not os.path.exists(CACHE_DJ):
            dj = _detect(P_DJ, "null", 1920, 1080)
            np.savez_compressed(CACHE_DJ, dj=dj)
        _LM["dj"] = (_stab(np.load(CACHE_DJ)["dj"], 60.0), 60.0)
    return _LM


CACHE_DJ = os.path.join(SEG, "检查", "landmarks_dj.npz")
P_DJ = os.path.join(SRC, "演员动机.mp4")


def _stab(pts, fps, s_rigid=0.06, s_shape=0.14):
    """补齐无脸帧后：整体位置/大小轻平滑，五官形状重平滑（标注框不抖）。"""
    pts = pts.copy(); ok = ~np.isnan(pts[:, 0, 0]); idx = np.nonzero(ok)[0]
    for i in range(len(pts)):
        if not ok[i]:
            pts[i] = pts[idx[np.argmin(np.abs(idx - i))]]
    c = pts.mean(1); sc = np.sqrt(((pts - c[:, None]) ** 2).sum(2).mean(1)); sh = (pts - c[:, None]) / sc[:, None, None]

    def g(x, sig):
        r = max(1, int(sig * fps * 3)); k = np.exp(-0.5 * (np.arange(-r, r + 1) / (sig * fps)) ** 2); k /= k.sum()
        xp = np.concatenate([np.repeat(x[:1], r, 0), x, np.repeat(x[-1:], r, 0)], 0)
        return np.apply_along_axis(lambda v: np.convolve(v, k, "valid"), 0, xp.reshape(len(xp), -1)).reshape(x.shape)
    return (g(c, s_rigid)[:, None] + g(sc, s_rigid)[:, None, None] * g(sh, s_shape)).astype(np.float32)


def at(clip, src):
    """clip 'cd' / 'qm'，src 秒 → (478,2)，找最近的有脸的帧。"""
    pts, fps = load()[clip]
    i = int(np.clip(round(src * fps), 0, len(pts) - 1))
    for d in range(0, 30):
        for j in (i - d, i + d):
            if 0 <= j < len(pts) and not np.isnan(pts[j, 0, 0]):
                return pts[j]
    return None


if __name__ == "__main__":
    cd, qm = build()
    print("cd", cd.shape, int(np.isnan(cd[:, 0, 0]).sum()), "帧无脸；qm", qm.shape, int(np.isnan(qm[:, 0, 0]).sum()), "帧无脸")
