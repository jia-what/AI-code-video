"""第4段素材的人脸关键点（MediaPipe），缓存到 ../检查/lm4.npz。坐标 = 预裁切后、原始分辨率的画面坐标。"""
import os, sys, math
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
SEG = os.path.dirname(HERE)
SRC = os.path.join(HERE, "..", "..", "..", "素材包")
sys.path.insert(0, os.path.join(HERE, "..", "..", "第2段", "工程"))
import face as F2

CACHE = os.path.join(SEG, "检查", "lm4.npz")
CLIPS = {   # key: (路径, 预裁切, 宽, 高, fps)
    "zm": ("生成夸张油腻炸毛视频.mp4", "crop=iw*0.62:ih:iw*0.19:0", 794, 720, 24),          # 水印在左上/右下，横向裁掉两处
    "zmf": ("生成夸张油腻炸毛视频.mp4", "null", 1280, 720, 24),                              # 同一条，不裁（铺满用）
    "gy": ("案例-哭的程度/哽咽-1.mov", "null", 1920, 1080, 60),
    "yt": ("案例-哭的程度/仰头抽泣-1.mov", "null", 1920, 1080, 60),
    "dk": ("案例-哭的程度/大哭-1.mov", "null", 1920, 1080, 60),
    "fh": ("案例-哭的程度/眼神带着几分不可置信、但还有少许的期待，最终伤心落泪.mp4", "null", 1280, 720, 24),
    "kq": ("夸张哭泣视频制作.mp4", "null", 1920, 1080, 24),                                  # 伪人：单人正脸夸张哭
    "qr": ("情侣吵架表演反面案例生成.mp4", "crop=iw*0.193:ih*0.45:iw*0.667:ih*0.10", 741, 972, 24),  # 三联画右格里的妈妈，放大 3 倍
}


def path(k):
    return os.path.join(SRC, CLIPS[k][0])


def build(only=None):
    out = dict(np.load(CACHE)) if (only and os.path.exists(CACHE)) else {}
    for k, (p, vf, w, h, fps) in CLIPS.items():
        if only and k not in only:
            continue
        pts = F2._detect(os.path.join(SRC, p), vf, w, h)
        out[k] = F2._smooth(pts, fps, [])
        print(k, pts.shape, int(np.isnan(pts[:, 0, 0]).sum()), "帧无脸", flush=True)
    np.savez_compressed(CACHE, **out)


_LM = None


def _gauss1d(x, sigma):
    """沿第 0 轴做高斯平滑（边缘复制）。"""
    if sigma <= 0:
        return x
    r = int(math.ceil(sigma * 3))
    w = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2); w /= w.sum()
    xp = np.concatenate([np.repeat(x[:1], r, 0), x, np.repeat(x[-1:], r, 0)], 0)
    out = np.zeros_like(x)
    for i, wi in enumerate(w):
        out += wi * xp[i:i + len(x)]
    return out


def stabilize(pts, fps, s_rigid=0.035, s_shape=0.085):
    """关键点去抖：整张脸的位置/大小轻平滑（跟得上头动），五官形状重平滑（去掉逐帧抖动）。sigma 以秒计。"""
    P = pts.astype(np.float64).copy()
    ok = ~np.isnan(P[:, 0, 0])
    if ok.sum() < 2:
        return pts
    idx = np.arange(len(P))
    for j in np.where(~ok)[0]:                                  # 空帧：用最近的有效帧补上
        P[j] = P[idx[ok][np.argmin(np.abs(idx[ok] - j))]]
    c = P.mean(1)                                               # (N,2)
    sc = np.sqrt(((P - c[:, None]) ** 2).sum(2).mean(1))        # (N,)
    shape = (P - c[:, None]) / sc[:, None, None]
    c = _gauss1d(c, s_rigid * fps); sc = _gauss1d(sc, s_rigid * fps)
    shape = _gauss1d(shape, s_shape * fps)
    out = (shape * sc[:, None, None] + c[:, None]).astype(np.float32)
    out[~ok] = np.nan
    return out


STAB = {   # 去抖强度（秒）：(位置/大小, 五官形状)。动作慢的素材平滑重一点，嘶吼/扭曲这种快的轻一点
    "fh": (0.07, 0.16), "gy": (0.05, 0.12), "yt": (0.05, 0.12), "dk": (0.05, 0.12),
    "kq": (0.035, 0.08), "zm": (0.03, 0.06), "qr": (0.035, 0.08),
}


def at(k, src):
    global _LM
    if _LM is None:
        _LM = {kk: stabilize(v, CLIPS[kk][4], *STAB.get(kk, (0.035, 0.085))) if kk in CLIPS else v
               for kk, v in dict(np.load(CACHE)).items()}
    pts = _LM[k]; fps = CLIPS[k][4]
    f = src * fps
    i0 = int(np.clip(np.floor(f), 0, len(pts) - 1)); i1 = min(i0 + 1, len(pts) - 1); a = float(np.clip(f - i0, 0, 1))
    for d in range(0, 40):
        for j in (i0 - d, i0 + d):
            if 0 <= j < len(pts) and not np.isnan(pts[j, 0, 0]):
                if j == i0 and not np.isnan(pts[i1, 0, 0]):
                    return pts[i0] * (1 - a) + pts[i1] * a
                return pts[j]
    return None


if __name__ == "__main__":
    build(sys.argv[1:] or None)
