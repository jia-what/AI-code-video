"""真实帧 → 墨线 + 网点插画（上一期 PV 风：米色纸、黑墨线、琥珀网点）。"""
import os, numpy as np, cv2
PAPER = np.array([243, 230, 200], np.float32) / 255
INK = np.array([26, 20, 16], np.float32) / 255
AMB = np.array([232, 150, 60], np.float32) / 255
BRN = np.array([120, 66, 28], np.float32) / 255

def halftone(dark, cell=9.0, ang=0.785):
    h, w = dark.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    c, s = np.cos(ang), np.sin(ang)
    u = (xx * c + yy * s) / cell; v = (-xx * s + yy * c) / cell
    du = u - np.round(u); dv = v - np.round(v)
    d = np.sqrt(du * du + dv * dv)                # 到最近网点中心的距离（以格为单位）
    r = np.sqrt(np.clip(dark, 0, 1)) * 0.62
    return np.clip((r - d) * cell * 0.9 + 0.5, 0, 1)

def ink(img_u8, line_k=1.0, tone=(0.30, 0.62), cell=9.0):
    """img_u8: RGB uint8。返回 float32 RGB。"""
    g = cv2.cvtColor(img_u8, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    g = cv2.bilateralFilter(g, 9, 0.12, 5)
    # 线：XDoG
    g1 = cv2.GaussianBlur(g, (0, 0), 1.3); g2 = cv2.GaussianBlur(g, (0, 0), 2.4)
    D = g1 - 0.985 * g2
    line = np.clip((-D - 0.010 / line_k) * 60, 0, 1)
    line = cv2.GaussianBlur(line, (0, 0), 0.6)
    # 色调：暗部实墨、中间调琥珀/棕网点、亮部纸
    lo, hi = tone
    solid = np.clip((lo - g) / 0.06, 0, 1)
    mid = np.clip((hi - g) / (hi - lo), 0, 1)
    dots = halftone(mid, cell)
    out = PAPER[None, None] * np.ones_like(g)[..., None]
    # 中间调：淡琥珀铺底 + 棕网点
    out = out * (1 - 0.35 * mid[..., None]) + AMB * (0.35 * mid[..., None])
    out = out * (1 - dots[..., None]) + BRN * dots[..., None]
    out = out * (1 - solid[..., None]) + INK * solid[..., None]
    out = out * (1 - line[..., None]) + INK * line[..., None]
    return out.astype(np.float32)

def paper_vignette(h, w, cell=12.0):
    """四周的琥珀网点暗角（上一期图一那种）。"""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r = np.sqrt(((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2)
    k = np.clip((r - 0.78) / 0.5, 0, 1)
    return halftone(k, cell, 0.3) * 0.9 + k * 0.25

# ---- 人物分割（MediaPipe selfie_multiclass：0 背景 1 头发 2 身体皮肤 3 脸 4 衣服 5 其他）
_SEG = None
SEG_MODEL = "/tmp/claude-0/s/406207035541/scratchpad/models/selfie_multiclass.tflite"
def person_mask(img_u8):
    global _SEG
    import mediapipe as mp
    from mediapipe.tasks.python import vision, BaseOptions
    if _SEG is None:
        if not os.path.exists(SEG_MODEL):              # 模型不进仓库，缺了就下载
            os.makedirs(os.path.dirname(SEG_MODEL), exist_ok=True)
            import urllib.request
            urllib.request.urlretrieve("https://storage.googleapis.com/mediapipe-models/image_segmenter/"
                                       "selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite", SEG_MODEL)
        _SEG = vision.ImageSegmenter.create_from_options(vision.ImageSegmenterOptions(
            base_options=BaseOptions(model_asset_path=SEG_MODEL), output_confidence_masks=True))
    r = _SEG.segment(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(img_u8)))
    bg = r.confidence_masks[0].numpy_view().astype(np.float32)
    m = 1 - bg
    if m.shape != img_u8.shape[:2]:
        m = cv2.resize(m, (img_u8.shape[1], img_u8.shape[0]))
    return np.clip((m - 0.5) * 4 + 0.5, 0, 1)
