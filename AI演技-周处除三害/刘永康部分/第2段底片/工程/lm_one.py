"""单帧人脸关键点（MediaPipe FaceLandmarker，478 点，像素坐标）。"""
import numpy as np

MODEL = "/tmp/claude-0/s/406207035541/scratchpad/models/face_landmarker.task"


def landmarks(img_u8):
    import mediapipe as mp
    from mediapipe.tasks.python import vision, BaseOptions
    det = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL), num_faces=1))
    h, w = img_u8.shape[:2]
    r = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(img_u8)))
    return np.array([[q.x * w, q.y * h] for q in r.face_landmarks[0]], np.float32)
