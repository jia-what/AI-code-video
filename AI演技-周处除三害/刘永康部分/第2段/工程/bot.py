"""AI 小角色（按 素材包/AI角色参考.webp 的像素方块造型，矢量重画，可做挤压回弹/眨眼/张嘴/表情）。

坐标单位 u = 参考图像素：身体 759×426，腿高 121，眼 63×108，手 119×100。
原点在两脚中间的地面上，y 向上为负。draw(cv, pose) 直接画到 float32 RGB 画布上。
"""
import math
import numpy as np, cv2

ORANGE = np.array([206, 103, 71], np.float32) / 255
EYE = np.array([17, 17, 17], np.float32) / 255
BW, BH, LEG = 759.0, 426.0, 121.0
TOP = -(BH + LEG)                       # 身体顶边
LEGS = [(62, 72), (190, 72), (489, 76), (619, 74)]   # 距身体左边的 x、宽
EYE_W, EYE_H, EYE_TOP = 63.0, 108.0, 122.0
EYE_DX = 216.5                          # 正面时两眼中心距身体中线
ARM_W, ARM_H, ARM_Y = 119.0, 100.0, 251.0


class Pose:
    def __init__(self, **kw):
        self.cx, self.gy, self.k = 960.0, 860.0, 0.6      # 位置（两脚中点）、地面 y、缩放（屏幕像素/u）
        self.sx, self.sy = 1.0, 1.0                       # 挤压
        self.tilt = 0.0                                   # 度，逆时针为正
        self.lift = 0.0                                   # 离地高度（屏幕像素）
        self.look = (0.0, 0.0)                            # 眼睛偏移（u）
        self.blink = 0.0                                  # 0 睁 1 闭
        self.lid = 0.0                                    # 上眼皮压下来（得意/眯眼）0..1
        self.happy = 0.0                                  # 眼睛变成 ^ ^
        self.mouth = 0.0                                  # 张嘴 0..1
        self.smirk = 0.0                                  # 坏笑嘴角 0..1
        self.arm_l, self.arm_r = 0.0, 0.0                 # 手臂抬起角度（度，向上为正）
        self.reach_l, self.reach_r = 0.0, 0.0             # 手臂伸长（u）
        self.legs = 0.0                                   # 腿收起（跳起时）0..1
        self.shadow = 1.0
        self.op = 1.0
        for k, v in kw.items():
            setattr(self, k, v)


def _rect(x0, y0, x1, y1):
    return np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], np.float32)


def _arm(side, ang, reach):
    """side=-1 左 / +1 右。以身体侧边为轴旋转。"""
    ax, ay = side * BW / 2, TOP + ARM_Y + ARM_H / 2
    ln = ARM_W + reach
    pts = np.array([(0, -ARM_H / 2), (ln, -ARM_H / 2), (ln, ARM_H / 2), (0, ARM_H / 2)], np.float32)
    pts[:, 0] -= 8                                       # 稍微插进身体，转动时不露缝
    a = math.radians(ang)
    c, s = math.cos(a), math.sin(a)
    x = pts[:, 0] * c + pts[:, 1] * s                    # 向上抬 = 往 -y 转
    y = -pts[:, 0] * s + pts[:, 1] * c
    return np.stack([ax + side * x, ay + y], 1)


def _eye(cx, pose):
    """返回一只眼的多边形（u），处理眨眼、压眼皮、^ ^。"""
    lx, ly = pose.look
    x0, x1 = cx - EYE_W / 2 + lx, cx + EYE_W / 2 + lx
    yb = TOP + EYE_TOP + EYE_H + ly
    h = EYE_H * (1 - 0.88 * pose.blink) * (1 - 0.55 * pose.lid)
    yc = yb - EYE_H / 2 * (1 - 0.88 * pose.blink) if pose.blink > 0 else None
    if pose.blink > 0 and pose.lid <= 0:
        y0 = yc - h / 2; y1 = yc + h / 2
    else:
        y1 = yb; y0 = yb - h
    return [_rect(x0, y0, x1, y1)]


def _happy_eye(cx, pose):
    """^ 形眼：一条粗折线。"""
    lx, ly = pose.look
    cx += lx
    yb = TOP + EYE_TOP + EYE_H * 0.80 + ly
    w, hg, t = EYE_W * 1.9, 66.0, 30.0
    pts = np.array([(cx - w / 2, yb), (cx, yb - hg), (cx + w / 2, yb),
                    (cx + w / 2 - t * 1.1, yb + 8), (cx, yb - hg + t * 1.45), (cx - w / 2 + t * 1.1, yb + 8)], np.float32)
    return [pts]


def polys(pose):
    """(橙色多边形们, 黑色多边形们)，单位 u，原点在脚下。"""
    body = [_rect(-BW / 2, TOP, BW / 2, TOP + BH)]
    for x, w in LEGS:
        lift = pose.legs * 34
        body.append(_rect(-BW / 2 + x, TOP + BH - 4, -BW / 2 + x + w, -lift))
    body.append(_arm(-1, pose.arm_l, pose.reach_l))
    body.append(_arm(1, pose.arm_r, pose.reach_r))
    dark = []
    for side in (-1, 1):
        cx = side * EYE_DX
        if pose.happy > 0.5:
            dark += _happy_eye(cx, pose)
        else:
            dark += _eye(cx, pose)
    lx = pose.look[0] * 0.6
    if pose.mouth > 0.01:
        mw, mh = 150 + 40 * pose.mouth, 18 + 118 * pose.mouth
        my = TOP + 300
        dark.append(_rect(lx - mw / 2, my - mh * 0.35, lx + mw / 2, my + mh * 0.65))
    elif pose.smirk > 0.01:
        sm = pose.smirk
        my = TOP + 318
        dark.append(_rect(lx - 70, my, lx + 54, my + 20))
        dark.append(_rect(lx + 34, my - 26 * sm, lx + 74, my + 20 - 6 * sm))
    return body, dark


def to_screen(pose, pts):
    pts = np.asarray(pts, np.float32)
    x = pts[:, 0] * pose.sx * pose.k; y = pts[:, 1] * pose.sy * pose.k
    a = math.radians(pose.tilt); c, s = math.cos(a), math.sin(a)
    X = x * c + y * s; Y = -x * s + y * c
    return np.stack([pose.cx + X, pose.gy - pose.lift + Y], 1)


def head_top(pose, u=0.0):
    """身体顶边上、距中线 u 处的屏幕坐标。"""
    return to_screen(pose, [(u, TOP)])[0]


def mouth_pt(pose):
    return to_screen(pose, [(pose.look[0] * 0.6, TOP + 300)])[0]


def _fill(m, ps, ox, oy):
    q = 4
    for p in ps:
        ip = np.round((p - [ox, oy]) * (1 << q)).astype(np.int32)
        cv2.fillPoly(m, [ip], 255, cv2.LINE_AA, shift=q)


def draw(cv, pose):
    if pose.op <= 0.003:
        return
    H, W = cv.shape[:2]
    body, dark = polys(pose)
    bs = [to_screen(pose, p) for p in body]; ds = [to_screen(pose, p) for p in dark]
    allp = np.concatenate(bs)
    x0, y0 = np.floor(allp.min(0)) - 4; x1, y1 = np.ceil(allp.max(0)) + 4
    # 地面投影
    if pose.shadow > 0:
        sw = BW * 0.62 * pose.k * pose.sx * (1 - min(pose.lift, 600) / 1400)
        sh_a = 0.38 * pose.shadow * pose.op * (1 - min(pose.lift, 600) / 900)
        if pose.lift < 0:                                 # 还在地面以下（从画面底下跳出来时）
            sh_a *= max(0.0, 1 + pose.lift / 220)
        if sh_a > 0.005:
            rx, ry = int(sw * 1.1) + 30, int(sw * 0.18) + 30
            gx0, gy0 = int(pose.cx - rx), int(pose.gy - ry)
            m = np.zeros((2 * ry, 2 * rx), np.float32)
            cv2.ellipse(m, (rx, ry), (int(sw), int(sw * 0.075) + 2), 0, 0, 360, 1.0, -1, cv2.LINE_AA)
            m = cv2.GaussianBlur(m, (0, 0), 9) * sh_a
            X0, Y0 = max(0, gx0), max(0, gy0); X1, Y1 = min(W, gx0 + 2 * rx), min(H, gy0 + 2 * ry)
            if X1 > X0 and Y1 > Y0:
                cv[Y0:Y1, X0:X1] *= (1 - m[Y0 - gy0:Y1 - gy0, X0 - gx0:X1 - gx0])[..., None]
    X0, Y0, X1, Y1 = int(max(0, x0)), int(max(0, y0)), int(min(W, x1)), int(min(H, y1))
    if X1 <= X0 or Y1 <= Y0:
        return
    mb = np.zeros((Y1 - Y0, X1 - X0), np.uint8); md = np.zeros_like(mb)
    _fill(mb, bs, X0, Y0); _fill(md, ds, X0, Y0)
    a = mb.astype(np.float32) / 255 * pose.op
    d = np.minimum(md.astype(np.float32) / 255, mb.astype(np.float32) / 255 + 0.0) * pose.op
    reg = cv[Y0:Y1, X0:X1]
    reg *= (1 - a)[..., None]; reg += ORANGE * a[..., None]
    reg *= (1 - d)[..., None]; reg += EYE * d[..., None]


# ------------------------------------------------------------------ 动画小工具
def spring(u, f=3.2, d=6.5):
    """u 秒前受了一下冲击：返回衰减振荡（u<0 为 0）。"""
    if u <= 0:
        return 0.0
    return math.exp(-d * u) * math.cos(2 * math.pi * f * u)


def blink_at(t, times, dur=0.16):
    b = 0.0
    for t0 in times:
        u = (t - t0) / dur
        if 0 <= u <= 1:
            b = max(b, math.sin(math.pi * u))
    return b
