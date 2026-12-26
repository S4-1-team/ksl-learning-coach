"""테스트용 가짜 키포인트 (AI Hub 데이터 없이 전처리·판정을 시험하기 위함)."""
import numpy as np

W, H = 640, 480


def make_hand(wrist_xy, scale=0.08, bend=0.0):
    """비율 좌표로 손 21점을 만든다. bend가 클수록 손가락을 굽힘 (0 = 쫙 편 손)."""
    pts = [np.array(wrist_xy, dtype=float)]
    bases = np.linspace(-0.6, 0.6, 5)  # 손가락 방향 (라디안)
    for f, ang in enumerate(bases):
        d = np.array([np.sin(ang), -np.cos(ang)])
        p = pts[0].copy()
        for j in range(4):
            if j >= 1 and f > 0:
                # 굽히면 방향이 손바닥 쪽으로 꺾인다
                rot = bend * j
                c, s = np.cos(rot), np.sin(rot)
                d = np.array([c * d[0] - s * d[1], s * d[0] + c * d[1]])
            p = p + d * scale * (0.5 if j == 0 else 0.3)
            pts.append(p.copy())
    return [[float(q[0]), float(q[1]), 0.0] for q in pts]  # API 명세: 손 점은 [x, y, z]


def make_body(center=(0.5, 0.55), shoulder=0.25, vis=0.99):
    """API 명세 형식: 몸 점마다 [x, y, z, visibility]."""
    cx, cy = center
    h = shoulder / 2
    z = -0.2
    # 사용자 기준 좌우: 반전 전 정면 화면에서 사용자 왼쪽 어깨는 화면 오른쪽
    return {
        "nose": [cx, cy - 0.15, z, vis],
        "l_shoulder": [cx + h, cy, z, vis],
        "r_shoulder": [cx - h, cy, z, vis],
        "l_elbow": [cx + h + 0.03, cy + 0.15, z, vis],
        "r_elbow": [cx - h - 0.03, cy + 0.15, z, vis],
        "l_wrist": [cx + h, cy + 0.05, z, vis],
        "r_wrist": [cx - h, cy + 0.05, z, vis],
    }


def make_sign(n=30, path=None, bend=0.0, body=None, hand="r"):
    """오른손(기본) 한 손으로 하는 동작. path(t) → 손목 비율 좌표."""
    body = body or make_body()
    path = path or (lambda t: (0.45 - 0.05 * t, 0.45 - 0.1 * t))
    frames = []
    for i in range(n):
        t = i / max(n - 1, 1)
        wx, wy = path(t)
        b = dict(body)
        key = "r_wrist" if hand == "r" else "l_wrist"
        b[key] = [wx, wy, -0.2, 0.99]
        frames.append({"body": b, "hands": [{"points": make_hand((wx, wy), bend=bend), "score": 0.95}]})
    return frames
