"""전처리: 브라우저·AI Hub 키포인트 → 판정용 특징.

형식: docs/data-format.md
- 키포인트는 이름 키, 좌우(l_/r_)는 사용자 기준
- 손의 좌우는 손 모델 라벨이 아니라 손목이 몸의 l_wrist·r_wrist 중 어디에 가까운지로 정함
- 0~1 비율 좌표를 픽셀로 바꾼 뒤 계산
- 수형: 손목(0번) 원점, 손 크기(손바닥 길이 5개 중 가장 긴 것)로 나눈 손 좌표 21점 + 관절 각도 15개
- 수위: 양어깨 중점 원점, 어깨 너비로 나눈 손목 위치
- 손이 없으면 몸 손목으로 대신하지 않음 (판정에서 HAND_NOT_VISIBLE)

입력 프레임 한 개의 모양 (docs/api-spec.md 4절):
    {
      "body":  {"nose": [x, y, z, visibility], "l_shoulder": [...], ...},  # 7점, 못 찾으면 null
      "hands": [{"points": [[x, y, z], ... 21개], "score": 0.97}, ...]     # 라벨 없이 0~2개
    }
몸 점은 [x, y, visibility] 3칸(AI Hub 등)도 받는다.
"""
import numpy as np

BODY_KEYS = ("nose", "l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_wrist", "r_wrist")
HAND_SIDES = ("l_hand", "r_hand")
N_HAND = 21
N_POINTS = 2 * N_HAND + len(BODY_KEYS)  # 49: l_hand 0~20, r_hand 21~41, 몸 42~48

# 잠정값 (상수 하나로 두고 문서에 "잠정"으로 적는다)
BODY_VIS_MIN = 0.5  # 이보다 낮은 몸 점은 안 보이는 것으로 봄
HAND_MATCH_MAX = 1.0  # 몸 손목이 한쪽만 보일 때, 손목에서 이 거리(어깨 너비 배수) 안의 손만 그쪽으로 배정
RESAMPLE_T = 32  # 모델 B 입력 길이

# 손가락 사슬: 손목 → 관절 → 끝. 각 사슬의 가운데 3관절에서 각도를 잰다 (5손가락 × 3 = 15)
FINGER_CHAINS = (
    (0, 1, 2, 3, 4),  # 엄지
    (0, 5, 6, 7, 8),  # 검지
    (0, 9, 10, 11, 12),  # 중지
    (0, 13, 14, 15, 16),  # 약지
    (0, 17, 18, 19, 20),  # 소지
)
# 손 크기 = 이 손바닥 길이들 중 가장 긴 것 (손목~검지·중지·약지·소지 시작 관절, 검지~소지 시작 관절).
# 손목~중지 하나로 나누면 손이 카메라 쪽으로 기울 때 그 길이가 0에 가까워져 좌표가 크게 튄다
HAND_SIZE_PAIRS = ((0, 5), (0, 9), (0, 13), (0, 17), (5, 17))


def to_pixels(points, width, height):
    """0~1 비율 좌표 → 픽셀 좌표 (x, y만)."""
    p = np.asarray(points, dtype=np.float64)[..., :2]
    return p * np.array([width, height], dtype=np.float64)


def visibility(v):
    """몸 점의 visibility. [x, y, z, vis]면 4번째, [x, y, vis]면 3번째, [x, y]면 1."""
    if len(v) >= 4:
        return v[3]
    if len(v) == 3:
        return v[2]
    return 1.0


def body_point(body, key, width, height):
    """몸 점 하나를 픽셀로. 없거나 visibility가 낮거나 숫자가 아니면(NaN) None."""
    v = (body or {}).get(key)
    if v is None or not np.isfinite(np.asarray(v, dtype=np.float64)).all() or visibility(v) < BODY_VIS_MIN:
        return None
    return to_pixels(v, width, height)


def assign_hands(body, hands, width, height):
    """라벨 없는 손들을 사용자 기준 l_hand / r_hand로 배정.

    손목(손 0번)이 몸의 l_wrist·r_wrist 중 어디에 가까운지로 정한다.
    - 몸 손목이 둘 다 보이면: 손이 둘일 때 두 배정 중 거리 합이 작은 쪽 (양손이 가깝거나 교차해도 겹치지 않게)
    - 한쪽만 보이면 (한 손 단어에서 쉬는 손이 화면 밖일 때 등): 그 손목에 가장 가까운 손을 그쪽으로,
      남은 손은 반대쪽으로. 단, 가장 가까운 손도 HAND_MATCH_MAX(어깨 너비 배수)보다 멀면 반대쪽으로 본다
    - 둘 다 안 보이면 배정하지 않는다
    """
    out = {"l_hand": None, "r_hand": None}
    lw = body_point(body, "l_wrist", width, height)
    rw = body_point(body, "r_wrist", width, height)
    if not hands or (lw is None and rw is None):
        return out
    px = [(to_pixels(h["points"], width, height), h.get("score")) for h in hands[:2]]
    px = [h for h in px if usable_hand(h[0])]
    if not px:
        return out

    def d(hand, wrist):
        return float(np.linalg.norm(hand[0][0] - wrist))

    if lw is not None and rw is not None:
        if len(px) == 1:
            side = "l_hand" if d(px[0], lw) <= d(px[0], rw) else "r_hand"
            out[side] = px[0]
        else:
            a, b = px
            if d(a, lw) + d(b, rw) <= d(a, rw) + d(b, lw):
                out["l_hand"], out["r_hand"] = a, b
            else:
                out["l_hand"], out["r_hand"] = b, a
        return out

    seen, other = ("l_hand", "r_hand") if lw is not None else ("r_hand", "l_hand")
    wrist = lw if lw is not None else rw
    order = sorted(range(len(px)), key=lambda i: d(px[i], wrist))
    near = px[order[0]]
    sf = shoulder_frame(body, width, height)
    limit = HAND_MATCH_MAX * sf[1] if sf is not None else np.inf
    if d(near, wrist) <= limit:
        out[seen] = near
        if len(px) == 2:
            out[other] = px[order[1]]
    else:
        out[other] = near
    return out


def hand_size(hand_px):
    """손 크기: HAND_SIZE_PAIRS 길이 중 가장 긴 것."""
    return float(max(np.linalg.norm(hand_px[a] - hand_px[b]) for a, b in HAND_SIZE_PAIRS))


def usable_hand(hand_px):
    """판정에 쓸 수 있는 손인지. 좌표가 NaN·무한대거나 손바닥이 한 점이면 못 찾은 손으로 본다."""
    return bool(np.isfinite(hand_px).all()) and hand_size(hand_px) > 0


def normalize_hand(hand_px):
    """수형용: 손목 원점, 손 크기로 나눔. (21, 2)"""
    return (hand_px - hand_px[0]) / hand_size(hand_px)


def joint_angles(hand_px):
    """손가락 관절 각도 15개 (도, 0~180). 곧게 펴면 180에 가까움."""
    angles = []
    for chain in FINGER_CHAINS:
        for i in range(1, 4):
            a = hand_px[chain[i - 1]] - hand_px[chain[i]]
            b = hand_px[chain[i + 1]] - hand_px[chain[i]]
            na, nb = np.linalg.norm(a), np.linalg.norm(b)
            if na == 0 or nb == 0:
                angles.append(0.0)
                continue
            cos = np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0)
            angles.append(float(np.degrees(np.arccos(cos))))
    return np.array(angles)


def shoulder_frame(body, width, height):
    """수위 기준: (양어깨 중점, 어깨 너비). 어깨가 안 보이면 None."""
    ls = body_point(body, "l_shoulder", width, height)
    rs = body_point(body, "r_shoulder", width, height)
    if ls is None or rs is None:
        return None
    width_px = float(np.linalg.norm(ls - rs))
    if width_px == 0:
        return None
    return (ls + rs) / 2, width_px


def preprocess_frame(frame, width, height):
    """프레임 한 개 → 특징. 안 보이는 값은 0, mask 0."""
    hand_shape = np.zeros((2, N_HAND, 2))
    hand_angle = np.zeros((2, 15))
    position = np.zeros((2, 2))
    mask = np.zeros(N_POINTS, dtype=np.uint8)
    hand_score = np.full(2, np.nan)
    position_valid = np.zeros(2, dtype=bool)  # 어깨 기준 정규화가 된 손만 True

    body = frame.get("body") or {}
    for j, key in enumerate(BODY_KEYS):
        if body_point(body, key, width, height) is not None:
            mask[2 * N_HAND + j] = 1

    hands = assign_hands(body, frame.get("hands") or [], width, height)
    sf = shoulder_frame(body, width, height)
    for k, side in enumerate(HAND_SIDES):
        h = hands[side]
        if h is None:
            continue
        pts, score = h
        hand_shape[k] = normalize_hand(pts)
        hand_angle[k] = joint_angles(pts)
        mask[k * N_HAND:(k + 1) * N_HAND] = 1
        hand_score[k] = np.nan if score is None else score
        if sf is not None:
            center, sw = sf
            position[k] = (pts[0] - center) / sw  # 손 21점의 0번 손목 기준
            position_valid[k] = True
    return hand_shape, hand_angle, position, mask, hand_score, position_valid


def preprocess_sequence(frames, width, height):
    """프레임 목록 → 재표본화 전 특징 (DTW용)."""
    parts = [preprocess_frame(f, width, height) for f in frames]
    n = len(parts)
    return {
        "hand_shape_raw": np.array([p[0] for p in parts]).reshape(n, 2, N_HAND, 2),
        "hand_angle_raw": np.array([p[1] for p in parts]).reshape(n, 2, 15),
        "position_raw": np.array([p[2] for p in parts]).reshape(n, 2, 2),
        "mask_raw": np.array([p[3] for p in parts], dtype=np.uint8).reshape(n, N_POINTS),
        "hand_score_raw": np.array([p[4] for p in parts]).reshape(n, 2),
        # 손은 보이지만 어깨가 안 보인 프레임은 수위 값이 0이라 False (수위 계산에서 뺀다)
        "position_valid_raw": np.array([p[5] for p in parts], dtype=bool).reshape(n, 2),
    }


def hand_visible(mask, k):
    """프레임별로 k번 손(0 = 왼손, 1 = 오른손)이 보였는지."""
    return mask[:, k * N_HAND] == 1


def position_valid(raw, k):
    """프레임별로 k번 손의 수위 값이 쓸 수 있는지 (손이 보이고 어깨 기준 정규화가 됨)."""
    vis = hand_visible(raw["mask_raw"], k)
    if "position_valid_raw" in raw:
        vis = vis & raw["position_valid_raw"][:, k]
    return vis


def resample(values, valid, t=RESAMPLE_T):
    """시간축 선형 보간. 보이는 프레임만 써서 t 길이로 맞춘다.

    values: (N, ...) · valid: (N,) bool → ((t, ...), (t,) bool)
    보이는 프레임이 없으면 0과 False.
    """
    values = np.asarray(values, dtype=np.float64)
    n = len(values)
    out_shape = (t,) + values.shape[1:]
    idx = np.flatnonzero(valid)
    if n == 0 or len(idx) == 0:
        return np.zeros(out_shape), np.zeros(t, dtype=bool)
    grid = np.linspace(0, n - 1, t)
    flat = values[idx].reshape(len(idx), -1)
    res = np.stack([np.interp(grid, idx, flat[:, c]) for c in range(flat.shape[1])], axis=1)
    # 보이는 구간 밖은 보이지 않는 것으로 표시
    ok = (grid >= idx[0]) & (grid <= idx[-1])
    return res.reshape(out_shape), ok


def resample_sequence(raw, t=RESAMPLE_T):
    """재표본화 전 특징 → 모델 B 입력 (t 프레임)."""
    out = {
        "hand_shape": np.zeros((t, 2, N_HAND, 2)),
        "hand_angle": np.zeros((t, 2, 15)),
        "position": np.zeros((t, 2, 2)),
        "position_valid": np.zeros((t, 2), dtype=bool),
        "mask": np.zeros((t, N_POINTS), dtype=np.uint8),
    }
    for k in range(2):
        vis = hand_visible(raw["mask_raw"], k)
        for name in ("hand_shape", "hand_angle"):
            res, ok = resample(raw[f"{name}_raw"][:, k], vis, t)
            out[name][:, k] = res * ok.reshape((t,) + (1,) * (res.ndim - 1))
        out["mask"][:, k * N_HAND:(k + 1) * N_HAND] = ok[:, None].astype(np.uint8)
        # 수위는 어깨 기준 정규화가 된 프레임만으로 보간한다
        res, pok = resample(raw["position_raw"][:, k], position_valid(raw, k), t)
        out["position"][:, k] = res * pok[:, None]
        out["position_valid"][:, k] = pok
    n = len(raw["mask_raw"])
    if n:
        nearest = np.rint(np.linspace(0, n - 1, t)).astype(int)
        out["mask"][:, 2 * N_HAND:] = raw["mask_raw"][nearest, 2 * N_HAND:]
    return out
