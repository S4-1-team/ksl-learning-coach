"""전처리: 브라우저·AI Hub 키포인트 → 판정용 특징.

형식: docs/data-format.md
- 키포인트는 이름 키, 좌우(l_/r_)는 사용자 기준
- 손의 좌우는 손 모델 라벨이 아니라 손목이 몸의 l_wrist·r_wrist 중 어디에 가까운지로 정함.
  몸 손목이 안 보이는 프레임은 앞뒤로 이어지는 같은 손의 좌우를 따름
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
TRACK_STEP_MAX = 2.0  # 한 프레임에 이 거리(손 크기 배수)보다 멀리 가면 다른 손으로 봄
TRACK_GAP_MAX = 5  # 손을 놓친 프레임이 이보다 길면 이어지는 손으로 보지 않음
SIDE_VOTES = 9  # 좌우를 모르는 프레임은 같은 손의 가까운 프레임 이만큼의 다수결로 정함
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


def _hands_px(hands, width, height):
    """판정에 쓸 수 있는 손만 (픽셀 좌표, score)로. 최대 2개."""
    px = [(to_pixels(h["points"], width, height), h.get("score")) for h in (hands or [])[:2]]
    return [h for h in px if usable_hand(h[0])]


def assign_hands(body, hands, width, height):
    """라벨 없는 손들을 사용자 기준 l_hand / r_hand로 배정.

    손목(손 0번)이 몸의 l_wrist·r_wrist 중 어디에 가까운지로 정한다.
    - 몸 손목이 둘 다 보이면: 손이 둘일 때 두 배정 중 거리 합이 작은 쪽 (양손이 가깝거나 교차해도 겹치지 않게)
    - 한쪽만 보이면 (한 손 단어에서 쉬는 손이 화면 밖일 때 등): 그 손목에 가장 가까운 손을 그쪽으로,
      남은 손은 반대쪽으로. 단, 가장 가까운 손도 HAND_MATCH_MAX(어깨 너비 배수)보다 멀면 반대쪽으로 본다
    - 둘 다 안 보이면 배정하지 않는다
    """
    px = _hands_px(hands, width, height)
    sides, _ = _sides(body, px, width, height)
    out = {"l_hand": None, "r_hand": None}
    for hand, side in zip(px, sides):
        if side is not None:
            out[HAND_SIDES[side]] = hand
    return out


def _sides(body, px, width, height):
    """한 프레임만 보고 정한 손별 좌우 (0 = 왼손, 1 = 오른손, None = 모름)와 근거.

    근거: 2 = 몸 손목이 둘 다 보임, 1 = 한쪽만 보이고 그 가까이에 손이 있음, 0 = 믿기 어려움
    """
    lw = body_point(body, "l_wrist", width, height)
    rw = body_point(body, "r_wrist", width, height)
    if not px or (lw is None and rw is None):
        return [None] * len(px), 0

    def d(hand, wrist):
        return float(np.linalg.norm(hand[0][0] - wrist))

    if lw is not None and rw is not None:
        if len(px) == 1:
            return [0 if d(px[0], lw) <= d(px[0], rw) else 1], 2
        a, b = px
        return ([0, 1] if d(a, lw) + d(b, rw) <= d(a, rw) + d(b, lw) else [1, 0]), 2

    seen = 0 if lw is not None else 1
    wrist = lw if lw is not None else rw
    order = sorted(range(len(px)), key=lambda i: d(px[i], wrist))
    sf = shoulder_frame(body, width, height)
    limit = HAND_MATCH_MAX * sf[1] if sf is not None else np.inf
    sides = [None] * len(px)
    if d(px[order[0]], wrist) <= limit:
        sides[order[0]] = seen
        if len(px) == 2:
            sides[order[1]] = 1 - seen
        return sides, 1
    sides[order[0]] = 1 - seen
    return sides, 0


def _tracks(hands):
    """프레임 사이에서 같은 손끼리 잇는다. hands: 프레임별 손 목록 → 프레임별 손 번호 목록."""
    ids, last, n = [], {}, 0  # last: 손 번호 → (마지막 프레임, 손목, 손 크기)
    for i, px in enumerate(hands):
        pairs = []
        for j, (pts, _) in enumerate(px):
            for t, (seen, wrist, size) in last.items():
                gap = i - seen
                dist = float(np.linalg.norm(pts[0] - wrist))
                if gap <= TRACK_GAP_MAX + 1 and dist <= TRACK_STEP_MAX * max(size, hand_size(pts)) * min(gap, 2):
                    pairs.append((dist, j, t))
        row = [None] * len(px)
        for _, j, t in sorted(pairs):
            if row[j] is None and t not in row:
                row[j] = t
        for j, (pts, _) in enumerate(px):
            if row[j] is None:
                row[j], n = n, n + 1
            last[row[j]] = (i, pts[0], hand_size(pts))
        ids.append(row)
    return ids


def assign_sequence(frames, width, height):
    """프레임 목록 → 프레임별 {"l_hand", "r_hand"}.

    몸 손목이 둘 다 보이는 프레임은 assign_hands와 같다. 손을 얼굴 앞에 올리면 몸 인식이 손목을 놓치는 일이 많은데,
    그때 손을 버리면 얼굴에서 하는 단어를 판정할 수 없다. 그래서 나머지 프레임은 앞뒤로 이어지는 같은 손의
    가까운 프레임 SIDE_VOTES개에서 많이 나온 쪽을 따른다. 근거가 하나도 없는 손은 어깨 중점의 어느 쪽에
    더 오래 있었는지로 정한다.
    """
    hands = [_hands_px(f.get("hands"), width, height) for f in frames]
    first = [_sides(f.get("body"), px, width, height) for f, px in zip(frames, hands)]
    ids = _tracks(hands)

    votes, offsets = {}, {}  # 손 번호 → 근거가 있는 (프레임, 좌우), 어깨 중점에서 벗어난 x
    for i, (px, (sides, basis)) in enumerate(zip(hands, first)):
        sf = shoulder_frame(frames[i].get("body"), width, height)
        for (pts, _), side, t in zip(px, sides, ids[i]):
            if basis:
                votes.setdefault(t, []).append((i, side))
            if sf is not None:
                offsets.setdefault(t, []).append(pts[0][0] - sf[0][0])

    out = []
    for i, (px, (sides, basis)) in enumerate(zip(hands, first)):
        picks = []  # (근거까지의 프레임 거리, 손, 좌우). 가까운 근거부터 자리를 정한다
        for j, (side, t) in enumerate(zip(sides, ids[i])):
            if basis == 2:
                picks.append((-1, j, side))
            elif t in votes:
                near = sorted(votes[t], key=lambda v: abs(v[0] - i))[:SIDE_VOTES]
                right = sum(v[1] for v in near) * 2 - len(near)
                picks.append((abs(near[0][0] - i), j, near[0][1] if right == 0 else int(right > 0)))
            elif side is not None:
                picks.append((len(frames), j, side))
            elif t in offsets:  # 화면은 반전 전이라 사용자의 왼쪽이 화면 오른쪽(x가 큰 쪽)
                picks.append((len(frames), j, 0 if np.median(offsets[t]) > 0 else 1))
        row = {"l_hand": None, "r_hand": None}
        for _, j, side in sorted(picks):
            if row[HAND_SIDES[side]] is not None:
                side = 1 - side
            row[HAND_SIDES[side]] = px[j]
        out.append(row)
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


def preprocess_frame(frame, width, height, hands=None):
    """프레임 한 개 → 특징. 안 보이는 값은 0, mask 0. hands를 주지 않으면 이 프레임만 보고 좌우를 정한다."""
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

    if hands is None:
        hands = assign_hands(body, frame.get("hands"), width, height)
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
    hands = assign_sequence(frames, width, height)
    parts = [preprocess_frame(f, width, height, h) for f, h in zip(frames, hands)]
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
