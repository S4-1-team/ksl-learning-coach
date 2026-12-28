"""오류 합성 생성기: 정상 동작을 변형해 수형·수위 오류 표본을 만든다.

종류(kind)
- normal:   정상 (공통 흔들림만)
- shape:    수형만 틀림 (손가락 하나를 접거나 폄)
- position: 수위만 틀림 (손목 위치를 상하좌우로 옮김)
- both:     둘 다 틀림 (같은 손에 두 오류)

네 종류 모두 같은 분포의 작은 흔들림(수형 회전, 수위 이동)을 준다. 정상 표본에만 흔들림이
없으면 모델이 "흔들림이 있으면 오류"라는 합성 흔적을 외우기 때문이다.

수형 오류는 검지~소지(1~4)만 변형한다. 엄지는 구조가 달라 다음 버전에서 다룬다.
- 손가락이 펴졌는지는 openness = |손가락 끝 - 손목| / |첫 관절 - 손목| (프레임별)로 본다.
- 접기는 편 손가락에만, 펴기는 접힌 손가락에만 한다. 이미 접힌 손가락을 또 접으면 오히려
  반쯤 펴지는 표본이 나오기 때문이다.
- 변형 수치(접는 각도, 펴는 마디 길이·휨)는 표본마다 한 번 뽑아 시퀀스 전체에 같게 쓴다.
  늘 같은 수치를 쓰면 모델이 합성 손 모양 자체를 외운다.

입력은 preprocess.preprocess_sequence()의 결과(재표본화 전, *_raw)다. 원본은 바꾸지 않고
같은 키·모양·자료형의 복사본을 돌려주므로 그대로 judge()와 resample_sequence()에 넣을 수 있다.
mask_raw, hand_score_raw, position_valid_raw는 바꾸지 않고, 안 보이는 프레임의 값은 0으로 둔다.

좌표는 반전 전 화면 기준: y가 크면 아래, x가 크면 화면 오른쪽 = 사용자 왼쪽.
"""
import copy

import numpy as np

from judge.baseline_a import active_hands
from judge.preprocess import FINGER_CHAINS, HAND_SIZE_REF, hand_visible, joint_angles, position_valid

# 잠정값 (상수 하나로 두고 문서에 "잠정"으로 적는다)
FOLD_ANGLES_DEG = (70.0, 160.0, 220.0)  # 접기: 마디 벡터 3개에 이 각도의 cos을 곱함 (2D 투영 근사)
FOLD_ANGLE_JITTER_DEG = 10.0  # 접기: 각 각도에 ±이 값(도)을 더함 (표본마다)
EXTEND_LENGTHS = (0.45, 0.27, 0.22)  # 펴기: 마디 길이 (손 크기 배수)
EXTEND_LENGTH_JITTER = 0.10  # 펴기: 마디 길이마다 ±이 비율 (표본마다)
EXTEND_BEND_MAX_DEG = 8.0  # 펴기: 마디를 이을 때마다 같은 쪽으로 0~이 값(도)씩 더 휨 (표본마다)
OPEN_MIN = 1.5  # openness가 이 값 이상이면 편 손가락
CLOSED_MAX = 1.2  # openness가 이 값 이하이면 접힌 손가락
CANDIDATE_RATIO = 0.5  # 보이는 프레임의 이 비율 이상이 편(접힌) 손가락이어야 접기(펴기) 후보
FOLD_DONE_RATIO = 0.9  # 접은 뒤 보이는 프레임의 이 비율 이상이 접힌 손가락이어야 함
MIN_TIP_SHIFT = 0.5  # 손가락 끝 평균 이동이 손 크기의 이 배수보다 작으면 효과 없음
POSITION_SHIFT = (0.4, 0.8)  # 수위 오류 이동 크기 (어깨 너비 배수, 흔들림 포함 최종값)
JITTER_ROT_DEG = 5.0  # 공통 흔들림: 손마다 시퀀스 전체 회전 ±이 값(도)
JITTER_SHIFT_MAX = 0.1  # 공통 흔들림: 손마다 시퀀스 전체 이동 크기 상한 (어깨 너비 배수)
MAX_DRAWS = 1000  # 최종 이동량을 범위 안에 맞추기 위한 다시 뽑기 상한

KINDS = ("normal", "shape", "position", "both")
SHAPE_OPS = ("fold", "extend")
SHAPE_FINGERS = (1, 2, 3, 4)  # 검지~소지. 엄지(0)는 다음 버전에서 다룬다
HAND_NAMES = ("l", "r")  # 0 = 왼손, 1 = 오른손 (사용자 기준)

# 고쳐야 할 방향 → 손을 옮긴(틀린) 방향의 단위 벡터 (화면 좌표)
# baseline_a.direction(): dy > 0(화면 아래로 치우침) → "up", dx > 0(화면 오른쪽 = 사용자 왼쪽) → "right"
_SHIFT_FOR_DIRECTION = {
    "up": (0.0, 1.0),
    "down": (0.0, -1.0),
    "right": (1.0, 0.0),
    "left": (-1.0, 0.0),
}
DIRECTIONS = tuple(_SHIFT_FOR_DIRECTION)


def _copy_raw(raw):
    """원본과 같은 키·모양·자료형의 깊은 복사."""
    return {k: (np.array(v, copy=True) if isinstance(v, np.ndarray) else copy.deepcopy(v)) for k, v in raw.items()}


def _hand_size(pts):
    """정규화 손 좌표 (..., 21, 2)의 손 크기 (손목 ~ 중지 시작 관절). 전처리 결과면 1."""
    return np.linalg.norm(pts[..., HAND_SIZE_REF, :] - pts[..., 0, :], axis=-1)


def _rot(rad):
    c, s = np.cos(rad), np.sin(rad)
    return np.array([[c, -s], [s, c]])


def openness(pts, finger):
    """프레임별 |손가락 끝 - 손목| / |첫 관절 - 손목|. pts: (F, 21, 2) → (F,).

    첫 관절이 손목과 같은 점이면(점이 겹친 손) 0으로 본다.
    """
    chain = FINGER_CHAINS[finger]
    tip = np.linalg.norm(pts[:, chain[-1]] - pts[:, chain[0]], axis=-1)
    base = np.linalg.norm(pts[:, chain[1]] - pts[:, chain[0]], axis=-1)
    out = np.zeros(len(pts))
    ok = base > 0
    out[ok] = tip[ok] / base[ok]
    return out


def fold_finger(pts, finger, angles_deg=FOLD_ANGLES_DEG):
    """손가락 하나를 접는다. pts: (F, 21, 2) → 새 배열.

    사슬의 첫 관절은 그대로 두고, 마디 벡터 3개에 cos(angles_deg)를 각각 곱해 관절을 차례로 다시 잇는다.
    """
    out = np.array(pts, dtype=np.float64, copy=True)
    chain = FINGER_CHAINS[finger]
    cos = np.cos(np.radians(angles_deg))
    for i in range(1, 4):
        seg = pts[:, chain[i + 1]] - pts[:, chain[i]]
        out[:, chain[i + 1]] = out[:, chain[i]] + cos[i - 1] * seg
    return out


def extend_finger(pts, finger, lengths=EXTEND_LENGTHS, bends_deg=(0.0, 0.0, 0.0), side=1):
    """손가락 하나를 편다. pts: (F, 21, 2) → 새 배열.

    손목 → 사슬 첫 관절 방향에서 시작해, 마디를 이을 때마다 side 쪽으로 bends_deg[i]씩 더 휘며
    lengths(손 크기 배수) 길이의 마디를 놓는다. 방향을 정할 수 없는 프레임은 그대로 둔다.
    """
    out = np.array(pts, dtype=np.float64, copy=True)
    chain = FINGER_CHAINS[finger]
    base = pts[:, chain[1]] - pts[:, chain[0]]
    norm = np.linalg.norm(base, axis=-1)
    ok = norm > 0
    unit = np.zeros_like(base)
    unit[ok] = base[ok] / norm[ok, None]
    size = _hand_size(pts)
    turn = side * np.cumsum(np.radians(bends_deg))
    for i in range(1, 4):
        step = (unit @ _rot(turn[i - 1]).T) * (lengths[i - 1] * size)[:, None]
        out[ok, chain[i + 1]] = out[ok, chain[i]] + step[ok]
    return out


def tip_shift(before, after, finger):
    """보이는 프레임들에서 손가락 끝 이동의 평균 (손 크기 배수)."""
    tip = FINGER_CHAINS[finger][-1]
    size = _hand_size(before)
    ok = size > 0
    if not ok.any():
        return 0.0
    moved = np.linalg.norm(after[ok, tip] - before[ok, tip], axis=-1) / size[ok]
    return float(moved.mean())


def draw_shape_params(rng):
    """표본 하나에 쓸 접기·펴기 수치를 뽑는다."""
    j = FOLD_ANGLE_JITTER_DEG
    fold = tuple(float(a + rng.uniform(-j, j)) for a in FOLD_ANGLES_DEG)
    lj = EXTEND_LENGTH_JITTER
    lengths = tuple(float(x * rng.uniform(1 - lj, 1 + lj)) for x in EXTEND_LENGTHS)
    bends = tuple(float(b) for b in rng.uniform(0.0, EXTEND_BEND_MAX_DEG, size=3))
    side = int(rng.choice((-1, 1)))
    return {"fold": {"angles_deg": fold}, "extend": {"lengths": lengths, "bends_deg": bends, "side": side}}


def try_fold(pts, finger, params):
    """접기를 시도한다. 조건을 못 맞추면 None.

    - 후보: 보이는 프레임의 CANDIDATE_RATIO 이상이 OPEN_MIN 이상
    - openness가 CLOSED_MAX보다 큰 프레임에만 적용 (이미 접힌 프레임은 그대로)
    - 적용 뒤 FOLD_DONE_RATIO 이상이 CLOSED_MAX 이하, 손가락 끝 평균 이동 MIN_TIP_SHIFT 이상
    """
    op = openness(pts, finger)
    if (op >= OPEN_MIN).mean() < CANDIDATE_RATIO:
        return None
    todo = op > CLOSED_MAX
    after = np.array(pts, dtype=np.float64, copy=True)
    after[todo] = fold_finger(pts[todo], finger, **params)
    if (openness(after, finger) <= CLOSED_MAX).mean() < FOLD_DONE_RATIO:
        return None
    if tip_shift(pts, after, finger) < MIN_TIP_SHIFT:
        return None
    return after


def try_extend(pts, finger, params):
    """펴기를 시도한다. 조건을 못 맞추면 None.

    - 후보: 보이는 프레임의 CANDIDATE_RATIO 이상이 CLOSED_MAX 이하
    - 보이는 프레임 전체에 적용
    - 적용 뒤 모든 프레임이 OPEN_MIN 이상, 손가락 끝 평균 이동 MIN_TIP_SHIFT 이상
    """
    if (openness(pts, finger) <= CLOSED_MAX).mean() < CANDIDATE_RATIO:
        return None
    after = extend_finger(pts, finger, **params)
    if not (openness(after, finger) >= OPEN_MIN).all():
        return None
    if tip_shift(pts, after, finger) < MIN_TIP_SHIFT:
        return None
    return after


_TRY = {"fold": try_fold, "extend": try_extend}


def _recompute_angles(out, k, vis):
    for i in np.flatnonzero(vis):
        out["hand_angle_raw"][i, k] = joint_angles(np.asarray(out["hand_shape_raw"][i, k], dtype=np.float64))


def _apply_shape_error(out, k, rng, finger=None, shape_op=None):
    """k번 손의 손가락 하나를 접거나 편다. 조건을 맞추는 (손가락, 변형)을 무작위 순서로 고른다."""
    params = draw_shape_params(rng)
    vis = hand_visible(out["mask_raw"], k)
    before = np.asarray(out["hand_shape_raw"][vis, k], dtype=np.float64)
    fingers = [finger] if finger is not None else list(SHAPE_FINGERS)
    ops = [shape_op] if shape_op is not None else list(SHAPE_OPS)
    candidates = [(f, op) for f in fingers for op in ops]
    for idx in rng.permutation(len(candidates)):
        f, op = candidates[idx]
        after = _TRY[op](before, f, params[op])
        if after is not None:
            out["hand_shape_raw"][vis, k] = after
            _recompute_angles(out, k, vis)
            return int(f), op
    raise ValueError("조건을 맞추는 손가락 변형이 없음 (편 손가락도 접힌 손가락도 없거나 효과가 작음)")


def _rotate_hand(out, k, deg):
    """k번 손의 보이는 프레임 전체를 손목을 중심으로 deg도 돌린다."""
    vis = hand_visible(out["mask_raw"], k)
    if not vis.any():
        return
    pts = np.asarray(out["hand_shape_raw"][vis, k], dtype=np.float64)
    wrist = pts[:, :1]
    out["hand_shape_raw"][vis, k] = (pts - wrist) @ _rot(np.radians(deg)).T + wrist
    _recompute_angles(out, k, vis)


def _random_small_shift(rng):
    """공통 흔들림 이동: 방향 균등, 크기 0 ~ JITTER_SHIFT_MAX 균등."""
    ang = rng.uniform(0.0, 2 * np.pi)
    mag = rng.uniform(0.0, JITTER_SHIFT_MAX)
    return np.array([np.cos(ang), np.sin(ang)]) * mag


def _shift_position(out, k, shift):
    valid = position_valid(out, k)
    out["position_raw"][valid, k] = out["position_raw"][valid, k] + shift


def _error_shift(rng, direction, jitter):
    """수위 오류 이동량 (흔들림 포함 최종값). 크기가 POSITION_SHIFT 안이 될 때까지 다시 뽑는다."""
    unit = np.array(_SHIFT_FOR_DIRECTION[direction])
    lo, hi = POSITION_SHIFT
    for _ in range(MAX_DRAWS):
        total = unit * rng.uniform(lo, hi) + jitter
        if lo <= np.linalg.norm(total) <= hi:
            return total
    raise RuntimeError("수위 오류 이동량을 범위 안에서 뽑지 못함")  # JITTER_SHIFT_MAX가 범위 폭보다 작으면 일어나지 않음


def generate(raw, rng, kind=None, *, hand=None, finger=None, shape_op=None, direction=None):
    """정상 동작 raw에서 합성 표본 하나를 만든다.

    raw: preprocess_sequence()의 결과. 바꾸지 않는다.
    rng: np.random.Generator. 같은 시드면 같은 결과.
    kind: "normal" / "shape" / "position" / "both". None이면 무작위.
    hand(0/1 또는 "l"/"r"), finger(1 = 검지 ~ 4 = 소지), shape_op("fold"/"extend"),
    direction(고쳐야 할 방향 "up"/"down"/"left"/"right"): 정하면 그 값으로 고정, None이면 무작위.

    반환: (새 raw, meta)
    meta = {kind, shape_label, position_label, hand, finger, shape_op, direction, offset}
      label은 "correct"/"wrong", hand는 "l"/"r", offset은 대상 손의 수위 이동량 [dx, dy]
      (어깨 너비 배수, 흔들림 포함). 해당 없으면 None.
    """
    if not isinstance(rng, np.random.Generator):
        raise TypeError("rng는 np.random.Generator여야 함")
    if kind is None:
        kind = KINDS[rng.integers(len(KINDS))]
    if kind not in KINDS:
        raise ValueError(f"알 수 없는 kind: {kind}")
    if shape_op is not None and shape_op not in SHAPE_OPS:
        raise ValueError(f"알 수 없는 shape_op: {shape_op}")
    if direction is not None and direction not in DIRECTIONS:
        raise ValueError(f"알 수 없는 direction: {direction}")
    if finger is not None and finger not in SHAPE_FINGERS:
        raise ValueError(f"변형할 수 없는 finger: {finger} (검지~소지 1~4만, 엄지는 다음 버전)")
    shape_wrong = kind in ("shape", "both")
    pos_wrong = kind in ("position", "both")

    # 대상 손: 시범에서 충분히 보이는 손 중 하나 (수위 오류면 어깨와 함께 보인 프레임이 있어야 함)
    hands = active_hands(raw)
    if not hands:
        raise ValueError("손이 충분히 보이지 않아 대상 손을 고를 수 없음")
    if pos_wrong:
        hands = [k for k in hands if position_valid(raw, k).any()]
        if not hands:
            raise ValueError("어깨와 손이 함께 보이는 프레임이 없어 수위 오류를 만들 수 없음")
    if hand is not None:
        k_fixed = HAND_NAMES.index(hand) if isinstance(hand, str) else int(hand)
        if k_fixed not in hands:
            raise ValueError(f"대상으로 쓸 수 없는 손: {hand}")
        hands = [k_fixed]

    out = _copy_raw(raw)
    meta = {"kind": kind,
            "shape_label": "wrong" if shape_wrong else "correct",
            "position_label": "wrong" if pos_wrong else "correct",
            "hand": None, "finger": None, "shape_op": None, "direction": None, "offset": None}

    target = None
    if shape_wrong or pos_wrong:
        target = hands[rng.integers(len(hands))]
        meta["hand"] = HAND_NAMES[target]
    if shape_wrong:
        meta["finger"], meta["shape_op"] = _apply_shape_error(out, target, rng, finger, shape_op)

    # 공통 흔들림: 손마다 회전 1개, 이동 1개를 시퀀스 전체에 같게 준다
    for k in range(2):
        _rotate_hand(out, k, rng.uniform(-JITTER_ROT_DEG, JITTER_ROT_DEG))
        jitter = _random_small_shift(rng)
        if pos_wrong and k == target:
            d = direction if direction is not None else DIRECTIONS[rng.integers(len(DIRECTIONS))]
            shift = _error_shift(rng, d, jitter)
            meta["direction"] = d
            meta["offset"] = [float(shift[0]), float(shift[1])]
        else:
            shift = jitter
        _shift_position(out, k, shift)
    return out, meta
