"""오류 합성 생성기: 정상 동작을 변형해 수형·수위 오류 표본을 만든다.

종류(kind)
- normal:   정상 (공통 흔들림만)
- shape:    수형만 틀림 (손가락 하나를 접거나 폄)
- position: 수위만 틀림 (손목 위치를 상하좌우로 옮김)
- both:     둘 다 틀림 (같은 손에 두 오류)

네 종류 모두 같은 분포의 작은 흔들림(수형 회전, 수위 이동)을 준다. 정상 표본에만 흔들림이
없으면 모델이 "흔들림이 있으면 오류"라는 합성 흔적을 외우기 때문이다.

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
FOLD_COS = tuple(float(np.cos(np.radians(a))) for a in (70.0, 160.0, 220.0))  # 접기: 마디 벡터 3개에 곱함 (2D 투영 근사)
EXTEND_LENGTHS = (0.45, 0.27, 0.22)  # 펴기: 마디 길이 (손 크기 배수)
MIN_TIP_SHIFT = 0.5  # 손가락 끝 평균 이동이 손 크기의 이 배수보다 작으면 효과 없음
POSITION_SHIFT = (0.4, 0.8)  # 수위 오류 이동 크기 (어깨 너비 배수, 흔들림 포함 최종값)
JITTER_ROT_DEG = 5.0  # 공통 흔들림: 손마다 시퀀스 전체 회전 ±이 값(도)
JITTER_SHIFT_MAX = 0.1  # 공통 흔들림: 손마다 시퀀스 전체 이동 크기 상한 (어깨 너비 배수)
MAX_DRAWS = 1000  # 최종 이동량을 범위 안에 맞추기 위한 다시 뽑기 상한

KINDS = ("normal", "shape", "position", "both")
SHAPE_OPS = ("fold", "extend")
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


def fold_finger(pts, finger):
    """손가락 하나를 접는다. pts: (F, 21, 2) → 새 배열.

    사슬의 첫 관절은 그대로 두고, 마디 벡터 3개에 FOLD_COS를 각각 곱해 관절을 차례로 다시 잇는다.
    """
    out = np.array(pts, dtype=np.float64, copy=True)
    chain = FINGER_CHAINS[finger]
    for i in range(1, 4):
        seg = pts[:, chain[i + 1]] - pts[:, chain[i]]
        out[:, chain[i + 1]] = out[:, chain[i]] + FOLD_COS[i - 1] * seg
    return out


def extend_finger(pts, finger):
    """손가락 하나를 곧게 편다. pts: (F, 21, 2) → 새 배열.

    손목 → 사슬 첫 관절 방향으로 마디를 EXTEND_LENGTHS(손 크기 배수) 길이로 놓는다.
    방향을 정할 수 없는 프레임(첫 관절이 손목과 같은 점)은 그대로 둔다.
    """
    out = np.array(pts, dtype=np.float64, copy=True)
    chain = FINGER_CHAINS[finger]
    base = pts[:, chain[1]] - pts[:, chain[0]]
    norm = np.linalg.norm(base, axis=-1)
    ok = norm > 0
    unit = np.zeros_like(base)
    unit[ok] = base[ok] / norm[ok, None]
    size = _hand_size(pts)
    for i in range(1, 4):
        step = unit * (EXTEND_LENGTHS[i - 1] * size)[:, None]
        out[ok, chain[i + 1]] = out[ok, chain[i]] + step[ok]
    return out


_SHAPE_FUNCS = {"fold": fold_finger, "extend": extend_finger}


def tip_shift(before, after, finger):
    """보이는 프레임들에서 손가락 끝 이동의 평균 (손 크기 배수)."""
    tip = FINGER_CHAINS[finger][-1]
    size = _hand_size(before)
    ok = size > 0
    if not ok.any():
        return 0.0
    moved = np.linalg.norm(after[ok, tip] - before[ok, tip], axis=-1) / size[ok]
    return float(moved.mean())


def _recompute_angles(out, k, vis):
    for i in np.flatnonzero(vis):
        out["hand_angle_raw"][i, k] = joint_angles(np.asarray(out["hand_shape_raw"][i, k], dtype=np.float64))


def _apply_shape_error(out, k, rng, finger=None, shape_op=None):
    """k번 손의 손가락 하나를 접거나 편다. 효과가 있는 (손가락, 변형)을 무작위 순서로 고른다."""
    vis = hand_visible(out["mask_raw"], k)
    before = np.asarray(out["hand_shape_raw"][vis, k], dtype=np.float64)
    fingers = [finger] if finger is not None else list(range(len(FINGER_CHAINS)))
    ops = [shape_op] if shape_op is not None else list(SHAPE_OPS)
    candidates = [(f, op) for f in fingers for op in ops]
    for idx in rng.permutation(len(candidates)):
        f, op = candidates[idx]
        after = _SHAPE_FUNCS[op](before, f)
        if tip_shift(before, after, f) >= MIN_TIP_SHIFT:
            out["hand_shape_raw"][vis, k] = after
            _recompute_angles(out, k, vis)
            return int(f), op
    raise ValueError("효과가 있는 손가락 변형이 없음 (모든 후보의 손가락 끝 이동이 MIN_TIP_SHIFT 미만)")


def _rotate_hand(out, k, deg):
    """k번 손의 보이는 프레임 전체를 손목을 중심으로 deg도 돌린다."""
    vis = hand_visible(out["mask_raw"], k)
    if not vis.any():
        return
    th = np.radians(deg)
    c, s = np.cos(th), np.sin(th)
    rot = np.array([[c, -s], [s, c]])
    pts = np.asarray(out["hand_shape_raw"][vis, k], dtype=np.float64)
    wrist = pts[:, :1]
    out["hand_shape_raw"][vis, k] = (pts - wrist) @ rot.T + wrist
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
    hand(0/1 또는 "l"/"r"), finger(0 = 엄지 ~ 4 = 소지), shape_op("fold"/"extend"),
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
    if finger is not None and not 0 <= finger < len(FINGER_CHAINS):
        raise ValueError(f"알 수 없는 finger: {finger}")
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
