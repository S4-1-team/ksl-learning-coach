"""오류 합성 생성기: 정상 동작을 변형해 수형·수위 오류 표본을 만든다.

종류(kind)
- normal:   정상 (공통 흔들림만)
- shape:    수형만 틀림 (손가락 하나를 접거나 폄)
- position: 수위만 틀림 (손목 위치를 상하좌우로 옮김)
- both:     둘 다 틀림 (같은 손에 두 오류)

네 종류 모두 같은 분포의 작은 흔들림(수형 회전, 손가락 떨림, 수위 이동)을 준다. 정상 표본에만
흔들림이 없으면 모델이 "흔들림이 있으면 오류"라는 합성 흔적을 외우기 때문이다.

수형 오류는 검지~소지(1~4)만 변형한다. 엄지는 구조가 달라 다음 버전에서 다룬다.
- 손가락이 펴졌는지는 openness = |손가락 끝 - 손목| / |첫 관절 - 손목| (프레임별)로 본다.
- 접기는 편 손가락에만, 펴기는 접힌 손가락에만 한다. 이미 접힌 손가락을 또 접으면 오히려
  반쯤 펴지는 표본이 나오기 때문이다.
- 손 전체 움직임 분리: 손바닥 점(5, 9, 13, 17)의 중앙값 T를 프레임마다 맞추는 회전·배율 S를 구해
  손 좌표를 S로 되돌린 q에서 계산하고, 결과를 S로 다시 옮긴다. 손 전체 회전이 손가락 떨림으로
  섞이지 않게 하기 위함이다.
- 원래 떨림 보존: q를 시간축 중앙값 필터로 부드럽게 한 base로 접기·펴기를 계산하고,
  떨림 res = q - base(±RESIDUAL_CLIP로 자름)를 바꾼 손가락 관절 3개에 다시 더한다.
  중앙값 필터는 프레임 번호가 이어진 구간마다 따로 쓴다 (가려진 구간의 앞뒤를 섞지 않음).
- 접기 강도 w는 openness(base)에 따라 0~1로 이어진다 (프레임을 골라 접으면 경계에서 튐).
- 변형 수치는 표본마다 한 번 뽑은 값에 느린 변화(smooth)를 더한다. 늘 같은 수치를 쓰면
  모델이 합성 손 모양 자체를 외운다.
- 모델 B는 재표본화한 입력을 보므로, 재표본화 뒤에도 손가락 끝이 충분히 움직였는지 확인한다.
- 공통 손가락 떨림과 회전까지 넣은 최종 결과로 접힘/펴짐과 손끝 이동을 재표본화 전·후 모두 다시
  검사한다. 미달이거나 변형할 후보가 없으면 변형과 흔들림을 통째로 다시 뽑고, MAX_SHAPE_DRAWS번 안에
  못 맞추면 ValueError.

입력 조건: active_hands()의 모든 손이 유효한 수위 프레임(어깨와 손이 함께 보임) MIN_FRAMES 이상,
그 비율이 기준선 A의 VISIBLE_RATIO_MIN 이상, 재표본화 뒤 position_valid MIN_RESAMPLED_POSITION 이상이어야
한다 (판정할 수 없는 요소에 correct를 붙이지 않기 위함). 못 맞추면 종류와 상관없이 ValueError.

입력은 preprocess.preprocess_sequence()의 결과(재표본화 전, *_raw)다. 원본은 바꾸지 않고
같은 키·모양·자료형의 복사본을 돌려주므로 그대로 judge()와 resample_sequence()에 넣을 수 있다.
mask_raw, hand_score_raw, position_valid_raw는 바꾸지 않고, 안 보이는 프레임의 값은 0으로 둔다.

좌표는 반전 전 화면 기준: y가 크면 아래, x가 크면 화면 오른쪽 = 사용자 왼쪽.
"""
import copy

import numpy as np

from judge.baseline_a import MIN_FRAMES, VISIBLE_RATIO_MIN, active_hands
from judge.preprocess import (FINGER_CHAINS, HAND_SIZE_PAIRS, N_HAND, hand_visible, joint_angles, position_valid,
                              resample_sequence)

# 잠정값 (상수 하나로 두고 문서에 "잠정"으로 적는다)
FOLD_ANGLES_DEG = (70.0, 160.0, 220.0)  # 접기: 마디 벡터 3개에 이 각도의 cos을 곱함 (2D 투영 근사)
FOLD_ANGLE_JITTER_DEG = 10.0  # 접기: 각 각도에 ±이 값(도)을 더함 (표본마다)
FOLD_BLEND_END = 1.35  # 접기 강도: openness(base)가 CLOSED_MAX → 이 값으로 갈 때 0 → 1
EXTEND_LENGTHS = (0.45, 0.27, 0.22)  # 펴기: 마디 길이 (손 크기 배수)
EXTEND_LENGTH_JITTER = 0.10  # 펴기: 마디 길이마다 ±이 비율 (표본마다)
EXTEND_BEND_MAX_DEG = 8.0  # 펴기: 마디를 이을 때마다 같은 쪽으로 0~이 값(도)씩 더 휨 (표본마다)
SLOW_ANGLE_DEG = 3.0  # 느린 변화: 마디 각도 ±이 값(도)
SLOW_LENGTH = 0.04  # 느린 변화: 펴기 마디 길이 ±이 비율
SMOOTH_KNOTS = 4  # 느린 변화: 구간 전체에 고르게 놓는 점 수 (그 사이는 선형 보간)
MEDIAN_WINDOW = 5  # 원래 떨림 보존: 시간축 중앙값 필터 창 (가장자리는 끝값 반복)
RESIDUAL_CLIP = 0.1  # 원래 떨림 보존: 다시 더하는 떨림 상한 (손 크기 배수, 좌표마다)
FINGER_NOISE_MAX = 0.04  # 공통 손가락 떨림: 손가락마다 표준편차를 0~이 값에서 뽑음 (손 크기 배수)
PALM_POINTS = (5, 9, 13, 17)  # 손 전체 움직임(회전·배율)을 구하는 손바닥 점 (각 손가락의 첫 관절)
OPEN_MIN = 1.5  # openness가 이 값 이상이면 편 손가락
CLOSED_MAX = 1.2  # openness가 이 값 이하이면 접힌 손가락
CANDIDATE_RATIO = 0.5  # 보이는 프레임의 이 비율 이상이 편(접힌) 손가락이어야 접기(펴기) 후보
FOLD_DONE_RATIO = 0.9  # 접은 뒤 보이는 프레임의 이 비율 이상이 접힌 손가락이어야 함
MIN_TIP_SHIFT = 0.5  # 손가락 끝 평균 이동이 손 크기의 이 배수보다 작으면 효과 없음 (재표본화 전·후 모두)
MIN_RESAMPLED_POSITION = 16  # 재표본화 뒤 position_valid가 이 프레임 수 이상인 손만 씀
POSITION_SHIFT = (0.4, 0.8)  # 수위 오류 이동 크기 (어깨 너비 배수, 흔들림 포함 최종값)
JITTER_ROT_DEG = 5.0  # 공통 흔들림: 손마다 시퀀스 전체 회전 ±이 값(도)
JITTER_SHIFT_MAX = 0.1  # 공통 흔들림: 시퀀스 전체 이동 크기 상한 (어깨 너비 배수, 두 손에 같게)
MAX_DRAWS = 1000  # 최종 이동량을 범위 안에 맞추기 위한 다시 뽑기 상한
MAX_SHAPE_DRAWS = 20  # 수형 오류: 후보가 없거나 최종 결과가 기준에 미달할 때 시도 횟수 상한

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
    """정규화 손 좌표 (..., 21, 2)의 프레임별 손 크기 (...,): HAND_SIZE_PAIRS 길이 중 가장 긴 것.

    재표본화 전 전처리 결과면 1.
    """
    a, b = np.array(HAND_SIZE_PAIRS).T
    return np.linalg.norm(pts[..., a, :] - pts[..., b, :], axis=-1).max(axis=-1)


def _rot(rad):
    c, s = np.cos(rad), np.sin(rad)
    return np.array([[c, -s], [s, c]])


def _per_frame(values, n):
    """(3,) 또는 (n, 3) → (n, 3)."""
    return np.broadcast_to(np.asarray(values, dtype=np.float64), (n, 3))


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


def median_smooth(pts, window=MEDIAN_WINDOW):
    """시간축(0번 축) 중앙값 필터. 가장자리는 끝값을 반복한다."""
    half = window // 2
    padded = np.concatenate([np.repeat(pts[:1], half, axis=0), pts, np.repeat(pts[-1:], half, axis=0)])
    windows = np.lib.stride_tricks.sliding_window_view(padded, window, axis=0)
    return np.median(windows, axis=-1)


def median_smooth_runs(pts, frames, window=MEDIAN_WINDOW):
    """프레임 번호가 이어진 구간마다 따로 median_smooth. 가려진 구간의 앞뒤를 섞지 않는다.

    pts: (F, ...) 보이는 프레임의 값, frames: (F,) 그 프레임 번호 (오름차순)
    """
    out = np.empty_like(pts, dtype=np.float64)
    cuts = np.flatnonzero(np.diff(frames) != 1) + 1
    for run in np.split(np.arange(len(frames)), cuts):
        out[run] = median_smooth(pts[run], window)
    return out


def palm_motion(pts):
    """프레임별 손 전체 회전·배율 z (복소수). 손목 원점이라 이동은 없다.

    T = 보이는 프레임 전체의 PALM_POINTS 중앙값(기준 손바닥). 프레임마다 T를 그 프레임의 네 점에
    맞추는 z를 최소제곱으로 구한다: z = Σ p·conj(t) / Σ|t|². 계산할 수 없으면 None.
    """
    c = pts[..., 0] + 1j * pts[..., 1]
    t = np.median(pts[:, PALM_POINTS], axis=0)
    t = t[:, 0] + 1j * t[:, 1]
    tt = np.sum(np.abs(t) ** 2)
    if not tt > 0:
        return None
    z = (c[:, PALM_POINTS] * np.conj(t)).sum(axis=1) / tt
    if not (np.abs(z) > 0).all():
        return None
    return z


def _apply_motion(pts, z):
    """손 좌표 (F, 21, 2)에 프레임별 복소수 z를 곱한다 (회전·배율)."""
    c = (pts[..., 0] + 1j * pts[..., 1]) * z[:, None]
    return np.stack([c.real, c.imag], axis=-1)


def smooth_curve(rng, amp, frames):
    """느린 변화: 구간 전체에 고르게 놓은 SMOOTH_KNOTS개 점의 값을 -amp~amp에서 뽑아 선형 보간.

    frames: 실제 프레임 번호 (보이는 프레임만, 오름차순) → (len(frames),)
    """
    knots = rng.uniform(-amp, amp, SMOOTH_KNOTS)
    frames = np.asarray(frames, dtype=np.float64)
    if len(frames) == 0 or frames[-1] == frames[0]:
        return np.full(len(frames), knots[0])
    return np.interp(frames, np.linspace(frames[0], frames[-1], SMOOTH_KNOTS), knots)


def fold_weight(op):
    """접기 강도: t = clip((openness - CLOSED_MAX) / (FOLD_BLEND_END - CLOSED_MAX), 0, 1), w = t²(3 - 2t)."""
    t = np.clip((op - CLOSED_MAX) / (FOLD_BLEND_END - CLOSED_MAX), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def fold_finger(pts, finger, angles_deg=FOLD_ANGLES_DEG, weight=1.0):
    """손가락 하나를 접는다. pts: (F, 21, 2) → 새 배열.

    사슬의 첫 관절은 그대로 두고, 마디 벡터 3개에 1 + w·(cos(각도) - 1)을 곱해 관절을 차례로 다시 잇는다.
    접히는 도중 관절각이 0도와 180도 사이로 바뀌는 것은 진짜 손을 2차원으로 투영해도 생긴다.
    angles_deg: (3,) 또는 (F, 3), weight: 스칼라 또는 (F,)
    """
    out = np.array(pts, dtype=np.float64, copy=True)
    n = len(pts)
    chain = FINGER_CHAINS[finger]
    w = np.broadcast_to(np.asarray(weight, dtype=np.float64), (n,))
    factor = 1 + w[:, None] * (np.cos(np.radians(_per_frame(angles_deg, n))) - 1)
    for i in range(1, 4):
        seg = pts[:, chain[i + 1]] - pts[:, chain[i]]
        out[:, chain[i + 1]] = out[:, chain[i]] + factor[:, i - 1, None] * seg
    return out


def extend_finger(pts, finger, lengths=EXTEND_LENGTHS, bends_deg=0.0):
    """손가락 하나를 편다. pts: (F, 21, 2) → 새 배열.

    손목 → 사슬 첫 관절 방향에서 시작해, 마디를 이을 때마다 bends_deg[i](부호 = 휘는 쪽)만큼 더 휘며
    lengths(손 크기 배수) 길이의 마디를 놓는다. lengths·bends_deg: (3,) 또는 (F, 3).
    방향을 정할 수 없는 프레임은 그대로 둔다.
    """
    out = np.array(pts, dtype=np.float64, copy=True)
    n = len(pts)
    chain = FINGER_CHAINS[finger]
    base = pts[:, chain[1]] - pts[:, chain[0]]
    norm = np.linalg.norm(base, axis=-1)
    ok = norm > 0
    unit = np.zeros_like(base)
    unit[ok] = base[ok] / norm[ok, None]
    size = _hand_size(pts)
    lengths = _per_frame(lengths, n)
    turn = np.cumsum(np.radians(np.broadcast_to(np.asarray(bends_deg, dtype=np.float64), (n, 3))), axis=1)
    for i in range(1, 4):
        c, s = np.cos(turn[:, i - 1]), np.sin(turn[:, i - 1])
        d = np.stack([c * unit[:, 0] - s * unit[:, 1], s * unit[:, 0] + c * unit[:, 1]], axis=1)
        step = d * (lengths[:, i - 1] * size)[:, None]
        out[ok, chain[i + 1]] = out[ok, chain[i]] + step[ok]
    return out


def tip_shift(before, after, finger):
    """프레임들에서 손가락 끝 이동의 평균 (손 크기 배수)."""
    tip = FINGER_CHAINS[finger][-1]
    size = _hand_size(before)
    ok = size > 0
    if not ok.any():
        return 0.0
    moved = np.linalg.norm(after[ok, tip] - before[ok, tip], axis=-1) / size[ok]
    return float(moved.mean())


def draw_shape_params(rng, frames):
    """표본 하나에 쓸 접기·펴기 수치. frames: 보이는 프레임 번호 (느린 변화용)."""
    j, lj = FOLD_ANGLE_JITTER_DEG, EXTEND_LENGTH_JITTER

    def slow(amp):
        return np.stack([smooth_curve(rng, amp, frames) for _ in range(3)], axis=1)  # (F, 3)

    return {
        "fold": {
            "angles_deg": np.array([a + rng.uniform(-j, j) for a in FOLD_ANGLES_DEG]),
            "slow_deg": slow(SLOW_ANGLE_DEG),
        },
        "extend": {
            "lengths": np.array([x * rng.uniform(1 - lj, 1 + lj) for x in EXTEND_LENGTHS]),
            "bends_deg": rng.uniform(0.0, EXTEND_BEND_MAX_DEG, size=3),
            "side": int(rng.choice((-1, 1))),
            "slow_deg": slow(SLOW_ANGLE_DEG),
            "slow_length": slow(SLOW_LENGTH),
        },
    }


def _compose(pts, changed, res, finger):
    """바꾼 손가락 관절 3개 = 변형한 base + 원래 떨림. 첫 관절과 다른 손가락은 원본 그대로."""
    out = np.array(pts, dtype=np.float64, copy=True)
    joints = list(FINGER_CHAINS[finger][2:])
    out[:, joints] = changed[:, joints] + res[:, joints]
    return out


def try_fold(pts, base, res, finger, p):
    """접기를 시도한다. 조건을 못 맞추면 None.

    - 후보: 보이는 프레임의 CANDIDATE_RATIO 이상이 openness(base) ≥ OPEN_MIN
    - 강도 w = fold_weight(openness(base)), 각도 = 표본 각도 + 느린 변화 × w
    - 적용 뒤 FOLD_DONE_RATIO 이상이 CLOSED_MAX 이하, 손가락 끝 평균 이동 MIN_TIP_SHIFT 이상
    """
    ob = openness(base, finger)
    if (ob >= OPEN_MIN).mean() < CANDIDATE_RATIO:
        return None
    w = fold_weight(ob)
    angles = p["angles_deg"][None, :] + p["slow_deg"] * w[:, None]
    after = _compose(pts, fold_finger(base, finger, angles, w), res, finger)
    if not _shape_done(after, finger, "fold"):
        return None
    if tip_shift(pts, after, finger) < MIN_TIP_SHIFT:
        return None
    return after


def try_extend(pts, base, res, finger, p):
    """펴기를 시도한다. 조건을 못 맞추면 None.

    - 후보: 보이는 프레임의 CANDIDATE_RATIO 이상이 openness(base) ≤ CLOSED_MAX
    - 보이는 프레임 전체에 적용. 마디 길이 × (1 + 느린 변화), 휨 = 표본 휨(같은 쪽) + 느린 변화
    - 적용 뒤 모든 프레임이 OPEN_MIN 이상, 손가락 끝 평균 이동 MIN_TIP_SHIFT 이상
    """
    if (openness(base, finger) <= CLOSED_MAX).mean() < CANDIDATE_RATIO:
        return None
    lengths = p["lengths"][None, :] * (1 + p["slow_length"])
    bends = p["side"] * p["bends_deg"][None, :] + p["slow_deg"]
    after = _compose(pts, extend_finger(base, finger, lengths, bends), res, finger)
    if not _shape_done(after, finger, "extend"):
        return None
    if tip_shift(pts, after, finger) < MIN_TIP_SHIFT:
        return None
    return after


_TRY = {"fold": try_fold, "extend": try_extend}


def _shape_done(pts, finger, op):
    """접힘/펴짐 완료 조건: 접기는 FOLD_DONE_RATIO 이상이 CLOSED_MAX 이하, 펴기는 모두 OPEN_MIN 이상."""
    o = openness(pts, finger)
    if op == "fold":
        return (o <= CLOSED_MAX).mean() >= FOLD_DONE_RATIO
    return (o >= OPEN_MIN).all()


def _resampled_tip_shift(before_res, raw, hand_shape_after, k, finger):
    """재표본화 뒤 보이는 프레임에서 손가락 끝 평균 이동 (손 크기 배수)."""
    after = resample_sequence({**raw, "hand_shape_raw": hand_shape_after})["hand_shape"][:, k]
    ok = before_res["mask"][:, k * N_HAND] == 1
    before = before_res["hand_shape"][:, k]
    return tip_shift(before[ok], after[ok], finger) if ok.any() else 0.0


def _recompute_angles(out, k, vis):
    for i in np.flatnonzero(vis):
        out["hand_angle_raw"][i, k] = joint_angles(np.asarray(out["hand_shape_raw"][i, k], dtype=np.float64))


def _apply_shape_error(out, k, rng, finger=None, shape_op=None):
    """k번 손의 손가락 하나를 접거나 편다. 조건을 맞추는 (손가락, 변형)을 무작위 순서로 고른다.

    성공하면 out을 바꾸고 (finger, op)를, 후보가 없으면 ValueError. 공통 회전·손가락 떨림 전에 부른다.

    순서: 손 전체 회전·배율 z를 구해 q = pts / z로 되돌림 → q에서 구간별 중앙값 base, 떨림 res,
    접기·펴기와 조건 검사 → 바꾼 손가락 관절 3개만 z로 다시 옮김 (첫 관절과 다른 손가락은 원본 그대로).
    """
    vis = hand_visible(out["mask_raw"], k)
    frames = np.flatnonzero(vis)
    params = draw_shape_params(rng, frames)
    pts = np.array(out["hand_shape_raw"][vis, k], dtype=np.float64)
    z = palm_motion(pts)
    if z is None:
        raise ValueError("손바닥 점으로 손 전체 움직임을 구할 수 없음 (후보 없음)")
    q = _apply_motion(pts, 1 / z)
    base = median_smooth_runs(q, frames)
    res = np.clip(q - base, -RESIDUAL_CLIP, RESIDUAL_CLIP)
    before_res = resample_sequence(out)
    fingers = [finger] if finger is not None else list(SHAPE_FINGERS)
    ops = [shape_op] if shape_op is not None else list(SHAPE_OPS)
    candidates = [(f, op) for f in fingers for op in ops]
    for idx in rng.permutation(len(candidates)):
        f, op = candidates[idx]
        after_q = _TRY[op](q, base, res, f, params[op])
        if after_q is None:
            continue
        joints = list(FINGER_CHAINS[f][2:])
        after = pts.copy()
        after[:, joints] = _apply_motion(after_q, z)[:, joints]
        hand_shape = np.array(out["hand_shape_raw"], dtype=np.float64, copy=True)
        hand_shape[vis, k] = after
        if _resampled_tip_shift(before_res, out, hand_shape, k, f) < MIN_TIP_SHIFT:
            continue  # 재표본화하면 변형이 거의 사라짐 (모델 B 입력에 라벨 근거가 없음)
        out["hand_shape_raw"][vis, k] = after
        _recompute_angles(out, k, vis)
        return int(f), op
    raise ValueError("조건을 맞추는 손가락 변형이 없음 (편 손가락도 접힌 손가락도 없거나 효과가 작음)")


def _finger_noise(out, k, rng):
    """공통 손가락 떨림: k번 손의 다섯 손가락마다 세기 sigma를 0~FINGER_NOISE_MAX에서 한 번 뽑고,
    첫 관절을 뺀 관절 3개의 x, y에 프레임별 정규분포 떨림(표준편차 sigma)을 더한다.
    각도는 다시 계산하지 않는다 (뒤이은 _rotate_hand가 다시 계산)."""
    vis = hand_visible(out["mask_raw"], k)
    if not vis.any():
        return
    pts = np.array(out["hand_shape_raw"][vis, k], dtype=np.float64)
    for chain in FINGER_CHAINS:
        sigma = rng.uniform(0.0, FINGER_NOISE_MAX)
        joints = list(chain[2:])
        pts[:, joints] += rng.normal(0.0, sigma, size=(len(pts), len(joints), 2))
    out["hand_shape_raw"][vis, k] = pts


def _rotate_hand(out, k, deg):
    """k번 손의 보이는 프레임 전체를 손목을 중심으로 deg도 돌린다."""
    vis = hand_visible(out["mask_raw"], k)
    if not vis.any():
        return
    pts = np.asarray(out["hand_shape_raw"][vis, k], dtype=np.float64)
    wrist = pts[:, :1]
    out["hand_shape_raw"][vis, k] = (pts - wrist) @ _rot(np.radians(deg)).T + wrist
    _recompute_angles(out, k, vis)


def _final_shape_ok(raw, raw_res, out, k, finger, op, rot_deg):
    """떨림과 회전까지 넣은 최종 결과가 수형 오류 기준을 재표본화 전·후 모두 만족하는지.

    손끝 이동은 최종 좌표 그대로와 공통 회전(rot_deg)을 되돌린 좌표 모두 MIN_TIP_SHIFT 이상이어야 한다.
    손 전체 회전만으로 늘어난 이동을 손가락 변형으로 세지 않기 위함이다.
    """
    vis = hand_visible(raw["mask_raw"], k)
    ok = hand_visible(raw_res["mask"], k)
    stages = ((raw["hand_shape_raw"][vis, k], out["hand_shape_raw"][vis, k]),
              (raw_res["hand_shape"][ok, k], resample_sequence(out)["hand_shape"][ok, k]))
    for before, after in stages:
        if not _shape_done(after, finger, op):
            return False
        unrotated = after @ _rot(np.radians(rot_deg))  # 손목 원점 기준, _rotate_hand의 역회전
        if min(tip_shift(before, after, finger), tip_shift(before, unrotated, finger)) < MIN_TIP_SHIFT:
            return False
    return True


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


def _check_finite(raw):
    """보이는 손의 좌표·각도, 유효한 수위에 NaN·inf가 있으면 ValueError. hand_score_raw는 보지 않는다."""
    for k in range(2):
        vis = hand_visible(raw["mask_raw"], k)
        for key in ("hand_shape_raw", "hand_angle_raw"):
            if not np.isfinite(raw[key][vis, k]).all():
                raise ValueError(f"{HAND_NAMES[k]} 손의 {key}에 NaN·inf가 있음")
        if not np.isfinite(raw["position_raw"][position_valid(raw, k), k]).all():
            raise ValueError(f"{HAND_NAMES[k]} 손의 position_raw에 NaN·inf가 있음")


def _check_input(raw):
    """판정 대상 손(active_hands)을 돌려준다. 하나라도 수위를 판정할 수 없으면 ValueError."""
    _check_finite(raw)
    hands = active_hands(raw)
    if not hands:
        raise ValueError("손이 충분히 보이지 않아 대상 손을 고를 수 없음")
    resampled = resample_sequence(raw)["position_valid"]
    for k in hands:
        if position_valid(raw, k).sum() < MIN_FRAMES:
            raise ValueError(f"{HAND_NAMES[k]} 손: 어깨와 함께 보인 프레임이 MIN_FRAMES보다 적음")
        if resampled[:, k].sum() < MIN_RESAMPLED_POSITION:
            raise ValueError(f"{HAND_NAMES[k]} 손: 재표본화 뒤 수위 프레임이 MIN_RESAMPLED_POSITION보다 적음")
        if position_valid(raw, k).mean() < VISIBLE_RATIO_MIN:
            raise ValueError(f"{HAND_NAMES[k]} 손: 어깨와 함께 보인 프레임 비율이 VISIBLE_RATIO_MIN보다 낮음")
    return hands


def generate(raw, rng, kind=None, *, hand=None, finger=None, shape_op=None, direction=None):
    """정상 동작 raw에서 합성 표본 하나를 만든다.

    raw: preprocess_sequence()의 결과. 바꾸지 않는다.
    rng: np.random.Generator. 같은 시드면 같은 결과.
    kind: "normal" / "shape" / "position" / "both". None이면 무작위.
    hand(0/1 또는 "l"/"r"), finger(1 = 검지 ~ 4 = 소지), shape_op("fold"/"extend"),
    direction(고쳐야 할 방향 "up"/"down"/"left"/"right"): 정하면 그 값으로 고정, None이면 무작위.
    hand=None이면 대상 손을 무작위 순서로 시도한다.
    수형 오류는 모든 손에 후보가 없거나 최종 결과가 기준에 미달하면 다시 뽑고,
    MAX_SHAPE_DRAWS번 안에 못 맞추면 ValueError.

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

    hands = _check_input(raw)
    if hand is not None:
        k_fixed = HAND_NAMES.index(hand) if isinstance(hand, str) else int(hand)
        if k_fixed not in hands:
            raise ValueError(f"대상으로 쓸 수 없는 손: {hand}")
        hands = [k_fixed]

    meta = {"kind": kind,
            "shape_label": "wrong" if shape_wrong else "correct",
            "position_label": "wrong" if pos_wrong else "correct",
            "hand": None, "finger": None, "shape_op": None, "direction": None, "offset": None}

    raw_res = resample_sequence(raw) if shape_wrong else None
    for _ in range(MAX_SHAPE_DRAWS):
        out = _copy_raw(raw)
        target = None
        if shape_wrong or pos_wrong:
            for k in rng.permutation(hands):
                k = int(k)
                if shape_wrong:
                    try:
                        meta["finger"], meta["shape_op"] = _apply_shape_error(out, k, rng, finger, shape_op)
                    except ValueError:
                        continue
                target = k
                break
            if target is None:
                continue  # 이번에 뽑은 수치로는 후보가 없음: 다시 뽑는다
            meta["hand"] = HAND_NAMES[target]

        # 공통 흔들림: 손가락 떨림과 수형 회전은 손마다
        rot_deg = [0.0, 0.0]
        for k in range(2):
            _finger_noise(out, k, rng)
            rot_deg[k] = rng.uniform(-JITTER_ROT_DEG, JITTER_ROT_DEG)
            _rotate_hand(out, k, rot_deg[k])
        if not shape_wrong or _final_shape_ok(raw, raw_res, out, target, meta["finger"], meta["shape_op"],
                                              rot_deg[target]):
            break
    else:
        raise ValueError(f"수형 오류 기준을 맞추는 표본을 {MAX_SHAPE_DRAWS}번 안에 뽑지 못함")

    # 수위 이동은 한 번 뽑아 두 손에 같게 (두 손의 상대 위치 유지)
    jitter = _random_small_shift(rng)
    for k in range(2):
        shift = jitter
        if pos_wrong and k == target:
            d = direction if direction is not None else DIRECTIONS[rng.integers(len(DIRECTIONS))]
            shift = _error_shift(rng, d, jitter)
            meta["direction"] = d
            meta["offset"] = [float(shift[0]), float(shift[1])]
        _shift_position(out, k, shift)
    return out, meta
