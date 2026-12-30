"""기준선 A: DTW 거리 + 요소별 임계값으로 수형·수위를 판정한다.

- 시범(기준) 동작과 사용자 동작을 DTW로 맞춘 뒤, 정렬된 프레임끼리의 평균 거리를 본다.
- 임계값은 AI Hub에서 같은 단어를 한 여러 촬영자의 거리 분포로 잡는다 (fit_threshold).
- 결과는 코드만 돌려준다. 문장은 화면이 만든다 (11/29 결정 1).
- 보류 사유 우선순위: BODY > HAND > FRAMES > LOW_QUALITY > UNCERTAIN (11/29 결정 13)

입력은 preprocess.preprocess_sequence() 의 결과(재표본화 전, *_raw)다.
"""
import numpy as np

from .preprocess import BODY_KEYS, N_HAND, hand_visible, position_valid

# 잠정값 (상수 하나로 두고 문서에 "잠정"으로 적는다)
MIN_FRAMES = 10  # 손이 보이는 프레임이 이보다 적으면 TOO_FEW_FRAMES
VISIBLE_RATIO_MIN = 0.5  # 동작 구간에서 이 비율보다 적게 보이면 BODY/HAND_NOT_VISIBLE
LENGTH_RATIO_MIN = 0.4  # 손이 보인 프레임이 시범의 이 비율보다 적으면 동작을 많이 놓친 것으로 봄 (HAND_NOT_VISIBLE)
HAND_SCORE_MIN = 0.5  # 손 신뢰도 평균이 이보다 낮으면 LOW_QUALITY
UNCERTAIN_MARGIN = 0.1  # 거리가 임계값 ±10% 안이면 UNCERTAIN
ACTIVE_HAND_RATIO = 0.5  # 시범에서 이 비율 이상 보이는 손만 판정 대상
DEFAULT_THRESHOLD = {"shape": 0.963, "position": 0.317}  # AI Hub 촬영자 3명, 단어 50개의 95% 지점 (2026-12-29, fit.py)
DIRECTION_MIN_RATIO = 0.3  # 한쪽으로 치우친 정도가 평균 거리의 이 비율보다 작으면 방향을 말하지 않음
THRESHOLD_QUANTILE = 0.95  # 정상 촬영자 거리 분포의 이 분위수를 임계값으로

FINGERTIPS = (4, 8, 12, 16, 20)  # 엄지~소지 끝

_SHOULDERS = [2 * N_HAND + BODY_KEYS.index(k) for k in ("l_shoulder", "r_shoulder")]


class BadReference(ValueError):
    """시범으로 쓸 수 없는 영상 (손이나 어깨가 충분히 안 보임)."""


def dtw(a, b):
    """DTW 정렬. a: (n, d), b: (m, d) → (경로 평균 거리, 경로 [(i, j), ...])."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("특징에 NaN이나 무한대가 있음 (전처리에서 걸러져야 함)")
    n, m = len(a), len(b)
    cost = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)
    acc = np.full((n + 1, m + 1), np.inf)
    acc[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            acc[i, j] = cost[i - 1, j - 1] + min(acc[i - 1, j], acc[i, j - 1], acc[i - 1, j - 1])
    # 경로 되짚기
    i, j, path = n, m, []
    while i > 0 and j > 0:
        path.append((i - 1, j - 1))
        step = np.argmin([acc[i - 1, j - 1], acc[i - 1, j], acc[i, j - 1]])
        if step == 0:
            i, j = i - 1, j - 1
        elif step == 1:
            i -= 1
        else:
            j -= 1
    path.reverse()
    return float(acc[n, m] / len(path)), path


def shape_features(raw, k):
    """k번 손의 수형 특징 9개: 손목~손가락 끝 거리 5개 + 이웃한 손가락 끝 사이 거리 4개 (보이는 프레임만).

    손 크기로 나눈 좌표에서 재므로 단위는 손 크기 배수다. 손가락을 편 정도와 벌린 정도만 보고, 손이 화면
    안에서 도는 것(수향)에는 바뀌지 않는다. 좌표 21개를 그대로 비교하면 촬영자끼리의 차이가 한 손가락
    오류보다 커서 오류가 묻힌다.
    """
    vis = hand_visible(raw["mask_raw"], k)
    tips = raw["hand_shape_raw"][vis, k][:, FINGERTIPS]
    reach = np.linalg.norm(tips, axis=2)
    gaps = np.linalg.norm(np.diff(tips, axis=1), axis=2)
    return np.concatenate([reach, gaps], axis=1)


def position_features(raw, k):
    """k번 손의 수위 특징. 어깨가 안 보여 정규화가 안 된 프레임은 뺀다."""
    return raw["position_raw"][position_valid(raw, k), k]


def active_hands(ref_raw):
    """시범에서 충분히 보이는 손 (0 = 왼손, 1 = 오른손)."""
    return [k for k in range(2) if hand_visible(ref_raw["mask_raw"], k).mean() >= ACTIVE_HAND_RATIO]


def fit_threshold(distances, q=THRESHOLD_QUANTILE):
    """정상 촬영자들과 시범 사이 거리 분포 → 임계값."""
    return float(np.quantile(np.asarray(distances, float), q))


def score_from_distance(d, threshold):
    """0~1, 클수록 시범과 비슷함. 거리가 임계값과 같으면 0.5."""
    return float(threshold / (threshold + d)) if threshold > 0 else 0.0


def direction(user_pos, ref_pos, path):
    """수위가 틀렸을 때 손을 옮겨야 할 방향 (사용자 기준 up/down/left/right).

    좌표는 반전 전 화면 기준: y가 크면 아래, x가 크면 화면 오른쪽 = 사용자 왼쪽.
    앞뒤로 반대쪽에 벗어나 평균이 상쇄되면 한 방향으로 말할 수 없으므로 None.
    """
    diffs = np.array([user_pos[i] - ref_pos[j] for i, j in path])
    dx, dy = diffs.mean(axis=0)
    if np.hypot(dx, dy) < DIRECTION_MIN_RATIO * np.linalg.norm(diffs, axis=1).mean():
        return None
    if abs(dy) >= abs(dx):
        return "up" if dy > 0 else "down"
    # 손이 화면 오른쪽(사용자 왼쪽)으로 치우쳤으면 사용자 오른쪽으로 옮긴다
    return "right" if dx > 0 else "left"


def _sign_span(mask, hands):
    """판정하는 손이 처음 보인 프레임부터 마지막으로 보인 프레임까지. 한 번도 안 보이면 전체."""
    seen = np.flatnonzero(np.any([hand_visible(mask, k) for k in hands], axis=0))
    return slice(seen[0], seen[-1] + 1) if len(seen) else slice(None)


def _hold_reason(user_raw, ref_raw, hands):
    """입력 상태로 정해지는 보류 사유 (UNCERTAIN 제외). 없으면 None.

    보이는 비율은 동작 구간에서만 잰다. 촬영은 5초 동안 이어져서, 손을 올리기 전과 내린 뒤까지 세면
    2초짜리 동작을 제대로 해도 HAND_NOT_VISIBLE이 된다.
    """
    full = user_raw["mask_raw"]
    if len(full) == 0:
        return "TOO_FEW_FRAMES"
    mask = full[_sign_span(full, hands)]
    if mask[:, _SHOULDERS].all(axis=1).mean() < VISIBLE_RATIO_MIN:
        return "BODY_NOT_VISIBLE"
    if any(hand_visible(mask, k).mean() < VISIBLE_RATIO_MIN for k in hands):
        return "HAND_NOT_VISIBLE"
    # 잘라낸 앞뒤가 쉬는 시간이 아니라 손을 놓친 구간이면, 남은 부분만으로 틀렸다고 하지 않는다
    if len(mask) < len(full) and any(
        hand_visible(mask, k).sum() < LENGTH_RATIO_MIN * hand_visible(ref_raw["mask_raw"], k).sum() for k in hands
    ):
        return "HAND_NOT_VISIBLE"
    if any(hand_visible(mask, k).sum() < MIN_FRAMES for k in hands):
        return "TOO_FEW_FRAMES"
    if any(position_valid(user_raw, k).sum() < MIN_FRAMES for k in hands):
        return "TOO_FEW_FRAMES"  # 손은 보여도 어깨와 함께 보인 프레임이 모자람
    scores = user_raw["hand_score_raw"][:, hands]
    if np.isfinite(scores).any() and np.nanmean(scores) < HAND_SCORE_MIN:
        return "LOW_QUALITY"
    return None


def _hold_result(reason):
    return {
        "shape": {"verdict": "hold", "score": None},
        "position": {"verdict": "hold", "score": None, "direction": None},
        "hold_reason": reason,
    }


def measure(user_raw, ref_raw):
    """임계값을 적용하기 전의 (거리, 수위 방향, 입력 보류 사유)."""
    hands = active_hands(ref_raw)
    if not hands:
        raise BadReference("시범 동작에서 손이 충분히 보이지 않음")
    if any(position_valid(ref_raw, k).sum() < MIN_FRAMES for k in hands):
        raise BadReference(f"시범 동작에서 어깨와 손이 함께 보이는 프레임이 {MIN_FRAMES}개보다 적음")

    reason = _hold_reason(user_raw, ref_raw, hands)
    if reason:
        return None, None, reason

    # 손이 여럿이면 거리가 가장 큰(가장 많이 다른) 손으로 판정
    shape_d, pos_d, pos_dir = -1.0, -1.0, None
    for k in hands:
        d_s, _ = dtw(shape_features(user_raw, k), shape_features(ref_raw, k))
        up, rp = position_features(user_raw, k), position_features(ref_raw, k)
        d_p, path = dtw(up, rp)
        shape_d = max(shape_d, d_s)
        if d_p > pos_d:
            pos_d, pos_dir = d_p, direction(up, rp, path)

    return {"shape": shape_d, "position": pos_d}, pos_dir, None


def judge(user_raw, ref_raw, thresholds=None):
    """사용자 동작을 시범과 비교해 수형·수위를 판정한다.

    반환 예:
      {"shape": {"verdict": "wrong", "score": 0.42},
       "position": {"verdict": "correct", "score": 0.88, "direction": None},
       "hold_reason": None, "distance": {"shape": 0.69, "position": 0.04}}
    """
    th = {**DEFAULT_THRESHOLD, **(thresholds or {})}
    distance, pos_dir, reason = measure(user_raw, ref_raw)
    if reason:
        return _hold_result(reason)
    shape_d, pos_d = distance["shape"], distance["position"]

    # 판정 점수가 임계값 근처로 애매하면 UNCERTAIN (입력이 괜찮을 때만 나오므로 우선순위 맨 뒤)
    if any(abs(d - th[e]) <= UNCERTAIN_MARGIN * th[e] for e, d in (("shape", shape_d), ("position", pos_d))):
        result = _hold_result("UNCERTAIN")
    else:
        pos_ok = pos_d <= th["position"]
        result = {
            "shape": {"verdict": "correct" if shape_d <= th["shape"] else "wrong",
                      "score": score_from_distance(shape_d, th["shape"])},
            "position": {"verdict": "correct" if pos_ok else "wrong",
                         "score": score_from_distance(pos_d, th["position"]),
                         "direction": None if pos_ok else pos_dir},
            "hold_reason": None,
        }
    result["distance"] = distance
    return result
