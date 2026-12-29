"""모델 B 입력 만들기: dataset.build_dataset()의 표본 하나 → (채널, 32) 배열. PyTorch 없이 돌아간다.

입력 방식
- pair:      사용자와 시범의 특징을 나란히 넣는다
- diff:      기준선 A의 DTW로 맞춘 뒤 (사용자 - 시범)을 넣는다. 시간축은 시범의 32프레임
- user_only: 사용자만 (마스크 포함). 시범과 비교하지 않고 맞히는 정도를 본다. 틀린 동작은 사용자만 봐도 티가 날 수
  있어 찍는 수준보다 높을 수 있지만, pair·diff가 이보다 뚜렷이 높아야 시범과 비교해서 맞힌다고 볼 수 있다
- ref_only:  시범만. 사용자를 못 보므로 찍는 수준이어야 정상
- mask_only: 사용자와 시범의 마스크만. 좌표를 못 보므로 찍는 수준이어야 정상

ref_only·mask_only가 찍는 수준보다 잘 맞히면, 표본을 만들거나 거르는 과정에서 라벨이 새는 것이다.

손마다 좌표 21점(42) + 관절 각도 15 + 수위 2 = 59채널에, 손이 보이는지와 수위가 유효한지(마스크 2채널)를
붙인다. 안 보이는 프레임의 값은 0이라 마스크가 없으면 진짜 0과 구분할 수 없다.

판정할 손(표본의 hands)만 쓴다. 한 손 단어에서 반대 손이 잠깐 잡혀도 판정과 상관없으므로, 다섯 방식 모두
나머지 손의 좌표와 마스크를 0으로 한다.
"""
import numpy as np

from judge.baseline_a import dtw, position_features, shape_features
from judge.preprocess import N_HAND, hand_visible, position_valid

COMPARE_INPUTS = ("pair", "diff")  # val로 하나를 고르는 후보
CONTROL_INPUTS = ("user_only", "ref_only", "mask_only")  # 확인용. 고르지 않는다
INPUTS = COMPARE_INPUTS + CONTROL_INPUTS


def _only_hands(side, hands):
    """판정하지 않는 손의 좌표와 마스크를 0으로 한 복사본."""
    out = {key: v.copy() for key, v in side.items()}
    for k in range(2):
        if k not in hands:
            for key in ("hand_shape", "hand_angle", "position", "position_valid"):
                out[key][:, k] = 0
            out["mask"][:, k * N_HAND:(k + 1) * N_HAND] = 0
    return out


def _masks(side):
    """(32, 4): 손별 [손이 보임, 수위가 유효함]."""
    return np.stack([m for k in range(2) for m in (hand_visible(side["mask"], k), side["position_valid"][:, k])], axis=1)


def _values(side, k):
    """k번 손의 (수형 특징 (32, 57), 수위 (32, 2)). 각도는 180으로 나눠 다른 값과 크기를 맞춘다."""
    shape = np.concatenate([side["hand_shape"][:, k].reshape(-1, 42), side["hand_angle"][:, k] / 180.0], axis=1)
    return shape, side["position"][:, k]


def _features(side):
    return np.concatenate([v for k in range(2) for v in _values(side, k)] + [_masks(side)], axis=1)


def _as_raw(side):
    """기준선 A의 특징 함수가 읽는 키 이름으로."""
    return {"mask_raw": side["mask"], "hand_shape_raw": side["hand_shape"], "position_raw": side["position"],
            "position_valid_raw": side["position_valid"]}


def _aligned_diff(user, ref, user_frames, ref_frames, path_features):
    """DTW 경로로 맞춘 (사용자 - 시범)을 시범 시간축에 놓는다. → (차이, 값이 있는 프레임)

    시범 한 프레임에 사용자 여러 프레임이 맞으면 평균을 쓴다. 보이는 프레임끼리만 맞추고,
    한쪽이 전혀 안 보이면 모두 0.
    """
    out, ok = np.zeros(ref.shape), np.zeros(len(ref), dtype=bool)
    ui, ri = np.flatnonzero(user_frames), np.flatnonzero(ref_frames)
    if len(ui) == 0 or len(ri) == 0:
        return out, ok
    _, path = dtw(*path_features)
    i, j = np.array(path).T
    np.add.at(out, ri[j], user[ui[i]] - ref[ri[j]])
    out[ri] /= np.bincount(j, minlength=len(ri))[:, None]
    ok[ri] = True
    return out, ok


def _diff(user, ref):
    """기준선 A처럼 손마다, 수형과 수위를 따로 맞춘다."""
    ur, rr = _as_raw(user), _as_raw(ref)
    values, masks = [], []
    for k in range(2):
        (us, up), (rs, rp) = _values(user, k), _values(ref, k)
        for u, r, visible, features in ((us, rs, lambda s: hand_visible(s["mask_raw"], k), shape_features),
                                        (up, rp, lambda s: position_valid(s, k), position_features)):
            d, ok = _aligned_diff(u, r, visible(ur), visible(rr), (features(ur, k), features(rr, k)))
            values.append(d)
            masks.append(ok)
    return np.concatenate(values + [np.stack(masks, axis=1)], axis=1)


def make_input(sample, mode):
    """표본 → (채널, 32) float32. 표본의 user, ref, hands만 읽는다 (라벨은 필요 없음)."""
    user, ref = (_only_hands(sample[name], sample["hands"]) for name in ("user", "ref"))
    if mode == "pair":
        x = np.concatenate([_features(user), _features(ref)], axis=1)
    elif mode == "diff":
        x = _diff(user, ref)
    elif mode == "user_only":
        x = _features(user)
    elif mode == "ref_only":
        x = _features(ref)
    elif mode == "mask_only":
        x = np.concatenate([_masks(user), _masks(ref)], axis=1)
    else:
        raise ValueError(f"알 수 없는 입력 방식: {mode}")
    return x.T.astype(np.float32)
