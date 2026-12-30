import copy

import numpy as np
import pytest

from judge.baseline_a import MIN_FRAMES, dtw, fit_threshold, judge, score_from_distance
from judge.preprocess import preprocess_sequence
from synth import H, W, make_sign

REF_PATH = lambda t: (0.45 - 0.05 * t, 0.45 - 0.10 * t)  # noqa: E731


def raw(frames):
    return preprocess_sequence(frames, W, H)


@pytest.fixture
def ref():
    return raw(make_sign(n=30, path=REF_PATH))


def test_dtw_identical_is_zero_and_absorbs_speed_change():
    a = np.linspace(0, 1, 20)[:, None]
    b = np.linspace(0, 1, 35)[:, None]  # 같은 동작을 더 천천히
    assert dtw(a, a)[0] == 0
    assert dtw(a, b)[0] < 0.03


def test_same_sign_is_correct(ref):
    r = judge(raw(make_sign(n=40, path=REF_PATH)), ref)  # 속도만 다름
    assert r["hold_reason"] is None
    assert r["shape"]["verdict"] == "correct" and r["position"]["verdict"] == "correct"
    assert r["position"]["direction"] is None


def test_bent_fingers_are_shape_wrong(ref):
    r = judge(raw(make_sign(n=30, path=REF_PATH, bend=0.9)), ref)
    assert r["shape"]["verdict"] == "wrong"
    assert r["position"]["verdict"] == "correct"


def test_hand_too_low_says_move_up(ref):
    low = lambda t: (REF_PATH(t)[0], REF_PATH(t)[1] + 0.15)  # noqa: E731 화면 아래쪽
    r = judge(raw(make_sign(n=30, path=low)), ref)
    assert r["position"]["verdict"] == "wrong" and r["position"]["direction"] == "up"


def test_hand_toward_user_left_says_move_right(ref):
    # 화면 오른쪽 = 사용자 왼쪽으로 치우침 → 사용자 오른쪽으로 옮겨야 함
    shifted = lambda t: (REF_PATH(t)[0] + 0.2, REF_PATH(t)[1])  # noqa: E731
    r = judge(raw(make_sign(n=30, path=shifted)), ref)
    assert r["position"]["direction"] == "right"


def test_hold_body_first(ref):
    frames = make_sign(n=30, path=REF_PATH)
    for f in frames:
        f["body"]["l_shoulder"][-1] = 0.1  # 어깨 안 보임
        f["hands"] = []  # 손도 없지만 몸이 우선
    assert judge(raw(frames), ref)["hold_reason"] == "BODY_NOT_VISIBLE"


def test_hold_hand_not_visible(ref):
    frames = make_sign(n=30, path=REF_PATH)
    for f in frames[:20]:
        f["hands"] = []
    assert judge(raw(frames), ref)["hold_reason"] == "HAND_NOT_VISIBLE"


def with_idle(frames, before, after, **body):
    """동작 앞뒤에 손을 내리고 있는 시간을 붙인다 (손은 안 잡히고 몸은 보인다)."""
    rest = dict(frames[0], hands=[], body={**frames[0]["body"], **body})
    return [rest] * before + frames + [rest] * after


@pytest.mark.parametrize("before,after", [(85, 0), (0, 85), (40, 45)])
def test_rest_before_and_after_the_sign_is_not_a_hold(ref, before, after):
    # 5초(115프레임) 촬영에서 동작은 30프레임. 쉬는 시간은 판정에 영향을 주지 않아야 한다
    frames = make_sign(n=30, path=REF_PATH)
    r = judge(raw(with_idle(frames, before, after)), ref)
    assert r["hold_reason"] is None and r["distance"] == judge(raw(frames), ref)["distance"]


def test_shoulders_are_checked_only_during_the_sign(ref):
    frames = with_idle(make_sign(n=30, path=REF_PATH), 40, 45, l_shoulder=None)
    assert judge(raw(frames), ref)["hold_reason"] is None


def test_hand_lost_in_the_middle_is_still_a_hold(ref):
    frames = make_sign(n=40, path=REF_PATH)
    for f in frames[8:32]:
        f["hands"] = []
    assert judge(raw(with_idle(frames, 30, 30)), ref)["hold_reason"] == "HAND_NOT_VISIBLE"


def test_short_glimpse_of_the_hand_is_a_hold(ref):
    # 시범은 30프레임인데 손은 11프레임만 보였다. 동작을 거의 놓친 것이라 틀렸다고 하지 않는다
    frames = make_sign(n=30, path=REF_PATH)
    for f in frames[11:]:
        f["hands"] = []
    assert judge(raw(frames), ref)["hold_reason"] == "HAND_NOT_VISIBLE"


def test_hold_too_few_frames(ref):
    assert judge(raw(make_sign(n=6, path=REF_PATH)), ref)["hold_reason"] == "TOO_FEW_FRAMES"


def test_hold_low_quality(ref):
    frames = make_sign(n=30, path=REF_PATH)
    for f in frames:
        f["hands"][0]["score"] = 0.2
    assert judge(raw(frames), ref)["hold_reason"] == "LOW_QUALITY"


def test_uncertain_near_threshold(ref):
    user = raw(make_sign(n=30, path=REF_PATH, bend=0.9))
    d = judge(user, ref)["distance"]["shape"]
    r = judge(user, ref, thresholds={"shape": d})  # 거리가 임계값과 같음
    assert r["hold_reason"] == "UNCERTAIN"


def test_threshold_and_score_helpers():
    assert fit_threshold([0.1, 0.2, 0.3, 0.4], q=0.5) == pytest.approx(0.25)
    assert score_from_distance(0.3, 0.3) == pytest.approx(0.5)
    assert score_from_distance(0.0, 0.3) == 1.0


def test_partly_hidden_shoulder_does_not_bias_position():
    # 제자리 동작에서 어깨가 10프레임 가려져도 수위 거리는 0이어야 한다
    # (예전에는 어깨 없는 프레임의 수위가 [0, 0]으로 DTW에 들어가 '틀림, up'이 나왔음)
    still = lambda t: (0.45, 0.45)
    ref = raw(make_sign(n=30, path=still))
    frames = make_sign(n=30, path=still)
    for f in frames[:10]:
        f["body"] = copy.deepcopy(f["body"])
        f["body"]["l_shoulder"][-1] = 0.1
    r = judge(raw(frames), ref)
    assert r["hold_reason"] is None
    assert r["distance"]["position"] == pytest.approx(0.0, abs=1e-9)
    assert r["position"]["verdict"] == "correct" and r["position"]["direction"] is None


def test_too_few_frames_with_shoulders(ref):
    # 어깨가 보이는 프레임이 절반은 넘지만 MIN_FRAMES(10)보다 적으면 TOO_FEW_FRAMES
    frames = make_sign(n=18, path=REF_PATH)
    for f in frames[:9]:
        f["body"] = copy.deepcopy(f["body"])
        f["body"]["r_shoulder"][-1] = 0.1
    assert judge(raw(frames), ref)["hold_reason"] == "TOO_FEW_FRAMES"


def test_no_direction_when_errors_cancel_out():
    # 앞 절반은 오른쪽, 뒤 절반은 왼쪽으로 같은 만큼 벗어나면 "아래로" 같은 엉뚱한 안내가 나오면 안 된다
    ref = raw(make_sign(n=40, path=lambda t: (0.45, 0.45)))
    user = raw(make_sign(n=40, path=lambda t: (0.45 + (0.2 if t < 0.5 else -0.2), 0.45)))
    r = judge(user, ref)
    assert r["position"]["verdict"] == "wrong" and r["position"]["direction"] is None


@pytest.mark.parametrize("n,usable", [(MIN_FRAMES - 1, False), (MIN_FRAMES, True)])
def test_reference_needs_enough_position_frames(ref, n, usable):
    # 손은 계속 보이지만 어깨가 앞 n프레임에서만 보이는 시범
    frames = make_sign(n=30, path=REF_PATH)
    for f in frames[n:]:
        f["body"]["l_shoulder"] = f["body"]["r_shoulder"] = None
    if usable:
        assert judge(ref, raw(frames))["distance"]
    else:
        with pytest.raises(ValueError, match="시범"):
            judge(ref, raw(frames))


def test_nan_features_are_rejected(ref):
    broken = copy.deepcopy(ref)
    broken["hand_shape_raw"][5] = np.nan
    with pytest.raises(ValueError):
        judge(broken, ref)


def _edit_hand(raw, change):
    """오른손 좌표만 바꾼 복사본."""
    out = copy.deepcopy(raw)
    out["hand_shape_raw"][:, 1] = change(out["hand_shape_raw"][:, 1])
    return out


@pytest.mark.parametrize("deg", [-40, 25, 40])
def test_turned_hand_keeps_shape_correct(ref, deg):
    # 수향은 판정 범위가 아니므로 손을 화면 안에서 돌려도 수형은 맞아야 한다
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    r = judge(_edit_hand(ref, lambda p: p @ np.array([[c, s], [-s, c]])), ref)
    assert r["shape"]["verdict"] == "correct" and r["distance"]["shape"] < 1e-6


@pytest.mark.parametrize("finger", [1, 2, 3, 4])
def test_one_folded_finger_is_shape_wrong(ref, finger):
    first = 1 + 4 * finger  # 검지 5, 중지 9, 약지 13, 소지 17

    def fold(p):
        p[:, first + 1: first + 4] = p[:, first: first + 1] * 0.8  # 끝마디가 손바닥 쪽으로 접힘
        return p

    r = judge(_edit_hand(ref, fold), ref)
    assert r["shape"]["verdict"] == "wrong" and r["position"]["verdict"] == "correct"
