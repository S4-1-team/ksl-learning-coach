import numpy as np
import pytest

from judge.baseline_a import dtw, fit_threshold, judge, score_from_distance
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
