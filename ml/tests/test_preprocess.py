import numpy as np
import pytest

from judge.preprocess import (
    N_HAND,
    N_POINTS,
    assign_hands,
    body_point,
    hand_visible,
    joint_angles,
    normalize_hand,
    preprocess_sequence,
    resample,
    resample_sequence,
    to_pixels,
)
from synth import H, W, make_body, make_hand, make_sign


def test_hand_side_follows_body_wrist_not_label():
    body = make_body()
    # 사용자 왼손목은 화면 오른쪽(x 큼). 손 하나를 왼손목 가까이에 둔다
    lw = body["l_wrist"][:2]
    hands = assign_hands(body, [{"points": make_hand(lw), "score": 0.9}], W, H)
    assert hands["l_hand"] is not None and hands["r_hand"] is None


def test_two_crossed_hands_are_not_both_assigned_to_one_side():
    body = make_body()
    lw, rw = body["l_wrist"][:2], body["r_wrist"][:2]
    # 순서를 바꿔 넣어도 각각 가까운 쪽으로 배정
    hands = assign_hands(body, [{"points": make_hand(rw)}, {"points": make_hand(lw)}], W, H)
    assert np.allclose(hands["l_hand"][0][0], to_pixels(lw, W, H))
    assert np.allclose(hands["r_hand"][0][0], to_pixels(rw, W, H))


def test_no_assignment_without_body_wrists():
    body = make_body()
    body["l_wrist"][-1] = 0.1  # 둘 다 안 보임
    body["r_wrist"][-1] = 0.1
    hands = assign_hands(body, [{"points": make_hand((0.5, 0.5))}], W, H)
    assert hands == {"l_hand": None, "r_hand": None}


def test_visibility_is_read_from_fourth_slot():
    # API 명세: [x, y, z, visibility]. z(-0.2)를 visibility로 읽으면 안 된다
    body = make_body()
    assert body_point(body, "l_shoulder", W, H) is not None
    body["l_shoulder"][3] = 0.1
    assert body_point(body, "l_shoulder", W, H) is None


def test_three_slot_body_points_still_work():
    # AI Hub 등 [x, y, visibility] 3칸도 받는다
    assert body_point({"nose": [0.5, 0.3, 0.9]}, "nose", W, H) is not None
    assert body_point({"nose": [0.5, 0.3, 0.1]}, "nose", W, H) is None


def test_one_visible_wrist_still_assigns_active_hand():
    # 한 손 단어: 쉬는 오른손이 화면 밖이라 몸의 r_wrist가 안 보임
    body = make_body()
    body["r_wrist"][-1] = 0.05
    lw = body["l_wrist"][:2]
    hands = assign_hands(body, [{"points": make_hand(lw), "score": 0.9}], W, H)
    assert hands["l_hand"] is not None and hands["r_hand"] is None


def test_one_visible_wrist_far_hand_goes_to_other_side():
    body = make_body()
    body["r_wrist"][-1] = 0.05  # 오른손목 안 보임
    rw_guess = (body["r_shoulder"][0] - 0.05, body["r_shoulder"][1] + 0.05)  # 실제로는 오른손이 화면에 있음
    hands = assign_hands(body, [{"points": make_hand(rw_guess)}], W, H)
    assert hands["r_hand"] is not None and hands["l_hand"] is None


def test_one_visible_wrist_two_hands():
    body = make_body()
    body["l_wrist"][-1] = 0.05
    lw, rw = body["l_wrist"][:2], body["r_wrist"][:2]
    hands = assign_hands(body, [{"points": make_hand(lw)}, {"points": make_hand(rw)}], W, H)
    assert np.allclose(hands["r_hand"][0][0], to_pixels(rw, W, H))
    assert np.allclose(hands["l_hand"][0][0], to_pixels(lw, W, H))


def lose_wrists(frames, lost, keys=("l_wrist", "r_wrist")):
    """몸 인식이 손목을 놓친 프레임. 좌표는 화면 아래로 튀고 visibility가 낮다."""
    out = [dict(f, body=dict(f["body"])) for f in frames]
    for i in lost:
        for key in keys:
            x, _, z, _ = out[i]["body"][key]
            out[i]["body"][key] = [x, 1.4, z, 0.1]
    return out


def visible(frames):
    mask = preprocess_sequence(frames, W, H)["mask_raw"]
    return hand_visible(mask, 0), hand_visible(mask, 1)


@pytest.mark.parametrize("hand,k", [("l", 0), ("r", 1)])
@pytest.mark.parametrize("lost", [range(10, 30), range(0, 20), range(5, 25)])
def test_hand_is_kept_while_body_wrists_are_lost(hand, k, lost):
    # 손을 얼굴 앞에 올려서 몸 인식이 손목을 놓쳐도 이어지는 앞뒤 프레임의 좌우를 따른다
    seen = visible(lose_wrists(make_sign(30, path=lambda t: (0.5, 0.6 - 0.3 * t), hand=hand), lost))
    assert seen[k].all() and not seen[1 - k].any()


def test_lost_wrists_do_not_change_features():
    frames = make_sign(30)
    a, b = (preprocess_sequence(f, W, H) for f in (frames, lose_wrists(frames, range(10, 25))))
    for key in ("hand_shape_raw", "hand_angle_raw", "position_raw", "position_valid_raw"):
        assert np.array_equal(a[key], b[key]), key


def test_one_wrong_frame_does_not_flip_the_side():
    # 오른손목을 놓치고 화면 밖 왼손목이 손 근처로 튄 프레임 하나. 이 프레임도, 뒤의 프레임도 오른손이다
    frames = lose_wrists(make_sign(40), range(20, 40))
    x, y = frames[20]["hands"][0]["points"][0][:2]
    frames[20]["body"]["l_wrist"] = [x + 0.02, y, -0.2, 0.6]
    left, right = visible(frames)
    assert right.all() and not left.any()


def test_two_hands_keep_their_sides_while_wrists_are_lost():
    right, left = make_sign(30), make_sign(30, path=lambda t: (0.65, 0.5 - 0.1 * t), hand="l")
    frames = [{"body": dict(r["body"], l_wrist=q["body"]["l_wrist"]), "hands": r["hands"] + q["hands"]}
              for r, q in zip(right, left)]
    a, b = (preprocess_sequence(f, W, H) for f in (frames, lose_wrists(frames, range(8, 30))))
    assert np.array_equal(a["position_raw"], b["position_raw"]) and a["mask_raw"][:, [0, N_HAND]].all()


def test_other_hand_after_a_long_gap_is_not_the_same_hand():
    right = make_sign(15)
    left = lose_wrists(make_sign(15, path=lambda t: (0.7, 0.5), hand="l"), range(15))
    empty = [dict(f, hands=[]) for f in lose_wrists(make_sign(10), range(10))]
    seen = visible(right + empty + left)
    assert seen[1][:15].all() and seen[0][25:].all() and not seen[1][25:].any()


@pytest.mark.parametrize("x,k", [(0.4, 1), (0.62, 0)])
def test_hand_without_any_body_wrist_uses_the_side_of_the_body(x, k):
    frames = make_sign(20, path=lambda t: (x, 0.4 - 0.05 * t))
    seen = visible(lose_wrists(frames, range(20)))
    assert seen[k].all() and not seen[1 - k].any()


def test_hand_normalization_removes_position_and_size():
    a = to_pixels(make_hand((0.3, 0.4), scale=0.05), W, H)
    b = to_pixels(make_hand((0.7, 0.6), scale=0.10), W, H)
    assert np.allclose(normalize_hand(a), normalize_hand(b), atol=1e-6)


def test_joint_angles_straight_vs_bent():
    straight = joint_angles(to_pixels(make_hand((0.5, 0.5), bend=0.0), W, H))
    bent = joint_angles(to_pixels(make_hand((0.5, 0.5), bend=0.6), W, H))
    assert straight.shape == (15,)
    # 검지~소지의 둘째·셋째 관절은 굽히면 각도가 작아진다
    assert (bent[4:] <= straight[4:] + 1e-6).all() and bent[5] < straight[5] - 10


def test_pixel_conversion_keeps_aspect_ratio():
    # 비율 좌표로 같은 0.1 차이라도 가로·세로 픽셀 거리는 다르다
    p = to_pixels([[0.0, 0.0], [0.1, 0.0], [0.0, 0.1]], W, H)
    assert np.isclose(np.linalg.norm(p[1] - p[0]), 64) and np.isclose(np.linalg.norm(p[2] - p[0]), 48)


def test_sequence_shapes_and_mask():
    frames = make_sign(n=20)
    frames[5]["hands"] = []  # 손을 못 찾은 프레임
    raw = preprocess_sequence(frames, W, H)
    assert raw["hand_shape_raw"].shape == (20, 2, N_HAND, 2)
    assert raw["mask_raw"].shape == (20, N_POINTS)
    r = N_HAND  # 오른손 시작 칸
    assert raw["mask_raw"][4, r] == 1 and raw["mask_raw"][5, r] == 0
    assert raw["mask_raw"][:, 0].sum() == 0  # 왼손은 없음
    assert (raw["position_raw"][5] == 0).all()  # 몸 손목으로 대신하지 않음


def test_position_is_relative_to_shoulders():
    body = make_body(center=(0.5, 0.55), shoulder=0.25)
    frames = make_sign(n=5, path=lambda t: (0.5, 0.55), body=body)  # 손목을 양어깨 중점에
    raw = preprocess_sequence(frames, W, H)
    assert np.allclose(raw["position_raw"][:, 1], 0, atol=1e-9)


def test_resample_length_and_gap_interpolation():
    v = np.arange(10, dtype=float)
    valid = np.ones(10, dtype=bool)
    valid[4] = False
    res, ok = resample(v, valid, t=19)
    assert res.shape == (19,) and ok.all()
    assert np.allclose(res, np.linspace(0, 9, 19))


def test_resample_sequence_output_shapes():
    out = resample_sequence(preprocess_sequence(make_sign(n=47), W, H))
    assert out["hand_shape"].shape == (32, 2, N_HAND, 2)
    assert out["hand_angle"].shape == (32, 2, 15)
    assert out["position"].shape == (32, 2, 2)
    assert out["mask"].shape == (32, N_POINTS)
    assert out["mask"][:, N_HAND].all() and not out["mask"][:, 0].any()


def test_position_marked_invalid_when_shoulders_hidden():
    import copy

    frames = make_sign(n=6)
    frames[2]["body"] = copy.deepcopy(frames[2]["body"])
    frames[2]["body"]["l_shoulder"][-1] = 0.1
    raw = preprocess_sequence(frames, W, H)
    assert raw["mask_raw"][2, N_HAND] == 1  # 손은 보임
    assert not raw["position_valid_raw"][2, 1] and raw["position_valid_raw"][1, 1]
    out = resample_sequence(raw, t=6)
    assert out["position_valid"][:, 1].all()  # 사이 프레임은 앞뒤로 보간


def test_hand_size_survives_tilt():
    # 손이 카메라 쪽으로 기울면 손목~손가락 방향만 짧아진다. 그래도 좌표가 튀지 않아야 한다
    hand = np.zeros((N_HAND, 2))
    hand[[5, 9, 13, 17]] = [[-38, 93], [0, 100], [28, 93], [50, 80]]
    hand[[8, 12, 16, 20]] = [[-60, 180], [0, 200], [40, 180], [80, 150]]
    tilted = hand * [1.0, 0.1]
    assert np.abs(normalize_hand(hand)).max() < 2.5
    assert np.abs(normalize_hand(tilted)).max() < 2.5


@pytest.mark.parametrize("break_hand", [
    lambda pts: pts[8].__setitem__(0, float("nan")),
    lambda pts: [p.__setitem__(slice(None), pts[0]) for p in pts],
], ids=["NaN", "한 점"])
def test_broken_hand_counts_as_not_found(break_hand):
    frames = make_sign(n=3)
    break_hand(frames[1]["hands"][0]["points"])
    raw = preprocess_sequence(frames, W, H)
    assert raw["mask_raw"][:, N_HAND].tolist() == [1, 0, 1]
    assert np.isfinite(raw["hand_shape_raw"]).all()


def test_nan_body_point_counts_as_not_visible():
    frames = make_sign(n=2)
    frames[1]["body"]["l_shoulder"] = [float("nan"), 0.5, 0.0, 0.9]
    raw = preprocess_sequence(frames, W, H)
    assert raw["position_valid_raw"][:, 1].tolist() == [True, False]
