"""모델 B 입력 테스트 (가짜 키포인트, PyTorch 없이 돌아감)."""
import numpy as np
import pytest

from judge.preprocess import preprocess_sequence, resample_sequence
from model_b.inputs import INPUTS, make_input
from synth import H, W, make_sign

CHANNELS = {"pair": 244, "diff": 122, "user_only": 122, "ref_only": 122, "mask_only": 8}
R_SHAPE, R_POSITION = slice(59, 116), slice(116, 118)  # 오른손의 수형·수위 채널
R_MASKS = [120, 121]  # 오른손의 [손 보임, 수위 유효]


def side(n=32, warp=1.0, dy=0.0, hidden=(), no_shoulder=()):
    """오른손 동작. warp가 1이 아니면 빠르기가 다르고, dy만큼 아래에서 한다."""
    frames = make_sign(n=n, path=lambda t: (0.45 - 0.05 * t ** warp, 0.45 - 0.2 * t ** warp + dy))
    for i in hidden:
        frames[i]["hands"] = []
    for i in no_shoulder:
        frames[i]["body"] = {**frames[i]["body"], "l_shoulder": None}
    return resample_sequence(preprocess_sequence(frames, W, H))


@pytest.mark.parametrize("mode", INPUTS)
def test_shape_and_dtype(mode):
    x = make_input({"user": side(n=40), "ref": side(n=25)}, mode)
    assert x.shape == (CHANNELS[mode], 32) and x.dtype == np.float32 and np.isfinite(x).all()


def test_unknown_mode():
    with pytest.raises(ValueError, match="알 수 없는 입력"):
        make_input({"user": side(), "ref": side()}, "ref")


def test_diff_ignores_speed_but_keeps_position_error():
    ref = side()
    same = make_input({"user": ref, "ref": ref}, "diff")
    assert not same[:118].any()
    slow = side(warp=2.0)
    plain = np.abs(slow["position"][:, 1] - ref["position"][:, 1]).mean()
    aligned = np.abs(make_input({"user": slow, "ref": ref}, "diff")[R_POSITION]).mean()
    assert aligned < 0.3 * plain  # 빠르기만 다르면 DTW가 맞춰 준다
    low = make_input({"user": side(dy=0.1), "ref": ref}, "diff")[R_POSITION]
    assert low[1].mean() > 0.1  # 사용자 - 시범: 아래쪽이 +


def test_masks_mark_unseen_frames():
    user, ref = side(hidden=range(0, 8)), side(no_shoulder=range(24, 32))
    pair = make_input({"user": user, "ref": ref}, "pair")
    assert not pair[R_MASKS, :8].any() and pair[R_MASKS, 8:].all()
    assert pair[122 + 120].all() and not pair[122 + 121, 24:].any()
    diff = make_input({"user": user, "ref": ref}, "diff")  # 시범 시간축: 시범이 보이는 프레임에만 값이 있다
    assert diff[120].all() and diff[121, :24].all() and not diff[121, 24:].any()
    assert not diff[R_POSITION, 24:].any()
    assert not diff[118:120].any()  # 왼손은 안 보임


def test_diff_with_hand_never_seen_is_zero():
    x = make_input({"user": side(hidden=range(32)), "ref": side()}, "diff")
    assert not x.any()


def test_controls_do_not_see_what_they_should_not():
    ref = side()
    a, b = {"user": side(), "ref": ref}, {"user": side(dy=0.2), "ref": ref}
    for mode in ("ref_only", "mask_only"):
        np.testing.assert_array_equal(make_input(a, mode), make_input(b, mode))
    # mask_only는 시범의 좌표도 보지 않는다
    np.testing.assert_array_equal(make_input(a, "mask_only"), make_input({**a, "ref": side(dy=0.2)}, "mask_only"))
    # user_only는 사용자만 보고 시범은 보지 않는다
    np.testing.assert_array_equal(make_input(a, "user_only"), make_input({**a, "ref": side(dy=0.2)}, "user_only"))
    for mode in ("pair", "user_only"):
        assert not np.array_equal(make_input(a, mode), make_input(b, mode))
    np.testing.assert_array_equal(make_input(b, "user_only"), make_input(b, "pair")[:122])
