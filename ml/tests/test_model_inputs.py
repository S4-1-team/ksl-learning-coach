"""모델 B 입력 테스트 (가짜 키포인트, PyTorch 없이 돌아감)."""
import csv

import numpy as np
import pytest

from judge.aihub import save_npz
from judge.baseline_a import active_hands, dtw
from judge.preprocess import preprocess_sequence, resample_sequence
from model_b.dataset import build_dataset
from model_b.inputs import INPUTS, make_input
from synth import H, W, make_body, make_hand

CHANNELS = {"pair": 244, "diff": 122, "user_only": 122, "ref_only": 122, "mask_only": 8}
# 한 사람(또는 차이)의 채널: 손마다 [수형, 수위], 그 뒤에 손마다 [손 보임, 수위 유효]
SHAPE = {"l": slice(0, 57), "r": slice(59, 116)}
POSITION = {"l": slice(57, 59), "r": slice(116, 118)}
MASKS = {"l": slice(118, 120), "r": slice(120, 122)}
HANDS = {"l": [0], "r": [1], "lr": [0, 1]}


def frames_of(which="r", n=32, warp=1.0, dy=0.0, bend=0.0, hidden=(), no_shoulder=(), only=None):
    """which 손("l", "r", "lr")으로 하는 동작.

    warp가 1이 아니면 빠르기가 다르다. dy(아래로)와 bend는 손마다 {"l": 값} 또는 숫자.
    only {"l": 프레임들}: 그 손은 이 프레임에서만 보인다.
    """
    def at(v, h):
        return v.get(h, 0.0) if isinstance(v, dict) else v

    frames = []
    for i in range(n):
        t = (i / (n - 1)) ** warp
        body, hands = dict(make_body()), []
        for h in which:
            x = 0.45 - 0.05 * t if h == "r" else 0.55 + 0.05 * t
            wrist = (x, 0.45 - 0.2 * t + at(dy, h))
            body[f"{h}_wrist"] = [*wrist, -0.2, 0.99]
            if i not in hidden and (only is None or h not in only or i in only[h]):
                hands.append({"points": make_hand(wrist, bend=at(bend, h)), "score": 0.95})
        if i in no_shoulder:
            body["l_shoulder"] = None
        frames.append({"body": body, "hands": hands})
    return frames


def side(which="r", **kw):
    return resample_sequence(preprocess_sequence(frames_of(which, **kw), W, H))


def sample(user, ref, which="r"):
    return {"user": user, "ref": ref, "hands": HANDS[which]}


@pytest.mark.parametrize("mode", INPUTS)
def test_shape_and_dtype(mode):
    x = make_input(sample(side(n=40), side(n=25)), mode)
    assert x.shape == (CHANNELS[mode], 32) and x.dtype == np.float32 and np.isfinite(x).all()


def test_unknown_mode():
    with pytest.raises(ValueError, match="알 수 없는 입력"):
        make_input(sample(side(), side()), "ref")


def test_diff_ignores_speed_but_keeps_position_error():
    ref = side()
    same = make_input(sample(ref, ref), "diff")
    assert not same[:118].any()
    slow = side(warp=2.0)
    plain = np.abs(slow["position"][:, 1] - ref["position"][:, 1]).mean()
    aligned = np.abs(make_input(sample(slow, ref), "diff")[POSITION["r"]]).mean()
    assert aligned < 0.3 * plain  # 빠르기만 다르면 DTW가 맞춰 준다
    low = make_input(sample(side(dy=0.1), ref), "diff")[POSITION["r"]]
    assert low[1].mean() > 0.1  # 사용자 - 시범: 아래쪽이 +


def test_diff_averages_user_frames_matched_to_one_ref_frame():
    user, ref = side(warp=3.0), side()
    u, r = user["position"][:, 1], ref["position"][:, 1]
    matched = {}
    for i, j in dtw(u, r)[1]:
        matched.setdefault(j, []).append(u[i])
    assert max(map(len, matched.values())) >= 3  # 여러 프레임이 한 프레임에 맞는 경우가 실제로 있다
    want = np.array([np.mean(matched[j], axis=0) - r[j] for j in range(32)])
    np.testing.assert_allclose(make_input(sample(user, ref), "diff")[POSITION["r"]].T, want, atol=1e-6)


@pytest.mark.parametrize("which", ["l", "lr"])
def test_diff_sees_left_hand(which):
    # 왼손만 0.1 낮고 손가락을 굽혔다. 양손 단어의 오른손은 시범과 같다
    user, ref = side(which, dy={"l": 0.1}, bend={"l": 0.3}), side(which)
    x = make_input(sample(user, ref, which), "diff")
    assert x[POSITION["l"]][1].mean() > 0.1
    points, angles = x[SHAPE["l"]][:42], x[SHAPE["l"]][42:]
    assert len(angles) == 15
    assert np.abs(points).max() > 0.1 and np.abs(angles).max() > 0.05  # 각도는 180으로 나눈 값 (0.05 = 9도)
    assert x[MASKS["l"]].all()
    assert not x[SHAPE["r"]].any() and not x[POSITION["r"]].any()
    assert x[MASKS["r"]].all() == (which == "lr")


@pytest.mark.parametrize("which", HANDS)
def test_masks_mark_unseen_frames(which):
    s = sample(side(which, hidden=range(0, 8)), side(which, no_shoulder=range(24, 32)), which)
    seen_user, seen_ref = np.zeros((4, 32)), np.zeros((4, 32))  # [왼손 보임, 왼손 수위, 오른손 보임, 오른손 수위]
    for k in HANDS[which]:
        seen_user[2 * k:2 * k + 2, 8:] = 1
        seen_ref[2 * k], seen_ref[2 * k + 1, :24] = 1, 1
        for seen, key in ((seen_user, "user"), (seen_ref, "ref")):  # 기대값이 표본의 원래 마스크와도 같다
            np.testing.assert_array_equal(seen[2 * k], s[key]["mask"][:, k * 21])
            np.testing.assert_array_equal(seen[2 * k + 1], s[key]["position_valid"][:, k])
    np.testing.assert_array_equal(make_input(s, "mask_only"), np.concatenate([seen_user, seen_ref]))
    np.testing.assert_array_equal(make_input(s, "user_only")[118:], seen_user)
    np.testing.assert_array_equal(make_input(s, "ref_only")[118:], seen_ref)
    pair = make_input(s, "pair")
    np.testing.assert_array_equal(pair[118:122], seen_user)
    np.testing.assert_array_equal(pair[240:], seen_ref)
    diff = make_input(s, "diff")  # 시범 시간축: 시범이 보이는 프레임에만 값이 있다
    np.testing.assert_array_equal(diff[118:], seen_ref)
    for h in which:
        assert not diff[POSITION[h], 24:].any()


def test_two_hand_masks_keep_left_and_right():
    # 두 손이 가려지는 프레임이 서로 다르고, 사용자와 시범도 다르다. 좌우가 바뀌면 드러난다
    user = side("lr", only={"l": range(0, 20), "r": range(10, 32)}, no_shoulder=range(28, 32))
    ref = side("lr", only={"l": range(5, 32), "r": range(0, 16)}, no_shoulder=range(0, 3))
    s = sample(user, ref, "lr")
    # 손마다 [손이 보이는 구간, 수위가 유효한 구간]: 왼손, 오른손 순서
    spans = {"user": [(0, 20), (0, 20), (10, 32), (10, 28)], "ref": [(5, 32), (5, 32), (0, 16), (3, 16)]}
    want = {key: np.array([[a <= i < b for i in range(32)] for a, b in v]) for key, v in spans.items()}
    for key in want:
        for k in HANDS["lr"]:
            np.testing.assert_array_equal(s[key]["mask"][:, k * 21], want[key][2 * k])
            np.testing.assert_array_equal(s[key]["position_valid"][:, k], want[key][2 * k + 1])
    both = np.concatenate([want["user"], want["ref"]])
    pair = make_input(s, "pair")
    np.testing.assert_array_equal(make_input(s, "mask_only"), both)
    np.testing.assert_array_equal(np.concatenate([pair[118:122], pair[240:]]), both)
    np.testing.assert_array_equal(make_input(s, "user_only")[118:], want["user"])
    np.testing.assert_array_equal(make_input(s, "ref_only")[118:], want["ref"])
    np.testing.assert_array_equal(make_input(s, "diff")[118:], want["ref"])  # 시범 시간축


def test_diff_with_hand_never_seen_is_zero():
    assert not make_input(sample(side(hidden=range(32)), side()), "diff").any()


@pytest.mark.parametrize("which", HANDS)
def test_pair_is_user_then_ref(which):
    # 사용자와 시범, 왼손과 오른손의 값이 모두 다르다. 안 보이는 프레임도 있어 마스크도 서로 다르다
    s = sample(side(which, dy={"l": 0.1, "r": 0.2}, bend={"l": 0.2}, hidden=range(0, 8)),
               side(which, bend={"l": 0.1, "r": 0.3}, no_shoulder=range(24, 32)), which)
    pair, user, ref = (make_input(s, mode) for mode in ("pair", "user_only", "ref_only"))
    np.testing.assert_array_equal(pair, np.concatenate([user, ref]))
    for x, key in ((pair[:122], "user"), (pair[122:], "ref"), (user, "user"), (ref, "ref")):
        want = s[key]
        for h, k in (("l", 0), ("r", 1)):
            if h not in which:
                assert not x[SHAPE[h]].any() and not x[POSITION[h]].any() and not x[MASKS[h]].any()
                continue
            assert all(want[name][:, k].any() for name in ("hand_shape", "hand_angle", "position", "position_valid"))
            np.testing.assert_allclose(x[SHAPE[h]][:42].T, want["hand_shape"][:, k].reshape(32, 42), atol=1e-6)
            np.testing.assert_allclose(x[SHAPE[h]][42:].T * 180, want["hand_angle"][:, k], atol=1e-3)
            np.testing.assert_allclose(x[POSITION[h]].T, want["position"][:, k], atol=1e-6)
            np.testing.assert_array_equal(x[MASKS[h]], [want["mask"][:, k * 21], want["position_valid"][:, k]])


def test_controls_do_not_see_what_they_should_not():
    ref, low = side(), side(dy=0.2)
    a, b = sample(side(), ref), sample(low, ref)
    for mode in ("ref_only", "mask_only"):
        np.testing.assert_array_equal(make_input(a, mode), make_input(b, mode))
    # user_only는 시범을, mask_only는 시범의 좌표도 보지 않는다
    for mode in ("user_only", "mask_only"):
        np.testing.assert_array_equal(make_input(a, mode), make_input({**a, "ref": low}, mode))


STRAY = {1: [10], 15: range(8, 23)}  # 32프레임 중 반대 손이 잡힌 프레임 (절반 미만이라 판정하지 않는 손)


@pytest.mark.parametrize("mode", INPUTS)
@pytest.mark.parametrize("count", STRAY)
@pytest.mark.parametrize("main_hand,other", [("r", "l"), ("l", "r")])
def test_other_hand_in_one_handed_word_is_ignored(mode, count, main_hand, other):
    raw = preprocess_sequence(frames_of("lr", only={other: STRAY[count]}), W, H)
    assert active_hands(raw) == HANDS[main_hand]
    stray, clean, user = resample_sequence(raw), side(main_hand), side(main_hand, dy=0.1)
    assert stray["mask"][:, HANDS[other][0] * 21].sum() == count
    before = {k: v.copy() for k, v in stray.items()}
    for noisy, want in ((sample(stray, user, main_hand), sample(clean, user, main_hand)),
                        (sample(user, stray, main_hand), sample(user, clean, main_hand)),
                        (sample(stray, stray, main_hand), sample(clean, clean, main_hand))):
        np.testing.assert_array_equal(make_input(noisy, mode), make_input(want, mode))
    assert all(np.array_equal(stray[k], before[k]) for k in stray)  # 표본은 바꾸지 않는다


@pytest.mark.parametrize("count", STRAY)
def test_other_hand_is_ignored_in_dataset_samples(tmp_path, count):
    rows = []
    for signer, split in (("s01", "train"), ("s02", "train"), ("s03", "val")):
        raw = preprocess_sequence(frames_of("lr", only={"l": STRAY[count]}), W, H)
        save_npz(tmp_path / "w01" / f"{signer}_1.npz", raw)
        rows.append(["w01", signer, 1, 32, split])
    with open(tmp_path / "index.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["word_id", "signer_id", "take", "n_frames", "split"], *rows])
    samples, _ = build_dataset(tmp_path, seed=0)
    assert len(samples) == 12
    for s in samples:
        assert s["hands"] == [1] and s["user"]["mask"][:, 0].sum() == s["ref"]["mask"][:, 0].sum() == count
        for mode in ("diff", "user_only", "ref_only"):
            x = make_input(s, mode)
            assert not x[:59].any() and not x[MASKS["l"]].any() and x[MASKS["r"]].all()
