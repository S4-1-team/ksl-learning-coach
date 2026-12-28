import copy
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from judge.baseline_a import judge
from judge.preprocess import FINGER_CHAINS, preprocess_sequence, resample_sequence
from synth import H, W, make_body, make_hand, make_sign  # ml/tests/synth.py (테스트용 가짜 키포인트)

# pytest에서는 ml/tests가 sys.path 앞에 와서 `synth`가 ml/tests/synth.py로 풀린다.
# 그래서 오류 합성 생성기(ml/synth/generate.py)는 파일 경로로 따로 불러온다.
_spec = importlib.util.spec_from_file_location(
    "synth_generate", Path(__file__).resolve().parents[1] / "synth" / "generate.py")
gen = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gen)
generate = gen.generate

SEEDS = range(20)
NO_SHAPE_JUDGE = {"shape": 1e6}  # 수위만 볼 때: 수형 거리가 임계값 근처라 UNCERTAIN이 나는 것을 막는다


def raw(frames):
    return preprocess_sequence(frames, W, H)


def two_hand_sign(n=30):
    """양손 단어: 오른손은 화면 왼쪽, 왼손은 화면 오른쪽에서 함께 위로."""
    frames = []
    for i in range(n):
        t = i / (n - 1)
        r, l = (0.42, 0.5 - 0.1 * t), (0.58, 0.5 - 0.1 * t)
        b = dict(make_body())
        b["r_wrist"], b["l_wrist"] = [*r, -0.2, 0.99], [*l, -0.2, 0.99]
        frames.append({"body": b, "hands": [{"points": make_hand(r), "score": 0.95},
                                            {"points": make_hand(l), "score": 0.9}]})
    return frames


def gappy_sign(n=30):
    """오른손 단어. 10~14 프레임은 손이 안 보이고, 20~24 프레임은 어깨가 안 보인다."""
    frames = make_sign(n=n)
    for i in range(10, 15):
        frames[i]["hands"] = []
    for i in range(20, 25):
        frames[i]["body"] = {**frames[i]["body"], "l_shoulder": [0.625, 0.55, -0.2, 0.1]}
    return frames


SAMPLES = {
    "right": lambda: raw(make_sign(n=30)),
    "left": lambda: raw(make_sign(n=30, hand="l", path=lambda t: (0.6 + 0.05 * t, 0.45 - 0.1 * t))),
    "both_hands": lambda: raw(two_hand_sign()),
    "gappy": lambda: raw(gappy_sign()),
}
CASES = [(s, k) for s in SAMPLES for k in gen.KINDS]


def assert_same(a, b):
    assert a.keys() == b.keys()
    for key in a:
        assert np.array_equal(a[key], b[key], equal_nan=True), key


def visible(r, k):
    return r["mask_raw"][:, k * 21] == 1


# ---------------------------------------------------------------- 입출력


@pytest.mark.parametrize("sample,kind", CASES)
def test_original_unchanged_and_same_layout(sample, kind):
    src = SAMPLES[sample]()
    before = copy.deepcopy(src)
    out, meta = generate(src, np.random.default_rng(0), kind)
    assert_same(src, before)
    assert out.keys() == src.keys()
    for key in src:
        assert out[key].shape == src[key].shape and out[key].dtype == src[key].dtype, key
        assert not np.shares_memory(out[key], src[key]), key
    for key in ("mask_raw", "hand_score_raw", "position_valid_raw"):
        assert np.array_equal(out[key], src[key], equal_nan=True), key
    assert meta["kind"] == kind


def test_keeps_float32_from_saved_file():
    src = {k: (v.astype(np.float32) if v.dtype == np.float64 else v) for k, v in SAMPLES["right"]().items()}
    out, _ = generate(src, np.random.default_rng(1), "both")
    for key in src:
        assert out[key].dtype == src[key].dtype, key


@pytest.mark.parametrize("kind", [*gen.KINDS, None])
def test_same_seed_same_result(kind):
    src = SAMPLES["both_hands"]()
    a, ma = generate(src, np.random.default_rng(7), kind)
    b, mb = generate(src, np.random.default_rng(7), kind)
    assert_same(a, b)
    assert ma == mb
    c, _ = generate(src, np.random.default_rng(8), kind)
    assert not np.array_equal(a["hand_shape_raw"], c["hand_shape_raw"])


def test_rng_must_be_generator():
    with pytest.raises(TypeError):
        generate(SAMPLES["right"](), 0, "shape")


@pytest.mark.parametrize("sample,kind", CASES)
def test_meta_is_json_and_labels(sample, kind):
    _, meta = generate(SAMPLES[sample](), np.random.default_rng(3), kind)
    assert json.loads(json.dumps(meta)) == meta
    assert set(meta) == {"kind", "shape_label", "position_label", "hand", "finger", "shape_op", "direction", "offset"}
    shape_wrong, pos_wrong = kind in ("shape", "both"), kind in ("position", "both")
    assert meta["shape_label"] == ("wrong" if shape_wrong else "correct")
    assert meta["position_label"] == ("wrong" if pos_wrong else "correct")
    assert (meta["hand"] in ("l", "r")) == (shape_wrong or pos_wrong)
    assert (meta["finger"] is not None) == (meta["shape_op"] is not None) == shape_wrong
    assert (meta["direction"] is not None) == (meta["offset"] is not None) == pos_wrong
    if shape_wrong:
        assert type(meta["finger"]) is int and meta["shape_op"] in ("fold", "extend")
    if pos_wrong:
        assert all(type(v) is float for v in meta["offset"])


@pytest.mark.parametrize("sample,kind", CASES)
def test_resample_ok_and_finite(sample, kind):
    out, _ = generate(SAMPLES[sample](), np.random.default_rng(5), kind)
    for key in ("hand_shape_raw", "hand_angle_raw", "position_raw"):
        assert np.isfinite(out[key]).all(), key
    res = resample_sequence(out)
    for key, v in res.items():
        assert np.isfinite(v).all(), key


# ---------------------------------------------------------------- 안 보이는 프레임


@pytest.mark.parametrize("kind", gen.KINDS)
def test_hidden_frames_stay_zero(kind):
    src = SAMPLES["gappy"]()
    for seed in SEEDS:
        out, _ = generate(src, np.random.default_rng(seed), kind)
        hidden = ~visible(src, 1)
        assert hidden[10:15].all()
        assert (out["hand_shape_raw"][hidden, 1] == 0).all()
        assert (out["hand_angle_raw"][hidden, 1] == 0).all()
        # 어깨가 안 보인 프레임: 수위는 0 그대로 (손은 보이므로 수형은 바뀔 수 있음)
        no_pos = ~src["position_valid_raw"][:, 1]
        assert no_pos[20:25].all()
        assert (out["position_raw"][no_pos, 1] == 0).all()
        # 처음부터 없던 왼손도 0 그대로
        for key in ("hand_shape_raw", "hand_angle_raw", "position_raw"):
            assert (out[key][:, 0] == 0).all(), key


def test_no_active_hand_raises():
    src = SAMPLES["right"]()
    src["mask_raw"][:20, 21:42] = 0  # 오른손이 30 프레임 중 10 프레임만 보임
    with pytest.raises(ValueError):
        generate(src, np.random.default_rng(0), "shape")


def test_position_error_needs_shoulders():
    frames = make_sign(n=30)
    for f in frames:
        f["body"] = {**f["body"], "l_shoulder": [0.625, 0.55, -0.2, 0.1]}
    with pytest.raises(ValueError):
        generate(raw(frames), np.random.default_rng(0), "position")


# ---------------------------------------------------------------- 수형 오류


def shift_per_hand(src, out, k):
    valid = src["position_valid_raw"][:, k] & visible(src, k)
    d = out["position_raw"][valid, k] - src["position_raw"][valid, k]
    assert np.allclose(d, d[0])  # 시퀀스 전체에 같은 이동
    return d[0]


@pytest.mark.parametrize("sample", SAMPLES)
@pytest.mark.parametrize("kind", ["normal", "shape"])
def test_shape_error_keeps_position_within_jitter(sample, kind):
    src = SAMPLES[sample]()
    for seed in SEEDS:
        out, _ = generate(src, np.random.default_rng(seed), kind)
        for k in (0, 1):
            if visible(src, k).any():
                assert np.linalg.norm(shift_per_hand(src, out, k)) <= gen.JITTER_SHIFT_MAX + 1e-12


@pytest.mark.parametrize("sample", SAMPLES)
def test_shape_error_changes_one_finger_only(sample):
    src = SAMPLES[sample]()
    for seed in SEEDS:
        out, meta = generate(src, np.random.default_rng(seed), "shape")
        k = gen.HAND_NAMES.index(meta["hand"])
        vis = visible(src, k)
        moved = set(FINGER_CHAINS[meta["finger"]][2:])  # 손목·첫 관절은 그대로
        for i in np.flatnonzero(vis):
            a, b = src["hand_shape_raw"][i, k], out["hand_shape_raw"][i, k]
            # 회전 흔들림을 빼면 고정된 점은 그대로, 바뀐 손가락 끝은 충분히 움직임
            rot = best_rotation(a, b, [p for p in range(21) if p not in moved])
            assert np.allclose(a[[p for p in range(21) if p not in moved]] @ rot.T,
                               b[[p for p in range(21) if p not in moved]], atol=1e-9)
            assert np.allclose(out["hand_angle_raw"][i, k], gen.joint_angles(b))
        tip = FINGER_CHAINS[meta["finger"]][-1]
        rot = best_rotation(src["hand_shape_raw"][vis, k][0], out["hand_shape_raw"][vis, k][0], [0, 5, 9, 13, 17])
        back = out["hand_shape_raw"][vis, k] @ rot  # 흔들림 회전을 되돌림
        assert np.linalg.norm(back[:, tip] - src["hand_shape_raw"][vis, k][:, tip], axis=1).mean() >= gen.MIN_TIP_SHIFT


def best_rotation(a, b, idx):
    """a[idx]를 b[idx]로 보내는 원점 중심 회전 (2D)."""
    a, b = a[idx], b[idx]
    ang = np.arctan2((a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum(), (a * b).sum())
    c, s = np.cos(ang), np.sin(ang)
    return np.array([[c, -s], [s, c]])


def test_fold_and_extend_geometry():
    pts = SAMPLES["right"]()["hand_shape_raw"][:, 1]
    for f, chain in enumerate(FINGER_CHAINS):
        folded = gen.fold_finger(pts, f)
        for i in range(1, 4):
            assert np.allclose(folded[:, chain[i + 1]] - folded[:, chain[i]],
                               gen.FOLD_COS[i - 1] * (pts[:, chain[i + 1]] - pts[:, chain[i]]))
        ext = gen.extend_finger(folded, f)
        unit = pts[:, chain[1]] / np.linalg.norm(pts[:, chain[1]], axis=1, keepdims=True)
        for i in range(1, 4):
            assert np.allclose(ext[:, chain[i + 1]] - ext[:, chain[i]], gen.EXTEND_LENGTHS[i - 1] * unit)
        for out in (folded, ext):
            assert np.array_equal(out[:, chain[:2]], pts[:, chain[:2]])
            others = [p for p in range(21) if p not in chain[2:]]
            assert np.array_equal(out[:, others], pts[:, others])


def test_already_folded_finger_is_not_folded():
    # bend=0.9: 엄지를 뺀 네 손가락이 말려 있어 접어도 손가락 끝이 거의 안 움직인다
    src = raw(make_sign(n=30, bend=0.9))
    picked = set()
    for seed in range(60):
        _, meta = generate(src, np.random.default_rng(seed), "shape")
        picked.add((meta["finger"], meta["shape_op"]))
    assert not any(op == "fold" and f != 0 for f, op in picked)
    assert any(op == "extend" and f != 0 for f, op in picked)


def test_straight_finger_is_not_extended():
    # make_hand의 손가락은 손 크기의 약 2.8배로 실제보다 길어서, 먼저 EXTEND_LENGTHS 길이로 곧게 편 손을 만든다
    src = SAMPLES["right"]()
    vis = visible(src, 1)
    src["hand_shape_raw"][vis, 1] = gen.extend_finger(src["hand_shape_raw"][vis, 1], 1)
    with pytest.raises(ValueError):
        generate(src, np.random.default_rng(0), "shape", finger=1, shape_op="extend")
    _, meta = generate(src, np.random.default_rng(0), "shape", finger=1)
    assert meta["shape_op"] == "fold"


def test_no_effective_change_raises():
    src = SAMPLES["right"]()
    src["hand_shape_raw"][:] = 0  # 모든 점이 손목에 겹친 손: 어떤 변형도 효과가 없음
    with pytest.raises(ValueError):
        generate(src, np.random.default_rng(0), "shape")


def test_both_hand_word_targets_both_hands_over_seeds():
    src = SAMPLES["both_hands"]()
    hands = set()
    for seed in SEEDS:
        out, meta = generate(src, np.random.default_rng(seed), "shape")
        hands.add(meta["hand"])
        other = 1 - gen.HAND_NAMES.index(meta["hand"])
        assert np.allclose(out["hand_angle_raw"][:, other], src["hand_angle_raw"][:, other])  # 회전만
    assert hands == {"l", "r"}


def test_left_hand_word_targets_left_hand():
    _, meta = generate(SAMPLES["left"](), np.random.default_rng(0), "both")
    assert meta["hand"] == "l"


# ---------------------------------------------------------------- 수위 오류


@pytest.mark.parametrize("sample", SAMPLES)
@pytest.mark.parametrize("kind", ["normal", "position"])
def test_position_error_has_no_finger_change(sample, kind):
    src = SAMPLES[sample]()
    for seed in SEEDS:
        out, _ = generate(src, np.random.default_rng(seed), kind)
        assert np.allclose(out["hand_angle_raw"], src["hand_angle_raw"])
        # 회전 흔들림뿐이라 점 사이 거리가 그대로
        a, b = src["hand_shape_raw"], out["hand_shape_raw"]
        da = np.linalg.norm(a[:, :, :, None] - a[:, :, None, :], axis=-1)
        db = np.linalg.norm(b[:, :, :, None] - b[:, :, None, :], axis=-1)
        assert np.allclose(da, db)


@pytest.mark.parametrize("sample", SAMPLES)
@pytest.mark.parametrize("kind", ["position", "both"])
def test_position_offset_range(sample, kind):
    src = SAMPLES[sample]()
    for seed in SEEDS:
        out, meta = generate(src, np.random.default_rng(seed), kind)
        k = gen.HAND_NAMES.index(meta["hand"])
        shift = shift_per_hand(src, out, k)
        assert np.allclose(shift, meta["offset"])
        lo, hi = gen.POSITION_SHIFT
        assert lo - 1e-12 <= np.linalg.norm(shift) <= hi + 1e-12
        if visible(src, 1 - k).any():
            assert np.linalg.norm(shift_per_hand(src, out, 1 - k)) <= gen.JITTER_SHIFT_MAX + 1e-12


@pytest.mark.parametrize("sample", SAMPLES)
@pytest.mark.parametrize("direction", ["up", "down", "left", "right"])
def test_direction_matches_judge(sample, direction):
    src = SAMPLES[sample]()
    for seed in range(5):
        out, meta = generate(src, np.random.default_rng(seed), "position", direction=direction)
        assert meta["direction"] == direction
        r = judge(out, src, NO_SHAPE_JUDGE)
        assert r["hold_reason"] is None
        assert r["position"]["verdict"] == "wrong"
        assert r["position"]["direction"] == direction


def test_random_directions_cover_all_four():
    src = SAMPLES["right"]()
    seen = {generate(src, np.random.default_rng(s), "position")[1]["direction"] for s in range(40)}
    assert seen == {"up", "down", "left", "right"}


@pytest.mark.parametrize("sample", SAMPLES)
@pytest.mark.parametrize("kind", ["shape", "both"])
def test_baseline_a_sees_synthetic_errors(sample, kind):
    src = SAMPLES[sample]()
    for seed in range(5):
        out, meta = generate(src, np.random.default_rng(seed), kind)
        r = judge(out, src)
        assert r["shape"]["verdict"] == meta["shape_label"]
        assert r["position"]["verdict"] == meta["position_label"]
