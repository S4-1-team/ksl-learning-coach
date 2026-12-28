import copy
import json

import numpy as np
import pytest

from judge.baseline_a import judge
from judge.preprocess import FINGER_CHAINS, joint_angles, preprocess_sequence, resample_sequence
from synth import H, W, make_body, make_hand, make_sign  # ml/tests/synth.py (테스트용 가짜 키포인트)
from synthesis.generate import (
    CLOSED_MAX,
    EXTEND_BEND_MAX_DEG,
    EXTEND_LENGTH_JITTER,
    EXTEND_LENGTHS,
    FOLD_ANGLE_JITTER_DEG,
    FOLD_ANGLES_DEG,
    FOLD_DONE_RATIO,
    HAND_NAMES,
    JITTER_SHIFT_MAX,
    KINDS,
    MIN_TIP_SHIFT,
    OPEN_MIN,
    POSITION_SHIFT,
    extend_finger,
    fold_finger,
    generate,
)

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


# ---------------------------------------------------------------- 사람 비율 손
# ml/tests/synth.py의 손은 손가락이 손 크기의 약 2.8배로 실제보다 길다.
# 여기서는 손목~중지 첫 관절 = 1, 손가락 마디 0.45, 0.27, 0.22인 손을 만든다.

BASE_ANGLE = {1: -0.25, 2: 0.0, 3: 0.2, 4: 0.4}  # 첫 관절 방향 (위쪽에서 라디안)
BASE_DIST = {1: 0.95, 2: 1.0, 3: 0.92, 4: 0.85}  # 손목 ~ 첫 관절 (중지 = 손 크기 = 1)
THUMB = [(-0.35, -0.3), (-0.6, -0.5), (-0.75, -0.7), (-0.85, -0.9)]
HUMAN_SEG = (0.45, 0.27, 0.22)
OPEN, FIST, CURL, HALF = "open", "fist", "curl", "half"  # FIST: 이 생성기의 접기 공식, CURL: 끝이 손바닥 쪽으로 말린 손


def human_finger(f, state):
    a = BASE_ANGLE[f]
    u = np.array([np.sin(a), -np.cos(a)])
    n = np.array([-u[1], u[0]])
    b = BASE_DIST[f] * u
    if state == CURL:
        p2 = b + 0.15 * u
        p3 = p2 - 0.2 * u + 0.05 * n
        return [b, p2, p3, p3 - 0.15 * u]
    straight = [b]
    for s in HUMAN_SEG:
        straight.append(straight[-1] + s * u)
    if state == OPEN:
        return straight
    angles = {FIST: FOLD_ANGLES_DEG, HALF: (40.0, 80.0, 120.0)}[state]
    pts = np.zeros((1, 21, 2))
    pts[0, list(FINGER_CHAINS[f][1:])] = straight
    return list(fold_finger(pts, f, angles)[0, list(FINGER_CHAINS[f][1:])])


def human_hand_px(states, wrist=(300.0, 220.0), scale=40.0):
    """states: {손가락(1~4): 상태} → 픽셀 손 21점."""
    pts = np.zeros((21, 2))
    pts[1:5] = THUMB
    for f in range(1, 5):
        pts[list(FINGER_CHAINS[f][1:])] = human_finger(f, states[f])
    return np.array(wrist) + pts * scale


def human_sign(states_at, n=12):
    """states_at(i) → 프레임 i의 손가락 상태. 오른손 한 손, 손은 가만히 있음."""
    frames = []
    for i in range(n):
        px = human_hand_px(states_at(i))
        ratio = px / np.array([W, H])
        b = dict(make_body())
        b["r_wrist"] = [float(ratio[0, 0]), float(ratio[0, 1]), -0.2, 0.99]
        frames.append({"body": b, "hands": [{"points": [[float(x), float(y), 0.0] for x, y in ratio],
                                             "score": 0.95}]})
    return frames


def all_fingers(state):
    return {f: state for f in range(1, 5)}


HUMAN_HANDS = {
    "open": all_fingers(OPEN),
    "fist_formula": all_fingers(FIST),  # 재접기 재현: 이 생성기의 접기 공식으로 만든 주먹
    "fist_curl": all_fingers(CURL),
    "index_only": {1: OPEN, 2: FIST, 3: FIST, 4: FIST},
    "index_middle": {1: OPEN, 2: OPEN, 3: CURL, 4: CURL},
    "pinky_only": {1: FIST, 2: FIST, 3: FIST, 4: OPEN},
}


def human_raw(states):
    return raw(human_sign(lambda i: states))


def openness_of(r, finger, k=1):
    """프레임별 openness (보이는 프레임만). 생성기 구현과 따로 계산한다."""
    pts = r["hand_shape_raw"][visible(r, k), k]
    chain = FINGER_CHAINS[finger]
    return (np.linalg.norm(pts[:, chain[4]] - pts[:, 0], axis=1)
            / np.linalg.norm(pts[:, chain[1]] - pts[:, 0], axis=1))


SAMPLES = {
    "right": lambda: raw(make_sign(n=30)),
    "left": lambda: raw(make_sign(n=30, hand="l", path=lambda t: (0.6 + 0.05 * t, 0.45 - 0.1 * t))),
    "both_hands": lambda: raw(two_hand_sign()),
    "gappy": lambda: raw(gappy_sign()),
    "human": lambda: human_raw(HUMAN_HANDS["index_middle"]),
}
CASES = [(s, k) for s in SAMPLES for k in KINDS]


def assert_same(a, b):
    assert a.keys() == b.keys()
    for key in a:
        assert np.array_equal(a[key], b[key], equal_nan=True), key


def visible(r, k):
    return r["mask_raw"][:, k * 21] == 1


def signed_angle(a, b):
    """a에서 b로 도는 각도 (도, 프레임별)."""
    return np.degrees(np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], (a * b).sum(axis=1)))


def cos_range(center):
    deg = np.linspace(center - FOLD_ANGLE_JITTER_DEG, center + FOLD_ANGLE_JITTER_DEG, 2001)
    c = np.cos(np.radians(deg))
    return c.min() - 1e-9, c.max() + 1e-9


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


@pytest.mark.parametrize("kind", [*KINDS, None])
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


@pytest.mark.parametrize("kind", KINDS)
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
                assert np.linalg.norm(shift_per_hand(src, out, k)) <= JITTER_SHIFT_MAX + 1e-12


def best_rotation(a, b, idx):
    """a[idx]를 b[idx]로 보내는 원점 중심 회전 (2D)."""
    a, b = a[idx], b[idx]
    ang = np.arctan2((a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum(), (a * b).sum())
    c, s = np.cos(ang), np.sin(ang)
    return np.array([[c, -s], [s, c]])


@pytest.mark.parametrize("sample", SAMPLES)
def test_shape_error_changes_one_finger_only(sample):
    src = SAMPLES[sample]()
    for seed in SEEDS:
        out, meta = generate(src, np.random.default_rng(seed), "shape")
        assert meta["finger"] in (1, 2, 3, 4)
        k = HAND_NAMES.index(meta["hand"])
        vis = visible(src, k)
        fixed = [p for p in range(21) if p not in FINGER_CHAINS[meta["finger"]][2:]]  # 손목·첫 관절은 그대로
        for i in np.flatnonzero(vis):
            a, b = src["hand_shape_raw"][i, k], out["hand_shape_raw"][i, k]
            rot = best_rotation(a, b, fixed)  # 회전 흔들림을 빼면 고정된 점은 그대로
            assert np.allclose(a[fixed] @ rot.T, b[fixed], atol=1e-9)
            assert np.allclose(out["hand_angle_raw"][i, k], joint_angles(b))
        tip = FINGER_CHAINS[meta["finger"]][-1]
        rot = best_rotation(src["hand_shape_raw"][vis, k][0], out["hand_shape_raw"][vis, k][0], [0, 5, 9, 13, 17])
        back = out["hand_shape_raw"][vis, k] @ rot  # 흔들림 회전을 되돌림
        assert np.linalg.norm(back[:, tip] - src["hand_shape_raw"][vis, k][:, tip], axis=1).mean() >= MIN_TIP_SHIFT


def test_fold_and_extend_functions():
    pts = human_raw(HUMAN_HANDS["open"])["hand_shape_raw"][:, 1]
    for f in range(1, 5):
        chain = FINGER_CHAINS[f]
        folded = fold_finger(pts, f, (65.0, 155.0, 225.0))
        for i, a in zip(range(1, 4), (65.0, 155.0, 225.0)):
            assert np.allclose(folded[:, chain[i + 1]] - folded[:, chain[i]],
                               np.cos(np.radians(a)) * (pts[:, chain[i + 1]] - pts[:, chain[i]]))
        ext = extend_finger(folded, f)  # 휨 없이: 손목 → 첫 관절 방향으로 곧게
        unit = pts[:, chain[1]] / np.linalg.norm(pts[:, chain[1]], axis=1, keepdims=True)
        for i in range(1, 4):
            assert np.allclose(ext[:, chain[i + 1]] - ext[:, chain[i]], EXTEND_LENGTHS[i - 1] * unit)
        for out in (folded, ext):
            others = [p for p in range(21) if p not in chain[2:]]
            assert np.array_equal(out[:, others], pts[:, others])


def test_fold_geometry_in_jitter_range():
    """접기 표본: 마디마다 cos(각도 ± 10도) 배, 시퀀스 전체에 같은 값."""
    src = human_raw(HUMAN_HANDS["open"])
    for seed in range(50):
        out, meta = generate(src, np.random.default_rng(seed), "shape")
        assert meta["shape_op"] == "fold"
        chain = FINGER_CHAINS[meta["finger"]]
        p = out["hand_shape_raw"][:, 1]
        u = p[:, chain[1]] / np.linalg.norm(p[:, chain[1]], axis=1, keepdims=True)  # 원래 마디가 놓인 방향
        for i in range(1, 4):
            c = ((p[:, chain[i + 1]] - p[:, chain[i]]) * u).sum(axis=1) / HUMAN_SEG[i - 1]
            lo, hi = cos_range(FOLD_ANGLES_DEG[i - 1])
            assert np.allclose(c, c[0]) and lo <= c[0] <= hi


def test_extend_geometry_in_jitter_range():
    """펴기 표본: 마디 길이 ±10%, 마디마다 같은 쪽으로 0~8도 휨, 시퀀스 전체에 같은 값."""
    src = human_raw(HUMAN_HANDS["fist_formula"])
    sides = set()
    for seed in range(50):
        out, meta = generate(src, np.random.default_rng(seed), "shape")
        assert meta["shape_op"] == "extend"
        chain = FINGER_CHAINS[meta["finger"]]
        p = out["hand_shape_raw"][:, 1]
        prev = p[:, chain[1]] - p[:, chain[0]]
        turns = []
        for i in range(1, 4):
            seg = p[:, chain[i + 1]] - p[:, chain[i]]
            length = np.linalg.norm(seg, axis=1) / np.linalg.norm(p[:, 9], axis=1)
            assert np.allclose(length, length[0])
            assert (EXTEND_LENGTHS[i - 1] * (1 - EXTEND_LENGTH_JITTER) - 1e-9 <= length[0]
                    <= EXTEND_LENGTHS[i - 1] * (1 + EXTEND_LENGTH_JITTER) + 1e-9)
            t = signed_angle(prev, seg)
            assert np.allclose(t, t[0])
            turns.append(t[0])
            prev = seg
        turns = np.array(turns)
        assert (np.abs(turns) <= EXTEND_BEND_MAX_DEG + 1e-9).all()
        assert (turns >= -1e-9).all() or (turns <= 1e-9).all()  # 같은 쪽으로 휨
        sides.add(np.sign(turns.sum()))
    assert sides == {-1.0, 1.0}


@pytest.mark.parametrize("name", HUMAN_HANDS)
def test_fold_only_open_extend_only_closed(name):
    states = HUMAN_HANDS[name]
    src = human_raw(states)
    expected = {(f, "fold") for f, s in states.items() if s == OPEN}
    expected |= {(f, "extend") for f, s in states.items() if s in (FIST, CURL)}
    picked = set()
    for seed in range(200):
        out, meta = generate(src, np.random.default_rng(seed), "shape")
        f, op = meta["finger"], meta["shape_op"]
        picked.add((f, op))
        after = openness_of(out, f)
        if op == "fold":
            assert states[f] == OPEN
            assert (after <= CLOSED_MAX).mean() >= FOLD_DONE_RATIO
        else:
            assert states[f] in (FIST, CURL)
            assert (after >= OPEN_MIN).all()
        for g in range(1, 5):
            if g != f:
                assert np.allclose(openness_of(out, g), openness_of(src, g))
    assert picked == expected


def test_human_hand_openness_matches_states():
    """테스트 손 자체가 기준을 만족하는지 (편 손 ≥ OPEN_MIN, 주먹 ≤ CLOSED_MAX, 반쯤 구부림은 사이)."""
    for state, ok in ((OPEN, lambda o: o >= OPEN_MIN), (FIST, lambda o: o <= CLOSED_MAX),
                      (CURL, lambda o: o <= CLOSED_MAX), (HALF, lambda o: (CLOSED_MAX < o) & (o < OPEN_MIN))):
        src = human_raw(all_fingers(state))
        for f in range(1, 5):
            assert ok(openness_of(src, f)).all(), (state, f)


def test_half_open_half_folded_motion_never_reopens():
    # 검지: 앞 6 프레임은 펴고 뒤 6 프레임은 (이 생성기의 공식으로) 접은 동작
    n = 12
    src = raw(human_sign(lambda i: {1: OPEN if i < n // 2 else FIST, 2: FIST, 3: FIST, 4: FIST}, n=n))
    before = openness_of(src, 1)
    ops = set()
    for seed in range(100):
        out, meta = generate(src, np.random.default_rng(seed), "shape", finger=1)
        ops.add(meta["shape_op"])
        after = openness_of(out, 1)
        if meta["shape_op"] == "fold":
            assert (after <= CLOSED_MAX).all()  # 이미 접힌 프레임을 또 접어 다시 펴지는 일이 없음
            assert np.allclose(after[n // 2:], before[n // 2:])  # 접힌 프레임은 그대로
        else:
            assert (after >= OPEN_MIN).all()
    assert ops == {"fold", "extend"}


def test_extend_angles_not_always_straight():
    src = human_raw(HUMAN_HANDS["fist_curl"])
    all_straight = 0
    for seed in range(100):
        out, meta = generate(src, np.random.default_rng(seed), "shape")
        f = meta["finger"]
        ang = out["hand_angle_raw"][:, 1, 3 * f:3 * f + 3]
        assert (ang >= 180 - EXTEND_BEND_MAX_DEG - 1e-6).all()
        all_straight += np.allclose(ang, 180.0, atol=1e-6)
    assert all_straight < 100


def test_half_bent_hand_has_no_candidate():
    src = human_raw(all_fingers(HALF))
    with pytest.raises(ValueError):
        generate(src, np.random.default_rng(0), "shape")


def test_thumb_is_rejected():
    with pytest.raises(ValueError):
        generate(SAMPLES["human"](), np.random.default_rng(0), "shape", finger=0)


def test_fixed_op_without_candidate_raises():
    with pytest.raises(ValueError):
        generate(human_raw(HUMAN_HANDS["open"]), np.random.default_rng(0), "shape", shape_op="extend")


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
        other = 1 - HAND_NAMES.index(meta["hand"])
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
        k = HAND_NAMES.index(meta["hand"])
        shift = shift_per_hand(src, out, k)
        assert np.allclose(shift, meta["offset"])
        lo, hi = POSITION_SHIFT
        assert lo - 1e-12 <= np.linalg.norm(shift) <= hi + 1e-12
        if visible(src, 1 - k).any():
            assert np.linalg.norm(shift_per_hand(src, out, 1 - k)) <= JITTER_SHIFT_MAX + 1e-12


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
