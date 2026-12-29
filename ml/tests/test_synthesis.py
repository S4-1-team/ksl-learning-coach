import copy
import json

import numpy as np
import pytest

from judge.baseline_a import MIN_FRAMES, judge
from judge.preprocess import FINGER_CHAINS, HAND_SIZE_PAIRS, joint_angles, preprocess_sequence, resample_sequence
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
    SLOW_ANGLE_DEG,
    SLOW_LENGTH,
    extend_finger,
    fold_finger,
    generate,
    smooth_curve,
)

import synthesis.generate as gen_module  # noqa: E402 FINGER_NOISE_MAX를 바꿔 넣기 위함

SEEDS = range(20)


@pytest.fixture
def no_finger_noise(monkeypatch):
    """정확한 기하 비교용: 공통 손가락 떨림을 끈다 (난수 소비는 그대로라 같은 시드면 나머지는 같음)."""
    monkeypatch.setattr(gen_module, "FINGER_NOISE_MAX", 0.0)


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
OPEN, CURL = "open", "curl"
FIST = tuple(FOLD_ANGLES_DEG)  # 이 생성기의 접기 공식으로 접은 손가락 (곧은 손가락에 이 각도로 접기)
HALF = (40.0, 80.0, 120.0)  # 반쯤 구부림: openness가 CLOSED_MAX와 OPEN_MIN 사이
SLIGHT = (45.0, 85.0, 125.0)  # CLOSED_MAX 바로 위 (검지 약 1.23): 접기 강도가 약해 접어도 CLOSED_MAX 아래로 안 감
BARELY = (0.0, 75.0, 88.0)  # OPEN_MIN 바로 위 (검지 약 1.56): 접어도 손끝이 조금만 움직임
CLOSED_STATES = (CURL, FIST)
R_WRIST, L_WRIST, SCALE = np.array([300.0, 220.0]), np.array([380.0, 220.0]), 40.0


def finger_unit(f):
    a = BASE_ANGLE[f]
    return np.array([np.sin(a), -np.cos(a)])


def human_finger(f, state):
    """손가락 f의 관절 4개 (첫 관절 ~ 끝). state: OPEN, CURL 또는 곧은 손가락을 접는 각도 3개."""
    u = finger_unit(f)
    n = np.array([-u[1], u[0]])
    b = BASE_DIST[f] * u
    if state == CURL:  # 끝이 손바닥 쪽으로 말린 주먹 (화면 앞뒤로 접혀 마디가 짧게 보임)
        p2 = b + 0.15 * u
        p3 = p2 - 0.2 * u + 0.05 * n
        return np.array([b, p2, p3, p3 - 0.15 * u])
    straight = [b]
    for s in HUMAN_SEG:
        straight.append(straight[-1] + s * u)
    straight = np.array(straight)
    if state == OPEN:
        return straight
    pts = np.zeros((1, 21, 2))
    pts[0, list(FINGER_CHAINS[f][1:])] = straight
    return fold_finger(pts, f, state)[0, list(FINGER_CHAINS[f][1:])]


def hand_points(states):
    """states: {손가락(1~4): 상태} → 정규화 손 21점 (손목 원점, 손 크기 1)."""
    pts = np.zeros((21, 2))
    pts[1:5] = THUMB
    for f in range(1, 5):
        pts[list(FINGER_CHAINS[f][1:])] = human_finger(f, states[f])
    return pts


def frames_from_points(right, left=None, right_hidden=(), left_hidden=(), shoulder_hidden=()):
    """정규화 손 좌표 시퀀스 (n, 21, 2) → API 형식 프레임. 손은 화면에서 손 크기 SCALE 픽셀."""
    frames = []
    for i in range(len(right)):
        b = dict(make_body())
        hands = []
        for pts, wrist, hidden, key in ((right, R_WRIST, right_hidden, "r_wrist"),
                                        (left, L_WRIST, left_hidden, "l_wrist")):
            if pts is None or i in hidden:
                continue
            ratio = (wrist + pts[i] * SCALE) / np.array([W, H])
            b[key] = [float(ratio[0, 0]), float(ratio[0, 1]), -0.2, 0.99]
            hands.append({"points": [[float(x), float(y), 0.0] for x, y in ratio], "score": 0.95})
        if i in shoulder_hidden:
            b["l_shoulder"] = [0.625, 0.55, -0.2, 0.1]
        frames.append({"body": b, "hands": hands})
    return frames


def human_sign(states_at, n=12, left_states_at=None, **kw):
    """states_at(i) → 프레임 i의 오른손 손가락 상태. left_states_at을 주면 양손."""
    right = np.array([hand_points(states_at(i)) for i in range(n)])
    left = None if left_states_at is None else np.array([hand_points(left_states_at(i)) for i in range(n)])
    return frames_from_points(right, left, **kw)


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


def human_raw(states, n=12):
    return raw(human_sign(lambda i: states, n=n))


def two_human_raw(right, left, n=12):
    return raw(human_sign(lambda i: right, n=n, left_states_at=lambda i: left))


def visible(r, k):
    return r["mask_raw"][:, k * 21] == 1


def hand_sizes(pts):
    """프레임별 손 크기 (F, 21, 2) → (F,): HAND_SIZE_PAIRS 길이 중 가장 긴 것. 생성기 구현과 따로 계산한다."""
    return np.max([np.linalg.norm(pts[:, i] - pts[:, j], axis=1) for i, j in HAND_SIZE_PAIRS], axis=0)


def openness_of(r, finger, k=1):
    """프레임별 openness (보이는 프레임만). 생성기 구현과 따로 계산한다."""
    pts = r["hand_shape_raw"][visible(r, k), k]
    chain = FINGER_CHAINS[finger]
    return (np.linalg.norm(pts[:, chain[4]] - pts[:, 0], axis=1)
            / np.linalg.norm(pts[:, chain[1]] - pts[:, 0], axis=1))


def best_rotation(a, b, idx):
    """a[idx]를 b[idx]로 보내는 원점 중심 회전 (2D)."""
    a, b = a[idx], b[idx]
    ang = np.arctan2((a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum(), (a * b).sum())
    c, s = np.cos(ang), np.sin(ang)
    return np.array([[c, -s], [s, c]])


def undo_rotation(a, b, finger):
    """b(공통 회전이 들어간 결과)를 a 기준으로 되돌린다. a, b: (F, 21, 2). 바뀐 손가락 밖의 점으로 회전을 구한다."""
    fixed = [p for p in range(21) if p not in FINGER_CHAINS[finger][2:]]
    return b @ best_rotation(a[0], b[0], fixed)


def raw_tip_shift(src, out, k, finger):
    """재표본화 전, 보이는 프레임의 손가락 끝 평균 이동 (공통 회전을 되돌린 뒤)."""
    vis = visible(src, k)
    a, b = src["hand_shape_raw"][vis, k], out["hand_shape_raw"][vis, k]
    back = undo_rotation(a, b, finger)
    tip = FINGER_CHAINS[finger][-1]
    return float((np.linalg.norm(back[:, tip] - a[:, tip], axis=1) / hand_sizes(a)).mean())


def resampled_tip_shift(src, out, k, finger):
    """재표본화 뒤, 보이는 프레임의 손가락 끝 평균 이동 (공통 회전을 되돌린 뒤)."""
    ra, rb = resample_sequence(src), resample_sequence(out)
    ok = ra["mask"][:, k * 21] == 1
    a, b = ra["hand_shape"][ok, k], rb["hand_shape"][ok, k]
    back = undo_rotation(a, b, finger)
    tip = FINGER_CHAINS[finger][-1]
    return float((np.linalg.norm(back[:, tip] - a[:, tip], axis=1) / hand_sizes(a)).mean())


def finger_changed(src, out, k):
    """k번 손에서 openness가 바뀐 손가락 목록."""
    if not visible(src, k).any():
        return []
    return [f for f in range(1, 5) if not np.allclose(openness_of(out, f, k), openness_of(src, f, k), atol=1e-6)]


SAMPLES = {
    "right": lambda: raw(make_sign(n=30)),
    "left": lambda: raw(make_sign(n=30, hand="l", path=lambda t: (0.6 + 0.05 * t, 0.45 - 0.1 * t))),
    "both_hands": lambda: raw(two_hand_sign()),
    "gappy": lambda: raw(gappy_sign()),
    "human": lambda: human_raw(HUMAN_HANDS["index_middle"]),
    "human_two": lambda: two_human_raw(HUMAN_HANDS["index_middle"], HUMAN_HANDS["open"]),
}
CASES = [(s, k) for s in SAMPLES for k in KINDS]


def assert_same(a, b):
    assert a.keys() == b.keys()
    for key in a:
        assert np.array_equal(a[key], b[key], equal_nan=True), key


def signed_angle(a, b):
    """a에서 b로 도는 각도 (도, 프레임별)."""
    return np.degrees(np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], (a * b).sum(axis=1)))


def cos_range(center, half):
    deg = np.linspace(center - half, center + half, 4001)
    c = np.cos(np.radians(deg))
    return c.min() - 1e-9, c.max() + 1e-9


def shift_per_hand(src, out, k):
    valid = src["position_valid_raw"][:, k] & visible(src, k)
    d = out["position_raw"][valid, k] - src["position_raw"][valid, k]
    assert np.allclose(d, d[0])  # 시퀀스 전체에 같은 이동
    return d[0]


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


@pytest.mark.usefixtures("no_finger_noise")
@pytest.mark.parametrize("kind", ["shape", "both"])
def test_float32_input_is_finite_and_really_changed(kind):
    src64 = human_raw(HUMAN_HANDS["open"])
    src = {k: (v.astype(np.float32) if v.dtype == np.float64 else v) for k, v in src64.items()}
    for seed in range(5):
        out, meta = generate(src, np.random.default_rng(seed), kind)
        for key in src:
            assert out[key].dtype == src[key].dtype, key
        for key in ("hand_shape_raw", "hand_angle_raw", "position_raw"):
            assert np.isfinite(out[key]).all(), key
        f = meta["finger"]
        assert (openness_of(out, f) <= CLOSED_MAX).mean() >= FOLD_DONE_RATIO  # 편 손이라 접기만 가능
        assert resampled_tip_shift(src64, out, 1, f) >= MIN_TIP_SHIFT
        vis = visible(src, 1)
        assert not np.allclose(out["hand_angle_raw"][vis, 1, 3 * f:3 * f + 3],
                               src["hand_angle_raw"][vis, 1, 3 * f:3 * f + 3], atol=1.0)


@pytest.mark.parametrize("kind", [*KINDS, None])
def test_same_seed_same_result(kind):
    src = SAMPLES["human_two"]()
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


# ---------------------------------------------------------------- 입력 조건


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


@pytest.mark.parametrize("kind", KINDS)
def test_shoulders_seen_only_in_frame_14_raises(kind):
    # 코덱스가 찾은 입력: 어깨가 14번 프레임에만 보이는 동작 (수위를 판정할 수 없는데 correct가 붙음)
    n = 30
    src = raw(human_sign(lambda i: HUMAN_HANDS["open"], n=n, shoulder_hidden=set(range(n)) - {14}))
    with pytest.raises(ValueError):
        generate(src, np.random.default_rng(0), kind)


@pytest.mark.parametrize("kind", KINDS)
def test_too_few_raw_position_frames_raises(kind):
    n = 30  # 어깨가 MIN_FRAMES - 1 프레임만 보이지만, 재표본화 뒤 구간은 충분히 김 (처음과 끝)
    seen = set(range(MIN_FRAMES - 2)) | {n - 1}
    src = raw(human_sign(lambda i: HUMAN_HANDS["open"], n=n, shoulder_hidden=set(range(n)) - seen))
    assert resample_sequence(src)["position_valid"][:, 1].sum() >= 16
    with pytest.raises(ValueError):
        generate(src, np.random.default_rng(0), kind)


@pytest.mark.parametrize("kind", KINDS)
def test_too_few_resampled_position_frames_raises(kind):
    n = 30  # 어깨가 앞 12 프레임만 보임: 재표본화 전에는 MIN_FRAMES 이상, 뒤에는 16 프레임 미만
    src = raw(human_sign(lambda i: HUMAN_HANDS["open"], n=n, shoulder_hidden=set(range(12, n))))
    assert src["position_valid_raw"][:, 1].sum() >= MIN_FRAMES
    assert resample_sequence(src)["position_valid"][:, 1].sum() < 16
    with pytest.raises(ValueError):
        generate(src, np.random.default_rng(0), kind)


@pytest.mark.parametrize("kind", KINDS)
def test_low_shoulder_visible_ratio_raises(kind):
    # 어깨가 30 프레임 중 10 프레임만 보임 (3 프레임마다): MIN_FRAMES와 재표본화 뒤 조건은 통과하지만
    # 기준선 A라면 BODY_NOT_VISIBLE로 보류하는 입력
    n = 30
    src = raw(human_sign(lambda i: HUMAN_HANDS["open"], n=n, shoulder_hidden={i for i in range(n) if i % 3}))
    assert src["position_valid_raw"][:, 1].sum() == 10 >= MIN_FRAMES
    assert resample_sequence(src)["position_valid"][:, 1].sum() >= 16
    with pytest.raises(ValueError, match="VISIBLE_RATIO_MIN"):
        generate(src, np.random.default_rng(0), kind)


@pytest.mark.parametrize("kind", KINDS)
def test_one_unjudgeable_active_hand_raises(kind):
    n = 30  # 왼손이 앞 15 프레임만 보임: 판정 대상(active)이지만 재표본화 뒤 수위 프레임이 모자람
    src = raw(human_sign(lambda i: HUMAN_HANDS["open"], n=n, left_states_at=lambda i: HUMAN_HANDS["open"],
                         left_hidden=set(range(15, n))))
    with pytest.raises(ValueError):
        generate(src, np.random.default_rng(0), kind)


@pytest.mark.parametrize("key,where", [("hand_shape_raw", (3, 1, 8, 0)), ("hand_angle_raw", (3, 1, 4)),
                                       ("position_raw", (3, 1, 0))])
@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_non_finite_input_raises(key, where, bad):
    src = SAMPLES["human"]()
    src[key][where] = bad
    with pytest.raises(ValueError):
        generate(src, np.random.default_rng(0), "normal")


def test_nan_hand_score_is_allowed():
    src = SAMPLES["human"]()
    src["hand_score_raw"][:5, 1] = np.nan
    generate(src, np.random.default_rng(0), "both")


def test_non_finite_in_hidden_frames_is_ignored():
    src = SAMPLES["gappy"]()
    src["hand_shape_raw"][12, 1] = np.nan  # 손이 안 보이는 프레임
    src["position_raw"][22, 1] = np.inf  # 어깨가 안 보이는 프레임
    generate(src, np.random.default_rng(0), "both")


# ---------------------------------------------------------------- 공통 흔들림


@pytest.mark.parametrize("sample", SAMPLES)
@pytest.mark.parametrize("kind", ["normal", "shape"])
def test_shape_error_keeps_position_within_jitter(sample, kind):
    src = SAMPLES[sample]()
    for seed in SEEDS:
        out, _ = generate(src, np.random.default_rng(seed), kind)
        for k in (0, 1):
            if visible(src, k).any():
                assert np.linalg.norm(shift_per_hand(src, out, k)) <= JITTER_SHIFT_MAX + 1e-12


def test_normal_also_has_position_jitter():
    src = SAMPLES["human"]()
    sizes = [np.linalg.norm(shift_per_hand(src, generate(src, np.random.default_rng(s), "normal")[0], 1))
             for s in range(40)]
    assert min(sizes) > 0
    assert max(sizes) > JITTER_SHIFT_MAX / 2


@pytest.mark.parametrize("kind", ["normal", "shape"])
def test_two_hand_relative_position_kept(kind):
    src = SAMPLES["human_two"]()
    both = position_ok = src["position_valid_raw"].all(axis=1) & visible(src, 0) & visible(src, 1)
    assert position_ok.sum() >= MIN_FRAMES
    rel = src["position_raw"][both, 1] - src["position_raw"][both, 0]
    for seed in SEEDS:
        out, _ = generate(src, np.random.default_rng(seed), kind)
        assert np.allclose(out["position_raw"][both, 1] - out["position_raw"][both, 0], rel)


# ---------------------------------------------------------------- 수형 오류: 기하


@pytest.mark.usefixtures("no_finger_noise")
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
        assert raw_tip_shift(src, out, k, meta["finger"]) >= MIN_TIP_SHIFT
        assert resampled_tip_shift(src, out, k, meta["finger"]) >= MIN_TIP_SHIFT


def test_fold_and_extend_functions():
    pts = human_raw(HUMAN_HANDS["open"])["hand_shape_raw"][:, 1]
    angles = (65.0, 155.0, 225.0)
    for f in range(1, 5):
        chain = FINGER_CHAINS[f]
        others = [p for p in range(21) if p not in chain[2:]]
        assert np.allclose(fold_finger(pts, f, angles, 0.0), pts)  # 강도 0이면 그대로
        for w in (1.0, 0.4):
            folded = fold_finger(pts, f, angles, w)
            for i, a in zip(range(1, 4), angles):
                assert np.allclose(folded[:, chain[i + 1]] - folded[:, chain[i]],
                                   (1 + w * (np.cos(np.radians(a)) - 1)) * (pts[:, chain[i + 1]] - pts[:, chain[i]]))
            assert np.array_equal(folded[:, others], pts[:, others])
        folded = fold_finger(pts, f, angles)
        ext = extend_finger(folded, f)  # 휨 없이: 손목 → 첫 관절 방향으로 곧게
        unit = pts[:, chain[1]] / np.linalg.norm(pts[:, chain[1]], axis=1, keepdims=True)
        for i in range(1, 4):
            assert np.allclose(ext[:, chain[i + 1]] - ext[:, chain[i]], EXTEND_LENGTHS[i - 1] * unit)
        bent = extend_finger(folded, f, EXTEND_LENGTHS, (5.0, -2.0, 3.0))
        prev = bent[:, chain[1]]
        for i, t in zip(range(1, 4), (5.0, -2.0, 3.0)):
            seg = bent[:, chain[i + 1]] - bent[:, chain[i]]
            assert np.allclose(signed_angle(prev, seg), t)
            prev = seg
        assert np.array_equal(ext[:, others], pts[:, others])


def test_smooth_curve_is_piecewise_linear_through_four_points():
    frames = np.arange(31)
    c = smooth_curve(np.random.default_rng(0), 3.0, frames)
    assert np.abs(c).max() <= 3.0
    knots = c[[0, 10, 20, 30]]
    assert np.allclose(c, np.interp(frames, [0, 10, 20, 30], knots))
    assert np.ptp(c) > 0


@pytest.mark.usefixtures("no_finger_noise")
def test_fold_geometry_in_jitter_range():
    """접기 표본: 마디마다 cos(표본 각도 ± 10도 + 느린 변화 ± 3도) 배."""
    src = human_raw(HUMAN_HANDS["open"], n=20)
    for seed in range(40):
        out, meta = generate(src, np.random.default_rng(seed), "shape")
        assert meta["shape_op"] == "fold"
        chain = FINGER_CHAINS[meta["finger"]]
        p = out["hand_shape_raw"][:, 1]
        u = p[:, chain[1]] / np.linalg.norm(p[:, chain[1]], axis=1, keepdims=True)  # 원래 마디가 놓인 방향
        for i in range(1, 4):
            c = ((p[:, chain[i + 1]] - p[:, chain[i]]) * u).sum(axis=1) / HUMAN_SEG[i - 1]
            lo, hi = cos_range(FOLD_ANGLES_DEG[i - 1], FOLD_ANGLE_JITTER_DEG + SLOW_ANGLE_DEG)
            assert ((lo <= c) & (c <= hi)).all()
            assert np.ptp(c) > 0  # 느린 변화


@pytest.mark.usefixtures("no_finger_noise")
def test_fold_angles_are_random_per_sample():
    """표본별 각도가 ±10도로 퍼져야 한다. 느린 변화(±3도)만으로는 평균이 6도 넘게 퍼질 수 없다."""
    src = human_raw(HUMAN_HANDS["open"], n=20)
    means = []
    for seed in range(60):
        out, meta = generate(src, np.random.default_rng(seed), "shape")
        chain = FINGER_CHAINS[meta["finger"]]
        p = out["hand_shape_raw"][:, 1]
        u = p[:, chain[1]] / np.linalg.norm(p[:, chain[1]], axis=1, keepdims=True)
        row = []
        for i in range(1, 4):
            c = ((p[:, chain[i + 1]] - p[:, chain[i]]) * u).sum(axis=1) / HUMAN_SEG[i - 1]
            row.append(np.degrees(np.arccos(np.clip(c, -1, 1))).mean())
        means.append(row)
    assert (np.ptp(np.array(means), axis=0) > 2 * SLOW_ANGLE_DEG + 4).all()


@pytest.mark.usefixtures("no_finger_noise")
def test_extend_geometry_in_jitter_range():
    """펴기 표본: 마디 길이 (±10%)·(1 ± 0.04), 휨 = 같은 쪽 0~8도 + 느린 변화 ±3도."""
    src = human_raw(HUMAN_HANDS["fist_formula"], n=20)
    sides = set()
    for seed in range(40):
        out, meta = generate(src, np.random.default_rng(seed), "shape")
        assert meta["shape_op"] == "extend"
        chain = FINGER_CHAINS[meta["finger"]]
        p = out["hand_shape_raw"][:, 1]
        prev = p[:, chain[1]] - p[:, chain[0]]
        turns = []
        for i in range(1, 4):
            seg = p[:, chain[i + 1]] - p[:, chain[i]]
            length = np.linalg.norm(seg, axis=1) / hand_sizes(p)
            lo = EXTEND_LENGTHS[i - 1] * (1 - EXTEND_LENGTH_JITTER) * (1 - SLOW_LENGTH) - 1e-9
            hi = EXTEND_LENGTHS[i - 1] * (1 + EXTEND_LENGTH_JITTER) * (1 + SLOW_LENGTH) + 1e-9
            assert ((lo <= length) & (length <= hi)).all()
            assert np.ptp(length) > 0  # 느린 변화
            turns.append(signed_angle(prev, seg))
            prev = seg
        turns = np.array(turns)  # (3, F)
        side = np.sign(turns.mean())
        assert ((side * turns >= -SLOW_ANGLE_DEG - 1e-9) & (side * turns <= EXTEND_BEND_MAX_DEG + SLOW_ANGLE_DEG + 1e-9)).all()
        assert (np.ptp(turns, axis=1) > 0).all()
        sides.add(side)
    assert sides == {-1.0, 1.0}


@pytest.mark.usefixtures("no_finger_noise")
def test_extend_angles_not_always_straight():
    src = human_raw(HUMAN_HANDS["fist_curl"])
    all_straight = 0
    for seed in range(100):
        out, meta = generate(src, np.random.default_rng(seed), "shape")
        f = meta["finger"]
        ang = out["hand_angle_raw"][:, 1, 3 * f:3 * f + 3]
        assert (ang >= 180 - EXTEND_BEND_MAX_DEG - SLOW_ANGLE_DEG - 1e-6).all()
        all_straight += np.allclose(ang, 180.0, atol=1e-6)
    assert all_straight == 0


# ---------------------------------------------------------------- 수형 오류: 후보와 완료 조건


@pytest.mark.usefixtures("no_finger_noise")
@pytest.mark.parametrize("name", HUMAN_HANDS)
def test_fold_only_open_extend_only_closed(name):
    states = HUMAN_HANDS[name]
    src = human_raw(states)
    expected = {(f, "fold") for f, s in states.items() if s == OPEN}
    expected |= {(f, "extend") for f, s in states.items() if s in CLOSED_STATES}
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
            assert states[f] in CLOSED_STATES
            assert (after >= OPEN_MIN).all()
        for g in range(1, 5):
            if g != f:
                assert np.allclose(openness_of(out, g), openness_of(src, g))
    assert picked == expected


def test_human_hand_openness_matches_states():
    """테스트 손 자체가 기준을 만족하는지."""
    for state, ok in ((OPEN, lambda o: o >= OPEN_MIN), (FIST, lambda o: o <= CLOSED_MAX),
                      (CURL, lambda o: o <= CLOSED_MAX), (HALF, lambda o: (CLOSED_MAX < o) & (o < OPEN_MIN))):
        src = human_raw(all_fingers(state))
        for f in range(1, 5):
            assert ok(openness_of(src, f)).all(), (state, f)
    assert (CLOSED_MAX < openness_of(human_raw(all_fingers(SLIGHT)), 1)).all()
    assert (openness_of(human_raw(all_fingers(SLIGHT)), 1) < 1.25).all()
    assert (OPEN_MIN <= openness_of(human_raw(all_fingers(BARELY)), 1)).all()
    assert (openness_of(human_raw(all_fingers(BARELY)), 1) < 1.6).all()


@pytest.mark.usefixtures("no_finger_noise")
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


@pytest.mark.parametrize("op,n_open", [("fold", 9), ("extend", 10)])
def test_candidate_ratio_required(op, n_open):
    # 19 프레임 중 fold는 편 프레임 9개(절반 미만), extend는 접힌 프레임 9개(절반 미만)라 후보가 아님.
    # 후보 비율만 없으면 완료 조건과 손끝 이동은 모두 통과하는 입력이다.
    n = 19
    src = raw(human_sign(lambda i: {1: OPEN if i < n_open else FIST, 2: FIST, 3: FIST, 4: FIST}, n=n))
    for seed in range(10):
        with pytest.raises(ValueError):
            generate(src, np.random.default_rng(seed), "shape", finger=1, shape_op=op)


def test_fold_done_ratio_required():
    # 검지: 앞 절반은 펴고, 뒤 절반은 CLOSED_MAX 바로 위(SLIGHT). 뒤 절반은 접기 강도가 약해
    # 접어도 CLOSED_MAX 아래로 안 가므로 완료 비율(90%)을 못 맞춘다. 후보 비율·손끝 이동은 통과한다.
    n = 12
    src = raw(human_sign(lambda i: {1: OPEN if i < n // 2 else SLIGHT, 2: FIST, 3: FIST, 4: FIST}, n=n))
    for seed in range(10):
        with pytest.raises(ValueError):
            generate(src, np.random.default_rng(seed), "shape", finger=1, shape_op="fold")


@pytest.mark.usefixtures("no_finger_noise")
def test_min_raw_tip_shift_required(monkeypatch):
    # 검지가 0~19 프레임은 OPEN_MIN 바로 위(BARELY, 접어도 손끝이 조금 움직임), 20~38은 안 보이고,
    # 39 프레임만 쫙 편 동작. 재표본화하면 39 프레임의 큰 이동이 뒤쪽 절반에 퍼지지만,
    # 재표본화 전 보이는 프레임 평균은 MIN_TIP_SHIFT 근처라 시드에 따라 모자란다.
    # 다시 뽑으면 대부분 성공하므로, 한 번만 시도하게 해서 미달인 시도가 걸러지는지 본다.
    monkeypatch.setattr(gen_module, "MAX_SHAPE_DRAWS", 1)
    n = 40
    right = np.array([hand_points({1: BARELY if i < 20 else OPEN, 2: FIST, 3: FIST, 4: FIST}) for i in range(n)])
    src = raw(frames_from_points(right, right_hidden=set(range(20, 39))))
    rejected = 0
    for seed in range(30):
        try:
            out, _ = generate(src, np.random.default_rng(seed), "shape", finger=1, shape_op="fold")
        except ValueError:
            rejected += 1
            continue
        assert raw_tip_shift(src, out, 1, 1) >= MIN_TIP_SHIFT
    assert rejected > 0


@pytest.mark.usefixtures("no_finger_noise")
def test_every_third_frame_folded_94_frames():
    # 코덱스가 찾은 입력: 94 프레임 중 3 프레임마다 검지가 접힘. 재표본화 32 프레임이 정확히 그 접힌 프레임만 고른다.
    n = 94
    src = raw(human_sign(lambda i: {1: FIST if i % 3 == 0 else OPEN, 2: FIST, 3: FIST, 4: FIST}, n=n))
    for seed in range(10):
        try:
            out, meta = generate(src, np.random.default_rng(seed), "shape", finger=1)
        except ValueError:
            continue
        assert resampled_tip_shift(src, out, 1, meta["finger"]) >= MIN_TIP_SHIFT


@pytest.mark.usefixtures("no_finger_noise")
def test_every_third_frame_folded_94_frames_any_finger():
    n = 94
    src = raw(human_sign(lambda i: {1: FIST if i % 3 == 0 else OPEN, 2: FIST, 3: FIST, 4: FIST}, n=n))
    for seed in range(10):
        out, meta = generate(src, np.random.default_rng(seed), "shape")
        assert resampled_tip_shift(src, out, 1, meta["finger"]) >= MIN_TIP_SHIFT


@pytest.mark.usefixtures("no_finger_noise")
@pytest.mark.parametrize("op", ["fold", "extend"])
def test_original_jitter_is_kept_on_changed_finger(op):
    # 검지 관절 3개에 5 프레임마다 작은 튐을 넣는다. 중앙값 필터가 튐을 base에서 지우므로
    # 변형한 손가락에는 같은 튐이 그대로(공통 회전만 더해져) 다시 더해져야 한다.
    n = 30
    state = OPEN if op == "fold" else FIST
    pts = np.repeat(hand_points({1: state, 2: FIST, 3: FIST, 4: FIST})[None], n, axis=0)
    spike_frames = np.arange(2, n, 5)
    spike = np.random.default_rng(0).uniform(-0.05, 0.05, (len(spike_frames), 3, 2))
    spiky = pts.copy()
    spiky[spike_frames[:, None], list(FINGER_CHAINS[1][2:])] += spike
    clean_src, spiky_src = raw(frames_from_points(pts)), raw(frames_from_points(spiky))
    for seed in range(5):
        clean, _ = generate(clean_src, np.random.default_rng(seed), "shape", finger=1, shape_op=op)
        out, _ = generate(spiky_src, np.random.default_rng(seed), "shape", finger=1, shape_op=op)
        rot = best_rotation(clean_src["hand_shape_raw"][0, 1], clean["hand_shape_raw"][0, 1], [0, 5, 9, 13, 17])
        diff = (out["hand_shape_raw"][:, 1] - clean["hand_shape_raw"][:, 1]) @ rot  # 공통 회전을 되돌림
        expected = np.zeros_like(diff)
        # 전처리가 픽셀을 거쳐 손 크기로 나누므로 튐도 같은 비율로 바뀐다 (손 크기 = 1이라 그대로)
        expected[spike_frames[:, None], list(FINGER_CHAINS[1][2:])] = (
            spiky_src["hand_shape_raw"][spike_frames][:, 1, list(FINGER_CHAINS[1][2:])]
            - clean_src["hand_shape_raw"][spike_frames][:, 1, list(FINGER_CHAINS[1][2:])])
        assert np.allclose(diff, expected, atol=1e-9)


@pytest.mark.usefixtures("no_finger_noise")
def test_median_does_not_mix_across_hidden_gap():
    # 검지가 천천히 조금씩 굽는 편 손 (0~9 프레임), 10~12 프레임은 가려짐, 13 프레임부터 다시 보임.
    # 가려진 구간 바로 뒤 13·14 프레임만 다른 두 입력에서, 앞 구간(0~9)의 결과는 같아야 한다.
    n = 30

    def seq(after_gap_tau=None):
        def states(i):
            tau = after_gap_tau if (after_gap_tau is not None and i in (13, 14)) else i / (n - 1)
            return {1: (10.0 * tau, 15.0 * tau, 15.0 * tau), 2: FIST, 3: FIST, 4: FIST}
        return raw(human_sign(states, n=n, right_hidden=set(range(10, 13))))

    a, b = seq(), seq(0.0)  # a: 13·14 프레임도 흐름대로, b: 13·14 프레임만 처음 모양 (앞 구간 값들의 반대쪽)
    assert not np.allclose(a["hand_shape_raw"][13:15], b["hand_shape_raw"][13:15])
    assert np.array_equal(a["hand_shape_raw"][:10], b["hand_shape_raw"][:10])
    for seed in range(10):
        oa, ma = generate(a, np.random.default_rng(seed), "shape", finger=1, shape_op="fold")
        ob, mb = generate(b, np.random.default_rng(seed), "shape", finger=1, shape_op="fold")
        assert np.allclose(oa["hand_shape_raw"][:10], ob["hand_shape_raw"][:10])


def rotated_hold_sign(hidden=()):
    """손 모양은 그대로(검지 말림, 나머지 주먹), 8~21 프레임만 손 전체를 12도 돌린 32 프레임 동작."""
    pts = np.repeat(hand_points({1: CURL, 2: FIST, 3: FIST, 4: FIST})[None], 32, axis=0)
    c, s = np.cos(np.radians(12.0)), np.sin(np.radians(12.0))
    pts[8:22] = pts[8:22] @ np.array([[c, -s], [s, c]]).T
    return raw(frames_from_points(pts, right_hidden=hidden))


def index_direction_range(r):
    """보이는 프레임에서 손바닥(손목 → 중지 첫 관절) 대비 검지(첫 관절 → 끝) 방향의 변화 범위 (도)."""
    p = r["hand_shape_raw"][visible(r, 1), 1]
    chain = FINGER_CHAINS[1]
    d, palm = p[:, chain[4]] - p[:, chain[1]], p[:, 9] - p[:, 0]
    a = np.degrees(np.arctan2(d[:, 1], d[:, 0]) - np.arctan2(palm[:, 1], palm[:, 0]))
    a = (a + 180) % 360 - 180
    return a.max() - a.min()


@pytest.mark.usefixtures("no_finger_noise")
def test_hidden_rotation_does_not_bend_extended_finger():
    # 10~21 프레임을 가리면 돌린 프레임은 8·9만 남는다. 펴기 뒤 손바닥 대비 검지 방향이
    # 가림이 없을 때보다 2도 넘게 더 흔들리면 안 된다.
    full, hidden = rotated_hold_sign(), rotated_hold_sign(hidden=set(range(10, 22)))
    for seed in range(30):
        a, _ = generate(full, np.random.default_rng(seed), "shape", finger=1, shape_op="extend")
        b, _ = generate(hidden, np.random.default_rng(seed), "shape", finger=1, shape_op="extend")
        assert index_direction_range(b) <= index_direction_range(a) + 2.0, seed


def slow_index_fold(n):
    """검지가 처음 37.5%는 편 채로 있다가 나머지 구간에 걸쳐 천천히 접힘 (접는 각도를 0 → 공식 각도로)."""
    def states(i):
        tau = float(np.clip(1.6 * i / (n - 1) - 0.6, 0.0, 1.0))
        return {1: tuple(tau * np.array(FOLD_ANGLES_DEG)), 2: FIST, 3: FIST, 4: FIST}
    return raw(human_sign(states, n=n))


MAX_JUMP_RATIO = 2.5


@pytest.mark.usefixtures("no_finger_noise")
@pytest.mark.parametrize("n,seeds", [(32, 30), (60, 30), (300, 30)])
def test_slow_fold_has_no_jump(n, seeds):
    # 기준이 2배가 아니라 2.5배인 이유: 접기 강도 w를 openness로 잇는 새 방식은 느린 동작에서도
    # 약 2배에서 멈춘다 (w가 0 → 1로 바뀌는 openness 1.2~1.35 구간에서 손끝이 조금 빨라짐).
    # 프레임을 골라 접는 예전 방식은 300 프레임에서 최대 8배를 넘으므로 2.5배로도 충분히 구별된다.
    src = slow_index_fold(n)
    tip = FINGER_CHAINS[1][-1]
    step0 = np.linalg.norm(np.diff(src["hand_shape_raw"][:, 1, tip], axis=0), axis=1).max()
    for seed in range(seeds):
        out, _ = generate(src, np.random.default_rng(seed), "shape", finger=1)
        step = np.linalg.norm(np.diff(out["hand_shape_raw"][:, 1, tip], axis=0), axis=1).max()
        assert step <= MAX_JUMP_RATIO * step0, (seed, step / step0)


def assert_final_shape_ok(src, out, k, finger, op):
    """떨림과 회전이 들어간 최종 결과가 재표본화 전·후 모두 기준을 만족하는지 (생성기 구현과 따로 계산)."""
    ra, rb = resample_sequence(src), resample_sequence(out)
    vis, ok = visible(src, k), ra["mask"][:, k * 21] == 1
    chain = FINGER_CHAINS[finger]
    for a, b in ((src["hand_shape_raw"][vis, k], out["hand_shape_raw"][vis, k]),
                 (ra["hand_shape"][ok, k], rb["hand_shape"][ok, k])):
        o = np.linalg.norm(b[:, chain[4]], axis=1) / np.linalg.norm(b[:, chain[1]], axis=1)
        assert (o <= CLOSED_MAX).mean() >= FOLD_DONE_RATIO if op == "fold" else (o >= OPEN_MIN).all()
        size = hand_sizes(a)
        assert (np.linalg.norm(b[:, chain[4]] - a[:, chain[4]], axis=1) / size).mean() >= MIN_TIP_SHIFT
        # 떨림이 없는 점(손목·첫 관절)으로 공통 회전을 구해 되돌려도 이동이 충분해야 한다
        back = b @ best_rotation(a[0], b[0], [0, 5, 9, 13, 17])
        assert (np.linalg.norm(back[:, chain[4]] - a[:, chain[4]], axis=1) / size).mean() >= MIN_TIP_SHIFT


def test_final_tip_shift_checked_after_noise_and_rotation():
    # seed 10: 변형 직후에는 MIN_TIP_SHIFT를 넘지만 공통 떨림·회전을 넣으면 0.488로 떨어지던 입력
    src = human_raw({1: BARELY, 2: FIST, 3: FIST, 4: FIST}, n=12)
    made = 0
    for seed in (10, *range(100)):
        try:
            out, _ = generate(src, np.random.default_rng(seed), kind="shape", finger=1, shape_op="fold")
        except ValueError:
            continue
        made += 1
        assert_final_shape_ok(src, out, 1, 1, "fold")
    assert made > 0  # 모두 거절되어 검사 없이 통과하는 일을 막는다


def test_redraws_when_an_attempt_has_no_candidate():
    # seed 10: 첫 시도는 최종 검사에서, 다음 시도는 후보 검사에서 떨어진다. 그래도 계속 뽑아 표본을 만들어야 한다
    src = human_raw({1: BARELY, 2: FIST, 3: FIST, 4: FIST}, n=12)
    out, meta = generate(src, np.random.default_rng(10), kind="shape", finger=1, shape_op="fold")
    assert (meta["hand"], meta["finger"], meta["shape_op"]) == ("r", 1, "fold")
    assert_final_shape_ok(src, out, 1, 1, "fold")


@pytest.mark.parametrize("name", ["open", "fist_curl"])
def test_final_shape_state_checked_with_large_noise(name, monkeypatch):
    # 떨림을 크게 키우면 변형 직후에는 맞던 접힘/펴짐이 최종 결과에서 깨질 수 있다: 미달 표본은 반환되지 않아야 한다
    monkeypatch.setattr(gen_module, "FINGER_NOISE_MAX", 0.4)
    src = human_raw(HUMAN_HANDS[name])
    made = 0
    for seed in range(30):
        try:
            out, meta = generate(src, np.random.default_rng(seed), "shape")
        except ValueError:
            continue
        made += 1
        assert_final_shape_ok(src, out, 1, meta["finger"], meta["shape_op"])
    assert made > 0


def test_final_failure_is_redrawn_then_raises(monkeypatch):
    src = human_raw(HUMAN_HANDS["open"])
    calls = []

    def fail_first(*args):
        calls.append(1)
        return len(calls) > 1

    monkeypatch.setattr(gen_module, "_final_shape_ok", fail_first)
    out, meta = generate(src, np.random.default_rng(0), "shape")
    assert len(calls) == 2
    assert finger_changed(src, out, 1)  # 다시 뽑아도 정상 반환
    monkeypatch.setattr(gen_module, "_final_shape_ok", lambda *args: False)
    with pytest.raises(ValueError):
        generate(src, np.random.default_rng(0), "shape")


def test_half_bent_hand_has_no_candidate():
    with pytest.raises(ValueError):
        generate(human_raw(all_fingers(HALF)), np.random.default_rng(0), "shape")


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


# ---------------------------------------------------------------- 공통 손가락 떨림


def noise_part(src, kind, seed, monkeypatch):
    """같은 시드로 떨림을 켠 결과와 끈 결과의 차이 (hand_shape_raw). 떨림 밖의 난수 소비는 같다."""
    noisy, _ = generate(src, np.random.default_rng(seed), kind)
    with monkeypatch.context() as m:
        m.setattr(gen_module, "FINGER_NOISE_MAX", 0.0)
        clean, _ = generate(src, np.random.default_rng(seed), kind)
    return noisy, noisy["hand_shape_raw"] - clean["hand_shape_raw"]


@pytest.mark.parametrize("kind", KINDS)
def test_finger_noise_in_all_kinds(kind, monkeypatch):
    src = SAMPLES["human_two"]()
    for seed in range(5):
        out, diff = noise_part(src, kind, seed, monkeypatch)
        for k in (0, 1):
            vis = visible(src, k)
            assert (diff[~vis, k] == 0).all()
            d = diff[vis, k]
            assert np.allclose(d[:, 0], 0)  # 손목
            for chain in FINGER_CHAINS:  # 다섯 손가락 모두, 첫 관절을 뺀 관절 3개에만
                assert np.allclose(d[:, chain[1]], 0)
                assert np.abs(d[:, list(chain[2:])]).max() > 0
                assert d[:, list(chain[2:])].std() <= gen_module.FINGER_NOISE_MAX * 1.5
            for i in np.flatnonzero(vis):
                assert np.allclose(out["hand_angle_raw"][i, k], joint_angles(out["hand_shape_raw"][i, k]))


def test_finger_noise_same_distribution_in_normal_and_shape(monkeypatch):
    src = SAMPLES["human"]()
    sigmas = {}
    for kind in ("normal", "shape"):
        est = []
        for seed in range(60):
            _, diff = noise_part(src, kind, seed, monkeypatch)
            d = diff[visible(src, 1), 1]
            est += [d[:, list(chain[2:])].std() for chain in FINGER_CHAINS]
        sigmas[kind] = np.array(est)
    a, b = sigmas["normal"], sigmas["shape"]
    assert abs(a.mean() - gen_module.FINGER_NOISE_MAX / 2) < 0.004
    assert abs(a.mean() - b.mean()) < 0.003
    assert np.allclose(np.quantile(a, [0.1, 0.5, 0.9]), np.quantile(b, [0.1, 0.5, 0.9]), atol=0.006)


# ---------------------------------------------------------------- 실제 손가락과 구별되는지 (AUC)
# 비교할 손은 생성기 함수(fold_finger, extend_finger, smooth_curve)를 쓰지 않고 3차원으로 만든다:
# 손가락 마디를 손바닥 앞쪽(화면 쪽)으로 굽혀 화면에 투영한다 (마디 길이 × cos(누적 굽힘각)).

OBS_NOISE = 0.012  # 관측 떨림 표준편차 (손 크기 배수)
OPEN_FLEX = (5.0, 8.0)  # 편 손가락: 관절당 굽힘 (도)
CLOSED_FLEX = (68.0, 98.0, 55.0)  # 접힌 손가락: 관절별 굽힘 (도) 근처
AUC_MAX = 0.9


def slow_wave(rng, t, amp):
    """느린 움직임: 진폭 amp(도) 이하, 시퀀스 동안 0.2~1 주기인 사인파."""
    return rng.uniform(0, amp) * np.sin(2 * np.pi * rng.uniform(0.2, 1.0) * t + rng.uniform(0, 2 * np.pi))


def hand3d_sequence(rng, index_state, fast_rot):
    """검지가 index_state(open/closed)이고 중지~소지는 접힌 손. 정규화 전 좌표 (n, 21, 2)."""
    n = int(rng.integers(40, 81))
    t = np.linspace(0, 1, n)
    pts = np.zeros((n, 21, 2))
    pts[:, 1:5] = THUMB
    for f in range(1, 5):
        state = index_state if f == 1 else "closed"
        if state == "open":
            flex = rng.uniform(*OPEN_FLEX, 3)
        else:
            flex = np.array(CLOSED_FLEX) + rng.uniform(-6, 6, 3)
        flex = flex[None, :] + np.stack([slow_wave(rng, t, 4.0) for _ in range(3)], axis=1)  # (n, 3)
        lengths = np.array(HUMAN_SEG) * rng.uniform(0.95, 1.05, 3)
        proj = lengths[None, :] * np.cos(np.radians(np.cumsum(flex, axis=1)))  # 화면에 투영한 마디 길이
        u = finger_unit(f)
        chain = FINGER_CHAINS[f]
        pts[:, chain[1]] = BASE_DIST[f] * u
        for i in range(1, 4):
            pts[:, chain[i + 1]] = pts[:, chain[i]] + proj[:, i - 1, None] * u
    rot = slow_wave(rng, t, 5.0)
    if fast_rot:
        rot = rot + rng.uniform(-3, 3, n)
    c, s = np.cos(np.radians(rot)), np.sin(np.radians(rot))
    pts = np.stack([c[:, None] * pts[..., 0] - s[:, None] * pts[..., 1],
                    s[:, None] * pts[..., 0] + c[:, None] * pts[..., 1]], axis=-1)
    return pts + rng.normal(0, OBS_NOISE, pts.shape)  # 전처리가 손목 원점으로 옮기고 손 크기로 나눈다


def motion_features(r):
    """재표본화 뒤: 검지 끝 평균 속도, 네 손가락 끝 평균 속도의 최댓값, 다른 손가락 대비 상대 속도, 검지 마디 3개 길이,
    검지 관절각 3개의 범위(최대 - 최소)와 평균 변화량(프레임 간 |차이|의 평균)."""
    res = resample_sequence(r)
    ok = res["mask"][:, 21] == 1
    hs = res["hand_shape"][ok, 1]
    speed = [np.linalg.norm(np.diff(hs[:, FINGER_CHAINS[f][-1]], axis=0), axis=1).mean() for f in range(1, 5)]
    chain = FINGER_CHAINS[1]
    seg = [np.linalg.norm(hs[:, chain[i + 1]] - hs[:, chain[i]], axis=1).mean() for i in range(1, 4)]
    ang = res["hand_angle"][ok, 1, 3:6]  # 검지 관절각 3개 (joint_angles 순서: 엄지 0~2, 검지 3~5)
    rng_ = ang.max(axis=0) - ang.min(axis=0)
    change = np.abs(np.diff(ang, axis=0)).mean(axis=0)
    return np.array([speed[0], max(speed), speed[0] / np.mean(speed[1:]), *seg, *rng_, *change])


FEATURE_NAMES = ("index_speed", "max_speed", "relative_speed", "seg1", "seg2", "seg3",
                 "angle1_range", "angle2_range", "angle3_range", "angle1_change", "angle2_change", "angle3_change")


@pytest.mark.parametrize("fast_rot", [False, True], ids=["slow_rot", "fast_rot"])
@pytest.mark.parametrize("op", ["fold", "extend"])
def test_synthetic_finger_is_not_separable_from_real(op, fast_rot):
    # 접기: 진짜 접힌 검지를 normal로 처리한 것 vs 편 검지를 shape(fold)로 접은 것. 펴기는 반대.
    target, source = ("closed", "open") if op == "fold" else ("open", "closed")
    rng = np.random.default_rng(2024 + fast_rot)
    real, made = [], []
    seed = 0
    while len(made) < 80:
        seed += 1
        assert seed < 200, "생성 실패가 너무 많음"
        src = raw(frames_from_points(hand3d_sequence(rng, source, fast_rot)))
        try:
            out, _ = generate(src, np.random.default_rng(seed), "shape", finger=1, shape_op=op)
        except ValueError:
            continue
        made.append(motion_features(out))
        ref = raw(frames_from_points(hand3d_sequence(rng, target, fast_rot)))
        real.append(motion_features(generate(ref, np.random.default_rng(10_000 + seed), "normal")[0]))
    real, made = np.array(real), np.array(made)
    aucs = {name: auc(real[:, j], made[:, j]) for j, name in enumerate(FEATURE_NAMES)}
    assert max(aucs.values()) <= AUC_MAX, aucs


def auc(x, y):
    """x가 y보다 클 확률 (동점 0.5). 0.5 미만이면 1에서 뺀 값."""
    x, y = np.asarray(x)[:, None], np.asarray(y)[None, :]
    a = (x > y).mean() + 0.5 * (x == y).mean()
    return max(a, 1 - a)


# ---------------------------------------------------------------- 대상 손


@pytest.mark.usefixtures("no_finger_noise")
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


@pytest.mark.usefixtures("no_finger_noise")
def test_both_errors_on_same_hand():
    src = two_human_raw(HUMAN_HANDS["open"], HUMAN_HANDS["open"])
    hands = set()
    for seed in SEEDS:
        out, meta = generate(src, np.random.default_rng(seed), "both")
        k = HAND_NAMES.index(meta["hand"])
        hands.add(k)
        assert finger_changed(src, out, k) == [meta["finger"]] and finger_changed(src, out, 1 - k) == []
        assert np.linalg.norm(shift_per_hand(src, out, k)) >= POSITION_SHIFT[0] - 1e-12
        assert np.linalg.norm(shift_per_hand(src, out, 1 - k)) <= JITTER_SHIFT_MAX + 1e-12
    assert hands == {0, 1}


@pytest.mark.usefixtures("no_finger_noise")
@pytest.mark.parametrize("hand", ["l", "r"])
@pytest.mark.parametrize("kind", ["shape", "position", "both"])
def test_given_hand_is_used(hand, kind):
    src = two_human_raw(HUMAN_HANDS["open"], HUMAN_HANDS["open"])
    k = HAND_NAMES.index(hand)
    for seed in range(10):
        out, meta = generate(src, np.random.default_rng(seed), kind, hand=hand)
        assert meta["hand"] == hand
        assert finger_changed(src, out, 1 - k) == []
        assert np.linalg.norm(shift_per_hand(src, out, 1 - k)) <= JITTER_SHIFT_MAX + 1e-12
        if kind != "position":
            assert finger_changed(src, out, k) == [meta["finger"]]
        if kind != "shape":
            assert np.linalg.norm(shift_per_hand(src, out, k)) >= POSITION_SHIFT[0] - 1e-12


def test_other_hand_is_tried_when_one_has_no_candidate():
    # 왼손은 손가락이 모두 반쯤 구부려져 후보가 없고, 오른손만 후보가 있다
    src = two_human_raw(HUMAN_HANDS["index_middle"], all_fingers(HALF))
    for seed in range(20):
        _, meta = generate(src, np.random.default_rng(seed), "shape")
        assert meta["hand"] == "r"
    with pytest.raises(ValueError):
        generate(src, np.random.default_rng(0), "shape", hand="l")


# ---------------------------------------------------------------- 수위 오류


@pytest.mark.usefixtures("no_finger_noise")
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
