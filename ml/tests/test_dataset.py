"""모델 B 데이터셋 테스트. 가짜 키포인트로 만든 임시 폴더만 쓴다 (AI Hub 데이터 없음)."""
import csv
from collections import Counter

import numpy as np
import pytest

import model_b.dataset as dataset_module
from judge.aihub import save_npz
from judge.baseline_a import MIN_FRAMES
from judge.preprocess import HAND_SIZE_PAIRS, preprocess_sequence, resample_sequence
from model_b.dataset import (build_dataset, format_report, load_index, main, position_distance, reach_distance,
                             visible_tip_shift)
from synth import H, W, make_hand, make_sign
from synthesis.generate import KINDS, MIN_RESAMPLED_POSITION, MIN_TIP_SHIFT, generate

SIGNERS = {"s01": "train", "s02": "train", "s03": "val", "s04": "test"}
LABELS = {"normal": ("correct", "correct"), "shape": ("wrong", "correct"),
          "position": ("correct", "wrong"), "both": ("wrong", "wrong")}
HALF_BENT = 0.5  # 편 손가락도 접힌 손가락도 없어 수형 오류를 만들 수 없는 손


def fake_raw(signer, n=30, bend=0.0):
    """촬영자마다 길이와 위치가 조금 다른 가짜 동작."""
    d = 0.01 * int(signer[1:])
    frames = make_sign(n=n + int(signer[1:]), bend=bend, path=lambda t: (0.45 - 0.05 * t + d, 0.45 - 0.1 * t))
    return preprocess_sequence(frames, W, H)


def write_index(root, rows):
    root.mkdir(parents=True, exist_ok=True)
    with open(root / "index.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["word_id", "signer_id", "take", "n_frames", "split"])
        w.writerows(rows)


def write_data(root, words=("w01", "w02"), signers=SIGNERS, takes=(1,), reverse=False, **kw):
    rows = []
    for word in words:
        for signer, split in signers.items():
            for take in takes:
                raw = fake_raw(signer, **kw)
                save_npz(root / word / f"{signer}_{take}.npz", raw)
                rows.append([word, signer, take, len(raw["mask_raw"]), split])
    write_index(root, rows[::-1] if reverse else rows)
    return root


def assert_same(a, b):
    assert len(a) == len(b)
    for x, y in zip(a, b):
        assert x.keys() == y.keys()
        for key in x:
            if key in ("user", "ref"):
                for name in x[key]:
                    np.testing.assert_array_equal(x[key][name], y[key][name])
            else:
                assert x[key] == y[key]


def test_pairs_splits_and_labels(tmp_path):
    samples, report = build_dataset(write_data(tmp_path, takes=(1, 2)), seed=0)
    assert len(samples) == 2 * 4 * 2 * len(KINDS)  # 단어 × 촬영자 × take × 종류
    assert not any(report.values())
    for s in samples:
        assert s["ref_signer"] != s["user_signer"]
        assert SIGNERS[s["ref_signer"]] == "train"
        assert s["split"] == SIGNERS[s["user_signer"]]
        assert (s["shape_label"], s["position_label"]) == LABELS[s["kind"]]
    assert set(Counter((s["split"], s["kind"]) for s in samples)) == {(p, k) for p in ("train", "val", "test") for k in KINDS}


def test_ref_is_same_word_original_resampled(tmp_path):
    root = write_data(tmp_path)
    save_npz(root / "w02" / "s01_1.npz", fake_raw("s01", n=50))  # 단어마다 시범이 다르게
    samples, _ = build_dataset(root, seed=0)
    for s in samples:
        with np.load(root / s["word_id"] / f"{s['ref_signer']}_{s['ref_take']}.npz") as d:
            want = resample_sequence({k: d[k] for k in d.files if k.endswith("_raw")})
        for name, v in want.items():
            np.testing.assert_allclose(s["ref"][name], v, atol=1e-6)


def test_user_is_synthesized_not_original(tmp_path):
    root = write_data(tmp_path)
    for s in build_dataset(root, seed=0)[0]:
        with np.load(root / s["word_id"] / f"{s['user_signer']}_{s['user_take']}.npz") as d:
            assert not np.allclose(s["user"]["hand_shape"], d["hand_shape"], atol=1e-4)  # normal도 흔들림이 있음


def test_shapes_and_dtypes(tmp_path):
    want = {"hand_shape": ((32, 2, 21, 2), np.float32), "hand_angle": ((32, 2, 15), np.float32),
            "position": ((32, 2, 2), np.float32), "position_valid": ((32, 2), bool), "mask": ((32, 49), np.uint8)}
    for s in build_dataset(write_data(tmp_path, words=("w01",)), seed=0)[0]:
        for side in ("user", "ref"):
            assert {k: (v.shape, v.dtype) for k, v in s[side].items()} == want
            assert all(np.isfinite(v).all() for v in s[side].values())


def test_kinds_from_one_video_share_ref(tmp_path):
    samples, _ = build_dataset(write_data(tmp_path), seed=3)
    refs = {}
    for s in samples:
        refs.setdefault((s["word_id"], s["user_signer"]), set()).add((s["ref_signer"], s["ref_take"]))
    assert all(len(v) == 1 for v in refs.values())


def test_same_seed_same_result(tmp_path):
    root = write_data(tmp_path / "a")
    a, _ = build_dataset(root, seed=7)
    assert_same(a, build_dataset(root, seed=7)[0])
    # index.csv의 행 순서가 달라도 같다
    assert_same(a, build_dataset(write_data(tmp_path / "b", reverse=True), seed=7)[0])
    # 단어를 더해도 이미 있던 단어의 표본은 그대로
    more, _ = build_dataset(write_data(tmp_path / "c", words=("w00", "w01", "w02")), seed=7)
    assert_same(a, [s for s in more if s["word_id"] != "w00"])
    other, _ = build_dataset(root, seed=8)
    assert any(not np.array_equal(x["user"]["hand_shape"], y["user"]["hand_shape"]) for x, y in zip(a, other))


def without_files(root, *signers):
    for path in root.glob("*/*.npz"):
        if path.name.split("_")[0] in signers:
            path.unlink()
    return root


@pytest.mark.parametrize("splits", [("train", "val"), ("train",), ("val",), ("test",)])
def test_chosen_splits_give_same_samples_without_reading_others(tmp_path, splits):
    full, _ = build_dataset(write_data(tmp_path), seed=5)
    want = [s for s in full if s["split"] in splits]
    unused = [k for k, v in SIGNERS.items() if v not in splits and v != "train"]
    root = without_files(tmp_path, *unused)  # 읽으려고 하면 파일이 없어 실패한다
    samples, report = build_dataset(root, seed=5, splits=splits)
    assert want and not any(report.values())
    assert_same(want, samples)
    text = format_report(samples, report, splits)
    assert all((f"  {p}: " in text) == (p in splits) for p in ("train", "val", "test"))


@pytest.mark.parametrize("splits", [(), ("trian",)])
def test_unknown_split_choice_is_error(tmp_path, splits):
    with pytest.raises(ValueError, match="splits는"):
        build_dataset(write_data(tmp_path, words=("w01",)), splits=splits)


def test_sample_keeps_hands_to_judge(tmp_path):
    root = write_data(tmp_path, words=("w01", "w02", "w03"))
    left = make_sign(hand="l", path=lambda t: (0.55 + 0.05 * t, 0.45 - 0.1 * t))
    both = [{"body": {**r["body"], "l_wrist": l["body"]["l_wrist"]}, "hands": r["hands"] + l["hands"]}
            for r, l in zip(make_sign(), left)]
    for word, frames in (("w02", left), ("w03", both)):  # w01은 오른손, w02는 왼손, w03은 양손 단어
        for signer in SIGNERS:
            save_npz(root / word / f"{signer}_1.npz", preprocess_sequence(frames, W, H))
    samples, _ = build_dataset(root, seed=0)
    assert {(s["word_id"], tuple(s["hands"])) for s in samples} == {
        ("w01", (1,)), ("w02", (0,)), ("w03", (0, 1))}


def test_repeats_make_different_samples(tmp_path):
    root = write_data(tmp_path, words=("w01",))
    samples, _ = build_dataset(root, seed=0, repeats=2)
    assert len(samples) == 4 * 2 * len(KINDS)
    a, b = [s for s in samples if s["user_signer"] == "s03" and s["kind"] == "normal"]
    assert not np.array_equal(a["user"]["hand_shape"], b["user"]["hand_shape"])
    with pytest.raises(ValueError, match="repeats"):
        build_dataset(root, repeats=0)


def test_failed_synthesis_is_skipped_and_counted(tmp_path):
    root = write_data(tmp_path)
    for signer in ("s01", "s03"):
        save_npz(root / "w02" / f"{signer}_1.npz", fake_raw(signer, bend=HALF_BENT))
    save_npz(root / "w01" / "s04_1.npz", fake_raw("s04", n=2))  # 너무 짧아 네 종류 모두 못 만듦
    samples, report = build_dataset(root, seed=0)
    assert report["skipped"] == {("w02", "shape"): 2, ("w02", "both"): 2, **{("w01", k): 1 for k in KINDS}}
    assert len(samples) == 2 * 4 * len(KINDS) - 8
    text = format_report(samples, report)
    assert "빠진 표본 8개" in text and "w02: shape 2, both 2" in text


def test_no_other_train_signer_is_reported(tmp_path):
    root = write_data(tmp_path, words=("w01",), signers={"s01": "train", "s03": "val"})
    samples, report = build_dataset(root, seed=0)
    assert {s["split"] for s in samples} == {"val"}
    assert report["no_ref"] == {("w01", "train"): 1}
    assert not report["unfit_ref"]
    assert "w01 (train): 1" in format_report(samples, report)


def hide(frames, part, keep=0, until=None):
    """keep번~until번 앞까지의 프레임에서 손("hand") 또는 왼쪽 어깨("shoulder")를 안 보이게."""
    for f in frames[keep:until]:
        if part == "hand":
            f["hands"] = []
        else:
            f["body"] = {**f["body"], "l_shoulder": [0.625, 0.55, -0.2, 0.1]}
    return frames


BAD_REFS = {
    "no_hand": lambda: hide(make_sign(), "hand", 0),
    "no_shoulder": lambda: hide(make_sign(), "shoulder", 0),
    "few_position_frames": lambda: hide(make_sign(), "shoulder", MIN_FRAMES - 1),
    "other_hand": lambda: make_sign(hand="l", path=lambda t: (0.55 + 0.05 * t, 0.45 - 0.1 * t)),
}


@pytest.mark.parametrize("bad", BAD_REFS)
def test_unfit_ref_is_never_paired(tmp_path, bad):
    root = write_data(tmp_path, words=("w01",))
    save_npz(root / "w01" / "s02_1.npz", preprocess_sequence(BAD_REFS[bad](), W, H))
    samples, report = build_dataset(root, seed=0, repeats=5)
    assert {s["user_signer"] for s in samples} == {"s03", "s04"}
    assert {s["ref_signer"] for s in samples} == {"s01"}
    # s01에게 남은 시범은 s02뿐이고, s02는 사용자로서도 s01과 비교할 수 없다
    assert report["unfit_ref"] == {("w01", "train"): 2}
    assert not report["no_ref"] and not report["skipped"]
    assert "맞는 시범이 없어 빠진 영상 2개" in format_report(samples, report)


@pytest.mark.parametrize("n,used", [(MIN_FRAMES - 1, False), (MIN_FRAMES, True)])
def test_ref_needs_min_original_frames(tmp_path, n, used):
    # 짧은 영상은 재표본화하면 32프레임이 모두 유효해 보이므로 원래 프레임 수도 본다
    root = write_data(tmp_path, words=("w01",))
    save_npz(root / "w01" / "s02_1.npz", preprocess_sequence(make_sign(n=n), W, H))
    samples, report = build_dataset(root, seed=0)
    assert {s["ref_signer"] for s in samples if s["user_signer"] == "s01"} == ({"s02"} if used else set())
    assert report["unfit_ref"] == ({} if used else {("w01", "train"): 1})


def pair_data(root, ref_frames, user_frames):
    """train 시범(s01) 하나와 val 사용자(s03) 하나. 32프레임이면 재표본화해도 프레임이 그대로다."""
    root = write_data(root, words=("w01",), signers={"s01": "train", "s03": "val"})
    for signer, frames in (("s01", ref_frames), ("s03", user_frames)):
        save_npz(root / "w01" / f"{signer}_1.npz", preprocess_sequence(frames, W, H))
    return root


@pytest.mark.parametrize("part", ["shoulder", "hand"])
def test_halves_that_do_not_overlap_are_never_paired(tmp_path, part):
    root = pair_data(tmp_path, hide(make_sign(n=32), part, 16), hide(make_sign(n=32), part, 0, 16))
    samples, report = build_dataset(root, seed=0, repeats=3)
    assert samples == []
    assert report["unfit_ref"] == {("w01", "val"): 1} and report["no_ref"] == {("w01", "train"): 1}


@pytest.mark.parametrize("part", ["shoulder", "hand"])
@pytest.mark.parametrize("overlap", [MIN_RESAMPLED_POSITION - 1, MIN_RESAMPLED_POSITION])
def test_overlap_boundary_is_same_for_all_kinds(tmp_path, part, overlap):
    # 시범은 앞 24프레임, 사용자는 뒤쪽만 보여 overlap 프레임이 겹친다
    root = pair_data(tmp_path, hide(make_sign(n=32), part, 24), hide(make_sign(n=32), part, 0, 24 - overlap))
    samples, report = build_dataset(root, seed=0)
    if overlap < MIN_RESAMPLED_POSITION:
        assert samples == [] and report["unfit_ref"] == {("w01", "val"): 1}
    else:
        assert [s["kind"] for s in samples] == list(KINDS) and not report["unfit_ref"]


def finger_changes(before, after):
    """검지~소지 손끝마다 평균 이동 (손 크기 배수, 공통 회전 제외). 구현과 따로 계산한다.

    before, after: (F, 21, 2). 회전은 합성이 바꾸지 않는 첫 관절들로 구한다.
    """
    palm = [5, 9, 13, 17]
    u, _, vt = np.linalg.svd(after[:, palm].reshape(-1, 2).T @ before[:, palm].reshape(-1, 2))
    back = after @ (u @ vt)
    size = np.max([np.linalg.norm(before[:, i] - before[:, j], axis=1) for i, j in HAND_SIZE_PAIRS], axis=0)
    return {t: (np.linalg.norm(back[:, t] - before[:, t], axis=1) / size).mean() for t in (8, 12, 16, 20)}


def finger_change(before, after):
    """가장 많이 움직인 손끝의 평균 이동."""
    return max(finger_changes(before, after).values())


def original_shape(root, s):
    with np.load(root / s["word_id"] / f"{s['user_signer']}_{s['user_take']}.npz") as d:
        return d["hand_shape"][:, 1]


def test_shape_error_really_changes_a_finger(tmp_path):
    root = write_data(tmp_path)
    samples, _ = build_dataset(root, seed=0, repeats=3)
    assert Counter(s["kind"] for s in samples) == {k: 24 for k in KINDS}
    for s in samples:
        change = finger_change(original_shape(root, s), s["user"]["hand_shape"][:, 1])
        assert (change >= MIN_TIP_SHIFT - 1e-5) == (s["shape_label"] == "wrong"), (s["kind"], change)


def test_label_without_finger_change_is_rejected(tmp_path, monkeypatch):
    def only_label(raw, rng, kind):
        out, meta = generate(raw, rng, {"shape": "normal", "both": "position"}.get(kind, kind), hand=1)
        if kind in ("shape", "both"):
            meta.update(kind=kind, shape_label="wrong", hand="r", finger=1, shape_op="fold")
        return out, meta

    monkeypatch.setattr(dataset_module, "generate", only_label)
    samples, report = build_dataset(write_data(tmp_path, words=("w01",)), seed=0)
    assert {s["kind"] for s in samples} == {"normal", "position"}
    assert report["shape_hidden"] == {("w01", "shape"): 4, ("w01", "both"): 4}


def test_common_rotation_is_not_counted_as_finger_change():
    original = resample_sequence(fake_raw("s01"))
    c, r = np.cos(np.radians(20)), np.sin(np.radians(20))
    turned = {**original, "hand_shape": original["hand_shape"] @ np.array([[c, r], [-r, c]])}
    assert visible_tip_shift(original, turned, original, 1, 1) == pytest.approx(0, abs=1e-9)
    turned["hand_shape"][:16, 1, 8] += 1.0  # 앞 절반에서만 검지 끝을 옮김
    late = {**original, "mask": original["mask"].copy()}
    late["mask"][:16] = 0
    assert visible_tip_shift(original, turned, original, 1, 1) > 0.5
    assert visible_tip_shift(original, turned, late, 1, 1) == pytest.approx(0, abs=1e-9)


def pinky_data(root):
    """train 두 명 중 s02만 새끼손가락을 접은 데이터 (다른 차이는 없음)."""
    root = write_data(root, words=("w01",), signers={"s01": "train", "s02": "train"})
    for signer, bend in (("s01", 0.0), ("s02", 0.7)):
        frames = make_sign(n=32)
        for f in frames:
            points = f["hands"][0]["points"]
            points[17:21] = make_hand(points[0][:2], bend=bend)[17:21]
        save_npz(root / "w01" / f"{signer}_1.npz", preprocess_sequence(frames, W, H))
    return root


def test_shape_error_is_farther_than_original(tmp_path):
    root = pinky_data(tmp_path)
    samples, report = build_dataset(root, seed=0, repeats=40)
    wrong = [s for s in samples if s["shape_label"] == "wrong"]
    assert Counter((s["user_signer"], s["kind"]) for s in wrong) == {
        (u, k): 40 for u in ("s01", "s02") for k in ("shape", "both")}
    assert not any(report.values())
    for s in wrong:
        before, after = original_shape(root, s), s["user"]["hand_shape"][:, 1]
        changes = finger_changes(before, after)
        tip = max(changes, key=changes.get)  # 바꾼 손가락
        ref, old, new = (np.linalg.norm(p[:, tip], axis=1) for p in (s["ref"]["hand_shape"][:, 1], before, after))
        assert np.abs(new - ref).mean() > np.abs(old - ref).mean(), (s["user_signer"], s["kind"], tip)
    assert_same(samples, build_dataset(root, seed=0, repeats=40)[0])


def test_shape_error_never_farther_is_skipped_and_counted(tmp_path, monkeypatch):
    monkeypatch.setattr(dataset_module, "MAX_DRAWS", 1)
    samples, report = build_dataset(pinky_data(tmp_path), seed=0, repeats=40)
    lost = report["shape_not_farther"]
    assert set(lost) == {("w01", "shape"), ("w01", "both")}
    assert not report["skipped"] and not report["shape_hidden"]
    assert len(samples) == 320 - sum(lost.values()) - sum(report["not_farther"].values())
    assert f"수형 오류가 시범에서 멀어지지 않아 빠진 표본 {sum(lost.values())}개" in format_report(samples, report)


def test_reach_distance_uses_frames_visible_in_both():
    user, ref = ({"hand_shape": np.zeros((4, 2, 21, 2)), "mask": np.ones((4, 49), np.uint8)} for _ in range(2))
    user["hand_shape"][:, 1, 20, 1] = [9.0, -1.0, 2.0, 9.0]
    ref["hand_shape"][:, 1, 20, 0] = 2.0
    user["mask"][0, 21:42] = ref["mask"][3, 21:42] = 0
    assert reach_distance(user, ref, 1, 4) == 0.5  # (|1 - 2| + |2 - 2|) / 2, 방향은 보지 않는다
    user["mask"][:, 21:42] = 0
    assert np.isnan(reach_distance(user, ref, 1, 4))


def index_folds_halfway():
    """앞 16프레임은 검지를 펴고 뒤 16프레임은 접은 동작. 나머지 손가락은 반쯤 굽혀 변형 후보가 거의 없다."""
    frames = make_sign(n=32)
    for i, f in enumerate(frames):
        wrist = f["hands"][0]["points"][0][:2]
        points = make_hand(wrist, bend=HALF_BENT)
        points[5:9] = make_hand(wrist, bend=0.0 if i < 16 else 0.7)[5:9]
        f["hands"][0]["points"] = points
    return frames


def test_shape_error_stays_where_ref_is_visible(tmp_path, monkeypatch):
    root = pair_data(tmp_path, hide(index_folds_halfway(), "hand", 0, 16), index_folds_halfway())
    samples, report = build_dataset(root, seed=0, repeats=20)
    wrong = [s for s in samples if s["shape_label"] == "wrong"]
    assert len(wrong) + sum(report["shape_hidden"].values()) + sum(report["skipped"].values()) == 40
    assert {s["kind"] for s in wrong} == {"shape", "both"} and len(wrong) >= 30
    for s in wrong:
        assert not s["ref"]["mask"][:16, 21].any()
        assert finger_change(original_shape(root, s)[16:], s["user"]["hand_shape"][16:, 1]) >= MIN_TIP_SHIFT - 1e-5
    # 한 번만 뽑으면 안 보이는 앞 구간만 바뀐 표본이 나온다 = 위 검사가 다시 뽑기를 실제로 거친다
    monkeypatch.setattr(dataset_module, "MAX_DRAWS", 1)
    samples, report = build_dataset(root, seed=0, repeats=20)
    lost = sum(report["shape_hidden"].values())
    assert lost > 0
    assert f"드러나지 않아 빠진 표본 {lost}개" in format_report(samples, report)


@pytest.mark.parametrize("name", ["hand_shape_raw", "hand_angle_raw", "position_raw"])
@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_non_finite_ref_is_error_with_file_name(tmp_path, name, value):
    root = write_data(tmp_path, words=("w01",))
    raw = fake_raw("s02")
    raw[name][3, 1] = value
    save_npz(root / "w01" / "s02_1.npz", raw)
    with pytest.raises(ValueError, match=rf"s02_1\.npz.*{name}"):
        build_dataset(root)


def test_nan_hand_score_and_hidden_hand_are_fine(tmp_path):
    root = write_data(tmp_path, words=("w01",))
    raw = fake_raw("s02")
    raw["hand_score_raw"][:] = np.nan
    raw["hand_shape_raw"][:, 0] = np.nan  # 왼손은 안 보인다
    save_npz(root / "w01" / "s02_1.npz", raw)
    samples, _ = build_dataset(root)
    assert len(samples) == 16 and any(s["ref_signer"] == "s02" for s in samples)
    assert all(np.isfinite(v).all() for s in samples for side in ("user", "ref") for v in s[side].values())


def test_repeated_index_row_is_error(tmp_path):
    write_index(tmp_path, [["w01", "s01", 1, 30, "train"], ["w01", "s01", 2, 30, "train"], ["w01", "s01", " 1", 31, "train"]])
    with pytest.raises(ValueError, match="w01/s01/1$"):
        load_index(tmp_path)


def low_user_data(root):
    """val 사용자의 손이 시범보다 어깨 너비의 0.3배 낮은 데이터 (다른 차이는 없음)."""
    root = write_data(root, words=("w01",), signers={"s01": "train", "s03": "val"})
    drop = 0.3 * 0.25 * W / H  # 어깨 너비 0.25(가로 비율) → 세로 비율
    for signer, dy in (("s01", 0.0), ("s03", drop)):
        frames = make_sign(path=lambda t: (0.45 - 0.05 * t, 0.45 - 0.1 * t + dy))
        save_npz(root / "w01" / f"{signer}_1.npz", preprocess_sequence(frames, W, H))
    return root


def test_position_error_is_farther_than_original(tmp_path):
    root = low_user_data(tmp_path)
    samples, report = build_dataset(root, seed=0, repeats=40)
    with np.load(root / "w01" / "s03_1.npz") as d:
        original = {k: d[k] for k in ("position", "position_valid")}
    wrong = [s for s in samples if s["position_label"] == "wrong"]
    assert len(wrong) == 80 and not report["not_farther"]
    for s in wrong:
        before = position_distance(original, s["ref"], 1)
        assert before == pytest.approx(0.3, abs=1e-4)
        assert position_distance(s["user"], s["ref"], 1) > before
    assert_same(samples, build_dataset(root, seed=0, repeats=40)[0])  # 다시 뽑아도 재현된다


def test_position_error_never_farther_is_skipped_and_counted(tmp_path, monkeypatch):
    root = low_user_data(tmp_path)
    # 한 번만 뽑으면 시범에 가까워지는 표본이 있다 = 위 테스트가 다시 뽑기를 실제로 거친다
    monkeypatch.setattr(dataset_module, "MAX_DRAWS", 1)
    samples, report = build_dataset(root, seed=0, repeats=40)
    lost = report["not_farther"]
    assert set(lost) == {("w01", "position"), ("w01", "both")}
    assert not report["skipped"] and len(samples) == 160 - sum(lost.values())
    assert f"멀어지지 않아 빠진 표본 {sum(lost.values())}개" in format_report(samples, report)


def test_position_distance_uses_frames_valid_in_both():
    user = {"position": np.zeros((4, 2, 2)), "position_valid": np.array([[0, 1], [0, 1], [0, 1], [0, 0]], bool)}
    ref = {"position": np.zeros((4, 2, 2)), "position_valid": np.array([[1, 0], [1, 1], [1, 1], [1, 1]], bool)}
    ref["position"][:, 1, 0] = [9.0, 1.0, 2.0, 9.0]
    assert position_distance(user, ref, 1) == 1.5
    assert np.isnan(position_distance(user, ref, 0))


@pytest.mark.parametrize("empty", ["", "  "])
def test_empty_split_is_error(tmp_path, empty):
    write_index(tmp_path, [["w01", "s01", 1, 30, "train"], ["w01", "s02", 1, 30, empty]])
    with pytest.raises(ValueError, match="비어 있는 행이 1개"):
        build_dataset(tmp_path)


def test_bad_index_is_error(tmp_path):
    write_index(tmp_path, [["w01", "s01", 1, 30, "trian"]])
    with pytest.raises(ValueError, match="알 수 없는 split"):
        load_index(tmp_path)
    write_index(tmp_path, [["w01", "s01", 1, 30, "train"], ["w02", "s01", 1, 30, "test"]])
    with pytest.raises(ValueError, match="여러 split"):
        load_index(tmp_path)
    (tmp_path / "index.csv").write_text("word_id,signer_id,take\nw01,s01,1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="없는 열: split"):
        load_index(tmp_path)


def test_cli_prints_counts_only(tmp_path, capsys):
    root = write_data(tmp_path, words=("w01",))
    main(["--data", str(root), "--seed", "1"])
    out = capsys.readouterr().out
    assert "표본 16개" in out and "val: normal 1, shape 1, position 1, both 1" in out
    assert "[" not in out


REAL_TAGS = {"w01": {"shape_group": "open", "position_zone": "face"},
             "w02": {"shape_group": "bent", "position_zone": "face"},
             "w03": {"shape_group": "bent", "position_zone": "chest"},
             "w04": {"shape_group": "open", "position_zone": ""},
             "w05": {"shape_group": "", "position_zone": ""}}
REAL_SIGNERS = {"s01": "train", "s02": "train", "s03": "train", "s04": "val", "s05": "test"}


def real_of(samples):
    return [s for s in samples if s["kind"] in dataset_module.REAL_KINDS]


def test_real_pairs_are_off_by_default_and_keep_synthetic_samples(tmp_path):
    root = write_data(tmp_path, words=REAL_TAGS, signers=REAL_SIGNERS)
    off, off_report = build_dataset(root, seed=2)
    on, on_report = build_dataset(root, seed=2, real_pairs=True, tags=REAL_TAGS)
    assert not real_of(off) and "real_unbalanced" not in off_report and "실제 영상" not in format_report(off, off_report)
    assert real_of(on) == on[len(off):] and len(on) > len(off)
    assert_same(off, on[:len(off)])
    assert {k: v for k, v in on_report.items() if k != "real_unbalanced"} == off_report
    assert "실제 영상 쌍 (train): 같은 단어" in format_report(on, on_report)
    with pytest.raises(ValueError, match="태그"):
        build_dataset(root, real_pairs=True)
    assert not real_of(build_dataset(root, splits=("val",), real_pairs=True, tags=REAL_TAGS)[0])


def test_real_pairs_are_original_train_videos_with_known_labels_only(tmp_path):
    root = write_data(tmp_path, words=REAL_TAGS, signers=REAL_SIGNERS)
    raws = {(r["word_id"], r["signer_id"]): dataset_module._load_raw(root, r) for r in load_index(root)}
    real = real_of(build_dataset(root, seed=0, real_pairs=True, tags=REAL_TAGS)[0])
    partial = 0
    for s in real:
        a, b = s["user_word"], s["word_id"]
        assert s["split"] == "train" and s["user_signer"] != s["ref_signer"]
        assert REAL_SIGNERS[s["user_signer"]] == REAL_SIGNERS[s["ref_signer"]] == "train"
        for side, word, signer in (("user", a, s["user_signer"]), ("ref", b, s["ref_signer"])):
            for name, v in dataset_module._model_input(raws[word, signer]).items():
                np.testing.assert_array_equal(s[side][name], v)
        got = {e: s[f"{e}_label"] for e in ("shape", "position") if f"{e}_label" in s}
        if a == b:
            want = {"shape": "correct", "position": "correct"}
        else:
            want = {e: "wrong" for e, tag in (("shape", "shape_group"), ("position", "position_zone"))
                    if REAL_TAGS[a][tag] and REAL_TAGS[b][tag] and REAL_TAGS[a][tag] != REAL_TAGS[b][tag]}
            partial += len(want) == 1
        assert got == want and got
        assert s["kind"] == ("real_same" if a == b else "real_other")
    assert partial


def test_real_pairs_balance_each_user_video(tmp_path):
    root = write_data(tmp_path, words=REAL_TAGS, signers=REAL_SIGNERS)
    samples, report = build_dataset(root, seed=0, real_pairs=True, tags=REAL_TAGS)
    counts = {}
    for s in real_of(samples):
        c = counts.setdefault((s["user_word"], s["user_signer"]), Counter())
        for e in ("shape", "position"):
            c[e, s.get(f"{e}_label")] += 1
    assert set(counts) == {(w, s) for w in ("w01", "w02", "w03") for s in ("s01", "s02", "s03")}
    for c in counts.values():
        assert c["shape", "correct"] == c["shape", "wrong"] == c["position", "correct"] == c["position", "wrong"] == 2
    # 수위(w04)나 두 요소(w05)의 정답을 알 수 없는 단어는 맞출 수 없어 뺀다
    assert report["real_unbalanced"] == {("w04", "train"): 3, ("w05", "train"): 3}
    keys = [(s["user_word"], s["user_signer"], s["word_id"], s["ref_signer"]) for s in real_of(samples)]
    assert len(keys) == len(set(keys))


def test_real_pairs_follow_seed(tmp_path):
    a = write_data(tmp_path / "a", words=REAL_TAGS, signers=REAL_SIGNERS)
    b = write_data(tmp_path / "b", words=REAL_TAGS, signers=REAL_SIGNERS, reverse=True)
    first, again, other = (real_of(build_dataset(root, seed=seed, real_pairs=True, tags=REAL_TAGS)[0])
                           for root, seed in ((a, 1), (b, 1), (a, 2)))
    assert_same(first, again)
    assert [(s["word_id"], s["ref_signer"]) for s in first] != [(s["word_id"], s["ref_signer"]) for s in other]


def test_real_pairs_need_same_hands_and_overlap(tmp_path):
    root = write_data(tmp_path, words=("w01", "w02", "w03"), signers=REAL_SIGNERS)
    # w03은 양손 단어. 오른손은 w01, w02와 충분히 겹치므로 판정할 손이 같은지 봐야만 걸러진다
    left = make_sign(hand="l", path=lambda t: (0.55 + 0.05 * t, 0.45 - 0.1 * t))
    both = [{"body": {**r["body"], "l_wrist": l["body"]["l_wrist"]}, "hands": r["hands"] + l["hands"]}
            for r, l in zip(make_sign(), left)]
    for signer in REAL_SIGNERS:
        save_npz(root / "w03" / f"{signer}_1.npz", preprocess_sequence(both, W, H))
    # 손이 뒤쪽 60%에서만 / 앞쪽 60%에서만 보이면 판정할 손은 같아도 겹치는 구간이 모자란다
    halves = {("w01", "s02"): dict(until=12), ("w02", "s01"): dict(keep=18)}
    for (word, signer), part in halves.items():
        save_npz(root / word / f"{signer}_1.npz", preprocess_sequence(hide(make_sign(n=30), "hand", **part), W, H))
    tags = {w: {"shape_group": w, "position_zone": w} for w in ("w01", "w02", "w03")}
    pairs = {((s["user_word"], s["user_signer"]), (s["word_id"], s["ref_signer"]))
             for seed in range(5) for s in real_of(build_dataset(root, seed=seed, splits=("train",), real_pairs=True, tags=tags)[0])}
    assert pairs and not any("w03" in (user[0], ref[0]) and user[0] != ref[0] for user, ref in pairs)
    assert not any({user, ref} == set(halves) for user, ref in pairs)
    for key in halves:  # 다른 상대와는 짝이 된다
        assert any(key in pair and pair[0][0] != pair[1][0] for pair in pairs)


def test_given_rows_replace_index(tmp_path):
    root = write_data(tmp_path, signers=REAL_SIGNERS)
    split = {"s02": "train", "s03": "train", "s04": "test"}
    rows = [{**r, "split": split[r["signer_id"]]} for r in load_index(root) if r["signer_id"] in split]
    without_files(root, "s01", "s05")
    samples, _ = build_dataset(root, rows=rows)
    assert {(s["user_signer"], s["split"]) for s in samples} == set(split.items())
    assert {s["ref_signer"] for s in samples} == {"s02", "s03"}
