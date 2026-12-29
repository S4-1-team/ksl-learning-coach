"""모델 B 데이터셋 테스트. 가짜 키포인트로 만든 임시 폴더만 쓴다 (AI Hub 데이터 없음)."""
import csv
from collections import Counter

import numpy as np
import pytest

import model_b.dataset as dataset_module
from judge.aihub import save_npz
from judge.baseline_a import MIN_FRAMES
from judge.preprocess import preprocess_sequence, resample_sequence
from model_b.dataset import build_dataset, format_report, load_index, main, position_distance
from synth import H, W, make_sign
from synthesis.generate import KINDS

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


def hide(frames, part, keep):
    """앞의 keep 프레임만 남기고 손("hand") 또는 왼쪽 어깨("shoulder")를 안 보이게."""
    for f in frames[keep:]:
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
    # s01은 남은 시범이 s02뿐. s02는 손이 없거나 s01과 다르면 맞는 시범이 없고, 어깨만 안 보이면 합성에서 빠진다
    both_out = bad in ("no_hand", "other_hand")
    assert report["unfit_ref"] == {("w01", "train"): 2 if both_out else 1}
    assert report["skipped"] == ({} if both_out else {("w01", k): 5 for k in KINDS})
    assert not report["no_ref"]
    assert f"맞는 시범이 없어 빠진 영상 {2 if both_out else 1}개" in format_report(samples, report)


def test_ref_with_min_position_frames_is_used(tmp_path):
    root = write_data(tmp_path, words=("w01",))
    save_npz(root / "w01" / "s02_1.npz", preprocess_sequence(hide(make_sign(), "shoulder", MIN_FRAMES), W, H))
    samples, report = build_dataset(root, seed=0)
    assert {s["ref_signer"] for s in samples if s["user_signer"] == "s01"} == {"s02"}
    assert not report["unfit_ref"]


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
    monkeypatch.setattr(dataset_module, "MAX_POSITION_DRAWS", 1)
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
