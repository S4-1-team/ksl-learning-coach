import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from judge import fit
from judge.aihub import save_npz
from judge.baseline_a import DEFAULT_THRESHOLD, judge
from judge.preprocess import preprocess_sequence
from synth import H, W, make_sign

# 단어: (굽힘, 시작 높이). a와 b는 수형만, a와 c는 수위만 다르다
SIGNS = {"w01": (0.0, 0.45), "w02": (0.9, 0.45), "w03": (0.0, 0.75)}
WORDS = [
    {"id": "w01", "gloss": "가", "order": 1, "shape_group": "편손", "position_zone": "face"},
    {"id": "w02", "gloss": "나", "order": 2, "shape_group": "주먹", "position_zone": "face"},
    {"id": "w03", "gloss": "다", "order": 3, "shape_group": "편손", "position_zone": "torso"},
]
TAGS = {w["id"]: w for w in WORDS}


def sample(word, signer, shift=0.0, extra_bend=0.0):
    bend, y = SIGNS[word]
    frames = make_sign(n=30, bend=bend + extra_bend, path=lambda t: (0.45 + shift, y - 0.05 * t))
    return {"word": word, "signer": signer, "raw": preprocess_sequence(frames, W, H)}


@pytest.fixture
def samples():
    """촬영자마다 위치와 손모양이 조금씩 다르다."""
    people = {"s01": (0.0, 0.0), "s02": (0.02, 0.03), "s03": (-0.02, 0.05), "s04": (0.01, 0.02)}
    return [sample(w, s, *v) for w in SIGNS for s, v in people.items()]


def write(samples, out, split=None):
    """split: {촬영자: 분할} 또는 {(단어, 촬영자): 분할}. 없으면 빈칸."""
    split = split or {}
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "index.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["word_id", "signer_id", "take", "n_frames", "split"])
        for s in samples:
            save_npz(out / s["word"] / f"{s['signer']}_1.npz", s["raw"])
            w.writerow([s["word"], s["signer"], 1, 30, split.get((s["word"], s["signer"]), split.get(s["signer"], ""))])


def test_pairs_use_same_word_and_other_signer(samples):
    pairs = fit.same_word_pairs(samples)
    assert len(pairs) == 3 * 4 * 3
    assert all(p["user"] != p["ref"] and p["user_word"] == p["word"] for p in pairs)
    assert {p["ref"] for p in fit.same_word_pairs(samples, "s02")} == {"s02"}


def test_threshold_covers_the_quantile(samples):
    pairs = fit.same_word_pairs(samples)
    th = fit.fit(pairs, 0.95)
    for e in fit.ELEMENTS:
        d = np.array([p["distance"][e] for p in pairs])
        assert (d <= th[e]).mean() >= 0.9 and th[e] <= d.max()


def test_verdicts_match_judge(samples):
    # 판정 규칙이 두 곳에 있으므로 어긋나면 여기서 걸리게 한다
    seen = set()
    for th in (DEFAULT_THRESHOLD, {"shape": 0.1, "position": 0.08}, {"shape": 0.02, "position": 0.5}):
        for u in samples:
            for r in samples:
                expected = judge(u["raw"], r["raw"], th)
                got = fit.verdicts(fit.compare(u, r)["distance"], th)
                assert got == {e: expected[e]["verdict"] for e in fit.ELEMENTS}
                seen |= set(got.values())
    assert seen == {"correct", "wrong", "hold"}


def test_evaluate_leaves_the_signer_out(samples):
    other = fit.other_word_pairs(samples, TAGS)
    result = fit.evaluate(fit.same_word_pairs(samples), other, TAGS)
    assert result["shape"]["detection_rate"]["value"] == 1.0
    assert result["position"]["detection_rate"]["value"] == 1.0

    # 한 명만 크게 다를 때, 그 사람까지 넣어 임계값을 정하면 틀림이 하나도 안 나와 문제가 가려진다
    odd = [s for s in samples if s["signer"] != "s04"] + [sample(w, "s04", shift=0.2) for w in SIGNS]
    pairs = [p for p in fit.same_word_pairs(odd) if p["ref"] != "s04"]
    seen = [fit.verdicts(p["distance"], fit.fit(pairs, 1.0))["position"] for p in pairs]
    assert "wrong" not in seen
    result = fit.evaluate(pairs, [], TAGS, 1.0)
    assert result["position"]["hold_rate_normal"]["denominator"] == len(pairs)
    assert result["position"]["false_alarm_rate"]["numerator"] > 0


def test_two_signers_give_threshold_without_rates(samples):
    pairs = fit.same_word_pairs([s for s in samples if s["signer"] in ("s01", "s02")])
    assert fit.fit(pairs)["shape"] > 0
    assert fit.evaluate(pairs, [], TAGS) is None


def test_unknown_tag_is_not_counted_as_different():
    tags = {"w01": {"shape_group": "편손"}, "w02": {"shape_group": ""}, "w03": {"shape_group": "주먹"}}
    assert not fit.differs(tags, "w01", "w02", "shape")
    assert fit.differs(tags, "w01", "w03", "shape")


def test_unusable_pairs_are_reported_not_counted(samples):
    hidden = sample("w01", "s05")
    hidden["raw"] = preprocess_sequence([dict(f, hands=[]) for f in make_sign(n=30)], W, H)
    pairs = fit.same_word_pairs([s for s in samples if s["word"] == "w01"][:2] + [hidden])
    assert {p["reason"] for p in pairs} == {None, "HAND_NOT_VISIBLE", "BAD_REFERENCE"}
    assert fit.fit(pairs)["shape"] > 0
    with pytest.raises(ValueError):
        fit.fit([p for p in pairs if p["reason"]])


@pytest.mark.parametrize("broken", ["user", "ref"])
def test_nan_is_an_error_not_a_bad_reference(samples, broken):
    # 좌표가 깨진 것을 시범 문제로 세면 조용히 빠져서 알 수 없다
    pair = {"user": samples[0], "ref": next(s for s in samples if s["word"] == samples[0]["word"]
                                            and s["signer"] != samples[0]["signer"])}
    raw = dict(pair[broken]["raw"], hand_shape_raw=pair[broken]["raw"]["hand_shape_raw"].copy())
    raw["hand_shape_raw"][5] = np.nan
    pair[broken] = dict(pair[broken], raw=raw)
    names = "사용자 {word}/{signer}".format(**pair["user"]) + ", 시범 {word}/{signer}".format(**pair["ref"])
    with pytest.raises(ValueError, match=f"{names}: .*NaN"):
        fit.compare(pair["user"], pair["ref"])


def test_bad_reference_is_not_counted_as_hold(samples):
    pairs, other = fit.same_word_pairs(samples), fit.other_word_pairs(samples, TAGS)
    before = fit.evaluate(pairs, other, TAGS)
    bad = {"user": "s01", "ref": "s02", "word": "w01", "distance": None}
    unusable = [dict(bad, user_word=w, reason="BAD_REFERENCE") for w in ("w01", "w02")]
    assert fit.evaluate(pairs + unusable[:1], other + unusable[1:], TAGS) == before
    # 사용자 영상 때문에 보류된 쌍은 그대로 센다
    after = fit.evaluate(pairs + [dict(bad, user_word="w01", reason="HAND_NOT_VISIBLE")], other, TAGS)
    for e in fit.ELEMENTS:
        old, new = before[e]["hold_rate_normal"], after[e]["hold_rate_normal"]
        assert (new["numerator"], new["denominator"]) == (old["numerator"] + 1, old["denominator"] + 1)


def test_test_signers_are_not_used(samples, tmp_path):
    write(samples, tmp_path, {"s01": "train", "s02": "train", "s03": "val", "s04": "test"})
    assert {s["signer"] for s in fit.load_samples(tmp_path)} == {"s01", "s02", "s03"}


def test_signer_with_any_test_row_is_left_out(samples, tmp_path):
    split = {"s01": "train", "s02": "train", "s03": "val", "s04": "test", ("w03", "s04"): "train"}
    write(samples, tmp_path, split)
    assert {s["signer"] for s in fit.load_samples(tmp_path)} == {"s01", "s02", "s03"}


def test_partly_empty_split_is_an_error(samples, tmp_path, capsys):
    # 나눈 뒤에 w03을 더 변환하면 새 행의 split이 비어 있다
    write(samples, tmp_path, {"s01": "train", "s02": "train", "s03": "val", "s04": "test",
                              **{("w03", s): "" for s in ("s01", "s02", "s03", "s04")}})
    with pytest.raises(ValueError, match="split.py"):
        fit.load_samples(tmp_path)
    words = tmp_path / "words.json"
    words.write_text(json.dumps(WORDS, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(SystemExit):
        fit.main(["--data", str(tmp_path), "--words", str(words)])
    assert "split.py" in capsys.readouterr().err


@pytest.mark.parametrize("value", ["Test", "tset", "training"])
def test_unknown_split_value_is_an_error(samples, tmp_path, value):
    # 그냥 두면 test를 잘못 적은 촬영자가 임계값 계산에 들어간다
    write(samples, tmp_path, {"s01": "train", "s02": "train", "s03": "val", "s04": value})
    with pytest.raises(ValueError, match=value):
        fit.load_samples(tmp_path)


def test_all_empty_split_uses_everyone(samples, tmp_path):
    write(samples, tmp_path)
    assert len(fit.load_samples(tmp_path)) == len(samples)


def test_command_line(samples, tmp_path):
    write(samples, tmp_path / "data")
    words, out = tmp_path / "words.json", tmp_path / "th.json"
    words.write_text(json.dumps(WORDS, ensure_ascii=False), encoding="utf-8")
    script = Path(fit.__file__)
    r = subprocess.run([sys.executable, str(script), "--data", str(tmp_path / "data"), "--words", str(words),
                        "--json", str(out)], capture_output=True, text=True, encoding="utf-8",
                       env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    assert r.returncode == 0, r.stderr
    assert "촬영자 4명" in r.stdout and "오탐률" in r.stdout
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert saved["thresholds"]["shape"] > 0 and saved["n_pairs"] == 36
    # 판정에 그대로 넣을 수 있다
    assert judge(samples[0]["raw"], samples[0]["raw"], saved["thresholds"])["shape"]["verdict"] == "correct"
