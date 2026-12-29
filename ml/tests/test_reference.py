import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from judge import reference
from judge.baseline_a import judge
from judge.preprocess import preprocess_sequence
from synth import H, W, make_hand, make_sign

ROOT = Path(reference.__file__).resolve().parents[2]
WORDS = ROOT / "server" / "app" / "words.json"


def request(frames, word="w01"):
    """앱의 "키포인트 JSON 저장"과 같은 모양."""
    frames = [{"t": 1000 + 40 * i, **copy.deepcopy(f)} for i, f in enumerate(frames)]
    return {"word_id": word, "session_id": "s", "capture": {"fps": 25, "width": W, "height": H, "frames": frames}}


def no_hands(n):
    return [dict(f, hands=[]) for f in make_sign(n)]


def with_idle_hand(frames, n):
    """앞 n프레임에서 쉬는 왼손도 보이는 촬영."""
    out = copy.deepcopy(frames)
    for f in out[:n]:
        f["body"]["l_wrist"] = [0.7, 0.8, -0.2, 0.99]
        f["hands"].append({"points": make_hand((0.7, 0.8)), "score": 0.95})
    return out


def result(frames):
    return reference.check(reference.to_reference(request(frames)))


def write(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")
    return str(path)


def test_shape_and_trimming():
    sign = make_sign(30)
    sign[10] = dict(sign[10], hands=[])  # 가운데 빠진 프레임은 남긴다
    ref = reference.to_reference(request(no_hands(12) + sign + no_hands(40)))
    assert list(ref) == ["word_id", "note", "width", "height", "fps", "frames"]
    assert len(ref["frames"]) == 30
    assert ref["frames"][0]["t"] == 0 and ref["frames"][-1]["t"] == 29 * 40
    assert ref["frames"][0]["hands"] == sign[0]["hands"]


def test_same_keys_as_the_sample_the_server_reads():
    sample = json.loads((WORDS.parent / "sample_reference.json").read_text(encoding="utf-8"))
    ref = reference.to_reference(request(make_sign(30)))
    assert set(sample) <= set(ref)
    assert set(sample["frames"][0]) <= set(ref["frames"][0])


def test_good_capture_passes_and_can_be_judged():
    ref = reference.to_reference(request(no_hands(10) + make_sign(30)))
    problems, notes, summary = reference.check(ref)
    assert problems == [] and notes == []
    assert "판정하는 손: 오른손" in summary
    raw = preprocess_sequence(ref["frames"], ref["width"], ref["height"])
    user = preprocess_sequence(make_sign(40), W, H)
    assert judge(user, raw)["shape"]["verdict"] == "correct"


def hide_shoulder(frames, n):
    out = copy.deepcopy(frames)
    for f in out[:n]:
        f["body"]["l_shoulder"] = None
    return out


def low_score(frames):
    return [dict(f, hands=[dict(h, score=0.2) for h in f["hands"]]) for f in frames]


def blink(frames, every):
    """every 프레임마다 한 번씩 손을 놓친 촬영 (양 끝은 보임)."""
    return [dict(f, hands=[]) if i % every == 1 else f for i, f in enumerate(frames)]


@pytest.mark.parametrize("frames,reason", [
    (no_hands(30), "한 번도"),
    (make_sign(reference.FRAMES_MIN - 1), "짧음"),
    (hide_shoulder(make_sign(30), 4), "양 어깨"),
    (blink(make_sign(30), 3), "오른손이"),
    (make_sign(30, path=lambda t: (0.6, 0.45), hand="l"), "왼손으로"),
    (low_score(make_sign(30)), "LOW_QUALITY"),
])
def test_bad_capture_is_rejected(frames, reason):
    problems, _, _ = result(frames)
    assert any(reason in p for p in problems), problems


def test_limits_are_inclusive():
    assert result(make_sign(reference.FRAMES_MIN))[0] == []
    assert result(hide_shoulder(make_sign(30), 3))[0] == []  # 90%


def test_idle_hand_is_pointed_out():
    # 쉬는 손이 절반 넘게 보이면 그 손도 판정 대상이 되어, 한 손만 보인 학습자가 보류된다
    problems, notes, _ = result(with_idle_hand(make_sign(30), 30))
    assert problems == [] and any("두 손" in n for n in notes)
    assert result(with_idle_hand(make_sign(30), 10))[1] == []


def test_hand_outside_the_screen_is_pointed_out():
    notes = result(make_sign(30, path=lambda t: (0.45, 0.05)))[1]
    assert any("화면 밖" in n for n in notes)


def test_main_saves_only_what_passed(tmp_path, capsys):
    good = write(tmp_path / "good.json", request(make_sign(30), "w01"))
    bad = write(tmp_path / "bad.json", request(make_sign(5), "w02"))
    unknown = write(tmp_path / "unknown.json", request(make_sign(30), "w99"))
    other = write(tmp_path / "other.json", {"hello": 1})
    out = tmp_path / "refs"
    args = ["--out", str(out), "--words", str(WORDS)]
    assert reference.main([good, bad, unknown, other, *args]) == 1
    assert [p.name for p in out.iterdir()] == ["w01.json"]
    printed = capsys.readouterr().out
    assert "[다시 찍기] bad.json" in printed and "w99" in printed and "[오류] other.json" in printed
    assert "session_id" not in (out / "w01.json").read_text(encoding="utf-8")
    assert reference.main([good, *args]) == 0


def test_check_only_does_not_save(tmp_path):
    good = write(tmp_path / "good.json", request(make_sign(30)))
    out = tmp_path / "refs"
    assert reference.main([good, "--check", "--out", str(out), "--words", str(WORDS)]) == 0
    assert not out.exists()


def test_two_takes_of_one_word_are_not_saved(tmp_path, capsys):
    takes = [write(tmp_path / f"{i}.json", request(make_sign(30))) for i in range(2)]
    out = tmp_path / "refs"
    with pytest.raises(SystemExit):
        reference.main([*takes, "--out", str(out), "--words", str(WORDS)])
    assert not out.exists() and "하나만" in capsys.readouterr().err
    assert reference.main([*takes, "--check", "--words", str(WORDS)]) == 0


def test_star_and_home_are_expanded(tmp_path, capsys, monkeypatch):
    # PowerShell처럼 *와 ~가 그대로 들어온 경우
    for name in ("HOME", "USERPROFILE"):
        monkeypatch.setenv(name, str(tmp_path))
    for i in (2, 1):
        write(tmp_path / f"w01_{i}.json", request(make_sign(30)))
    (tmp_path / "w01_folder.json").mkdir()
    args = ["--check", "--words", str(WORDS)]
    assert reference.main(["~/w01_*.json", *args]) == 0
    printed = capsys.readouterr().out
    assert printed.count("[통과]") == 2 and printed.index("w01_1.json") < printed.index("w01_2.json")
    assert reference.main(["~/w01_*.json", str(tmp_path / "w01_1.json"), *args]) == 0
    assert capsys.readouterr().out.count("[통과]") == 2  # 같은 파일은 한 번만


def test_name_with_brackets_is_a_plain_file(tmp_path, capsys):
    path = write(tmp_path / "w01 [1].json", request(make_sign(30)))
    assert reference.main([path, "--check", "--words", str(WORDS)]) == 0
    assert "[통과]" in capsys.readouterr().out


@pytest.mark.parametrize("name", ["none.json", "none_*.json"])
def test_missing_file_is_reported(tmp_path, capsys, name):
    good = write(tmp_path / "good.json", request(make_sign(30)))
    assert reference.main([str(tmp_path / name), good, "--check", "--words", str(WORDS)]) == 1
    printed = capsys.readouterr().out
    assert f"{name}: 파일을 찾을 수 없음" in printed and "[통과] good.json" in printed


def test_command_line(tmp_path):
    good = write(tmp_path / "good.json", request(make_sign(30)))
    r = subprocess.run([sys.executable, "ml/judge/reference.py", good, "--out", str(tmp_path / "refs")], cwd=ROOT,
                       capture_output=True, text=True, encoding="utf-8", env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    assert r.returncode == 0, r.stderr
    assert "[통과]" in r.stdout and (tmp_path / "refs" / "w01.json").exists()
