import json
import random

import pytest

from policy.simulate import (
    Learner,
    compare,
    default_words,
    judge,
    load_words,
    main,
    run_learner,
)

PERFECT = {"aptitude": {"shape": (0.99, 0.99), "position": (0.99, 0.99)}, "word_noise": 0.0}


def test_default_words():
    words = default_words()
    assert len(words) == 50 and len({w["id"] for w in words}) == 50
    assert words[0]["id"] == "w01" and words[-1]["id"] == "w50"
    assert {w["position_zone"] for w in words} == {"head_above", "face", "torso"}


def test_same_seed_same_history():
    words = default_words(12)
    a = run_learner("P3", words, seed=5, budget=80)
    b = run_learner("P3", words, seed=5, budget=80)
    assert a["history"] == b["history"]


@pytest.mark.parametrize("policy", ["P1", "P2", "P3"])
def test_perfect_learner_masters_everything_in_5_each(policy):
    # 항상 맞고 판정도 정확하면 단어마다 5번씩, 정확히 단어 수 x 5회에 끝난다
    words = default_words(10)
    r = run_learner(policy, words, seed=1, budget=100, hold_rate=0.0, judge_error=0.0, **PERFECT)
    assert r["attempts_to_all"] == 50
    assert r["unmastered_ratio"] == 0.0
    assert r["attempts_per_word"] == 5


def test_holds_teach_nothing_and_count_for_nothing():
    words = default_words(5)
    r = run_learner("P1", words, seed=2, budget=30, hold_rate=1.0, judge_error=0.0, **PERFECT)
    assert r["attempts"] == 30 and r["attempts_to_all"] is None
    assert r["unmastered_ratio"] == 1.0
    assert all(a["shape_verdict"] == "hold" for a in r["history"])


def test_practice_transfers_only_within_tag():
    words = [
        {"id": "w01", "order": 1, "shape_group": "A", "position_zone": "face"},
        {"id": "w02", "order": 2, "shape_group": "A", "position_zone": "torso"},
        {"id": "w03", "order": 3, "shape_group": "B", "position_zone": "torso"},
    ]
    learner = Learner(words, seed=0)
    before = {w: dict(s) for w, s in learner.skill.items()}
    learner.practice("w01")
    assert learner.skill["w01"]["shape"] > before["w01"]["shape"]
    assert learner.skill["w02"]["shape"] > before["w02"]["shape"]  # 같은 수형 그룹
    assert learner.skill["w02"]["position"] == before["w02"]["position"]  # 다른 위치
    assert learner.skill["w03"] == before["w03"]  # 태그가 하나도 안 겹침


def test_empty_tag_does_not_group_words():
    words = [
        {"id": "w01", "order": 1, "shape_group": "", "position_zone": ""},
        {"id": "w02", "order": 2, "shape_group": "", "position_zone": ""},
    ]
    learner = Learner(words, seed=0)
    before = dict(learner.skill["w02"])
    learner.practice("w01")
    assert learner.skill["w02"] == before


def test_judge_without_noise_reports_truth():
    rng = random.Random(0)
    out = judge({"shape": True, "position": False}, rng, hold_rate=0.0, judge_error=0.0)
    assert out == {"shape": "correct", "position": "wrong"}


def test_compare_reports_every_policy():
    result = compare(default_words(8), learners=3, budget=60)
    assert set(result) == {"P1", "P2", "P3"}
    for r in result.values():
        assert 0.0 <= r["unmastered_ratio"]["mean"] <= 1.0
        assert 0.0 <= r["finished_ratio"] <= 1.0


def test_load_words_accepts_list_and_api_response(tmp_path):
    words = default_words(3)[::-1]  # order가 뒤섞여 있어도 정렬된다
    p1 = tmp_path / "list.json"
    p1.write_text(json.dumps(words, ensure_ascii=False), encoding="utf-8")
    p2 = tmp_path / "api.json"
    p2.write_text(json.dumps({"words": words}, ensure_ascii=False), encoding="utf-8")
    assert [w["id"] for w in load_words(p1)] == ["w01", "w02", "w03"]
    assert load_words(p1) == load_words(p2)


def test_cli_prints_table(capsys, tmp_path):
    out_json = tmp_path / "r.json"
    main(["--learners", "2", "--budget", "40", "--json", str(out_json)])
    printed = capsys.readouterr().out
    assert "| P3 |" in printed
    assert set(json.loads(out_json.read_text(encoding="utf-8"))) == {"P1", "P2", "P3"}


@pytest.mark.parametrize("policy", ["P1", "P2", "P3"])
def test_finishes_when_all_mastered_even_if_last_answer_is_wrong(policy, monkeypatch):
    # 맞음 4번 뒤 틀림이면 5회 중 4회라 습득. P2·P3가 그 단어를 다시 권해도 여기서 끝나야 한다
    verdicts = iter(["correct"] * 4 + ["wrong"] + ["correct"] * 10)
    monkeypatch.setattr("policy.simulate.judge", lambda *a: dict.fromkeys(("shape", "position"), next(verdicts)))
    r = run_learner(policy, default_words(1), seed=0, budget=5)
    assert r["attempts"] == 5 and r["attempts_to_all"] == 5
    assert r["unmastered_ratio"] == 0.0


def test_empty_word_list_is_an_error():
    with pytest.raises(ValueError):
        compare([], learners=1, budget=10)
