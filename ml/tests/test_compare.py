"""가짜 키포인트만 사용해 임계값, 공통 표본, 정답과 test 격리를 확인한다."""
import csv

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from eval import compare  # noqa: E402
from eval.metrics import compute_metrics  # noqa: E402
from judge import baseline_a, fit  # noqa: E402
from judge.aihub import save_npz  # noqa: E402
from judge.preprocess import preprocess_sequence, resample_sequence  # noqa: E402
from model_b import dataset, train  # noqa: E402
from synth import H, W, make_sign  # noqa: E402

TAGS = {
    "w01": {"shape_group": "open", "position_zone": "face"},
    "w02": {"shape_group": "bent", "position_zone": "face"},
    "w03": {"shape_group": "", "position_zone": "chest"},
}


@pytest.fixture
def videos(tmp_path):
    rows = []
    for i, split in enumerate(("train", "train", "val", "test")):
        signer = f"s0{i + 1}"
        for j, word in enumerate(TAGS):
            # val/test를 임계값 계산에 잘못 넣으면 거리가 크게 달라지게 한다.
            x = (0, 0.01, -0.06, 0.08)[i]
            y = 0.43 + (0.2 if j == 2 else 0)
            bend = (0.8 if j == 1 else 0) + (0, 0.02, 0.11, 0.14)[i]
            frames = make_sign(n=24 + i + j, bend=bend, path=lambda t: (0.45 + x, y - 0.1 * t))
            save_npz(tmp_path / word / f"{signer}_1.npz", preprocess_sequence(frames, W, H))
            rows.append((word, signer, 1, split))
    with (tmp_path / "index.csv").open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([("word_id", "signer_id", "take", "split"), *rows])
    return tmp_path


def assert_same_motion(sample):
    for side in ("user", "ref"):
        raw = sample[side + "_raw"]
        assert len(raw["mask_raw"]) != 32
        for name, array in resample_sequence(raw).items():
            actual = sample[side][name]
            np.testing.assert_array_equal(actual, array.astype(actual.dtype))


def test_raw_is_exact_accepted_motion_and_default_is_unchanged(videos):
    default, report = dataset.build_dataset(videos, seed=3)
    raw, report_raw = dataset.build_dataset(videos, seed=3, include_raw=True)
    assert report == report_raw and {s["kind"] for s in raw} == set(dataset.KINDS)
    for old, new in zip(default, raw, strict=True):
        assert_same_motion(new)
        assert new.keys() - old.keys() == {"user_raw", "ref_raw"}
        for key in old:
            if key in ("user", "ref"):
                for name, a in old[key].items():
                    np.testing.assert_array_equal(a, new[key][name])
            else:
                assert old[key] == new[key]


def test_real_labels_are_element_specific(videos):
    users = compare.recordings(videos, "val")
    refs = compare.recordings(videos, "train")
    pairs = list(compare.real_pairs(users, refs, TAGS))
    assert len(pairs) == 18
    for pair in pairs:
        assert_same_motion(pair)
        assert pair["user_signer"] == "s03" and pair["ref_signer"] in ("s01", "s02")
        words = {pair["user_word"], pair["word_id"]}
        labels = (pair.get("shape_label"), pair.get("position_label"))
        if len(words) == 1:
            assert labels == ("correct", "correct")
        elif "w03" in words:
            assert labels == (None, "wrong")
        else:
            assert labels == ("wrong", None)
    assert len(list(compare.real_pairs(users, refs, {}))) == 6


def test_only_compatible_pairs_are_compared(videos):
    u = compare.recordings(videos, "val")[0]
    r = compare.recordings(videos, "train")[0]
    assert len(list(compare.real_pairs([u], [r], TAGS))) == 1
    assert not list(compare.real_pairs([dict(u, hands=[0])], [r], TAGS))
    u["input"]["position_valid"][:17] = False
    assert not list(compare.real_pairs([u], [r], TAGS))


@pytest.mark.parametrize("synthetic", [True, False])
def test_same_order_and_exclusions_for_both_models(videos, monkeypatch, synthetic):
    if synthetic:
        samples, _ = dataset.build_dataset(videos, splits=("val",), include_raw=True)
    else:
        samples = list(compare.real_pairs(compare.recordings(videos, "val"),
                                          compare.recordings(videos, "train"), TAGS))
    seen = []
    original = fit.compare

    def measure(user, ref):
        s = samples[len(seen)]
        assert user["raw"] is s["user_raw"] and ref["raw"] is s["ref_raw"]
        seen.append(s)
        if len(seen) == 2:
            return {"distance": None, "reason": "LOW_QUALITY"}
        return original(user, ref)

    modes = []

    def predict(model, batch, mode):
        modes.append(mode)
        assert len(seen) == len(samples)
        for actual, expected in zip(batch, seen[:1] + seen[2:], strict=True):
            assert actual["user"] is expected["user"] and actual["ref"] is expected["ref"]
            assert_same_motion(actual)
        return {e: ["correct"] * len(batch) for e in train.ELEMENTS}

    monkeypatch.setattr(fit, "compare", measure)
    monkeypatch.setattr(train, "predict", predict)
    kept, skipped = compare.measurable_pairs(samples)
    assert skipped == {"LOW_QUALITY": 1}
    results = compare.evaluate(kept, {"shape": 0.1, "position": 0.1},
                               dict.fromkeys(compare.MODES), synthetic=synthetic)
    assert modes == ["diff", "user_only"]
    for e in train.ELEMENTS:
        expected = sum(f"{e}_label" in s for s in samples) - 1
        for name in ("A", "A_service", "diff", "user_only"):
            assert results["all", e, name]["hold_rate"]["denominator"] == expected


def test_binary_boundary_service_holds_and_kinds(monkeypatch):
    # 각 요소에 대해 경계와 같은 거리는 correct, 경계를 넘으면 wrong.
    samples = [
        dict(kind=kind, shape_label=shape, position_label=pos, distance={"shape": x, "position": y})
        for kind, shape, pos, x, y in [
            ("normal", "correct", "correct", 1, 0),
            ("shape", "wrong", "correct", 2, 0),
            ("position", "correct", "wrong", 0, 2),
            ("both", "wrong", "wrong", 1.01, 2),
        ]
    ]
    monkeypatch.setattr(train, "predict", lambda model, batch, mode: {
        "shape": ["correct", "wrong", "correct", "wrong"],
        "position": ["correct", "correct", "wrong", "wrong"],
    })
    results = compare.evaluate(samples, dict(shape=1, position=1), dict.fromkeys(compare.MODES), synthetic=True)
    for e in train.ELEMENTS:
        for name in ("A", "diff", "user_only"):
            m = results["all", e, name]
            assert m["detection_rate"] == {"value": 1, "numerator": 2, "denominator": 2}
            assert m["false_alarm_rate"] == {"value": 0, "numerator": 0, "denominator": 2}
            assert train.balanced_accuracy(m) == 1
            for s in samples:
                group = results[s["kind"], e, name]
                assert group["detection_rate"]["denominator"] == int(s[e + "_label"] == "wrong")
                assert train.balanced_accuracy(group) is None
        service = results["all", e, "A_service"]
        assert service["hold_rate"] == {"value": 0.5, "numerator": 2, "denominator": 4}
        assert service["detection_rate"]["denominator"] == 1


def test_thresholds_are_train_only_and_final_is_additive(videos, monkeypatch, capsys):
    expected = fit.fit(fit.same_word_pairs(compare.recordings(videos, "train")))
    monkeypatch.delattr(baseline_a, "DEFAULT_THRESHOLD")
    calibrate = fit.same_word_pairs
    calls = []

    def audit(items):
        assert {s["signer"] for s in items} == {"s01", "s02"}
        calls.append(len(items))
        return calibrate(items)

    monkeypatch.setattr(fit, "same_word_pairs", audit)
    seen = []
    load = dataset._load_raw

    def watch(path, row):
        seen.append(row["split"])
        return load(path, row)

    monkeypatch.setattr(dataset, "_load_raw", watch)
    options = dict(seeds=(0, 1), max_epochs=3, patience=2)
    a = compare.run(videos, TAGS, **options)
    assert "test" not in seen
    compare.print_report(a)
    text = capsys.readouterr().out
    assert "[test]" not in text and "평균" in text and "seed=1" in text
    assert "오경보율" in text and "보류율" in text and "균형 정확도" in text
    b = compare.run(videos, TAGS, final=True, **options)
    assert "test" in seen and calls == [6, 6]
    assert a["thresholds"] == b["thresholds"] == expected
    for before, after in zip(a["runs"], b["runs"], strict=True):
        assert before["training"] == after["training"]
        for mode in compare.MODES:
            for key, value in before["models"][mode].state_dict().items():
                assert torch.equal(value, after["models"][mode].state_dict()[key])
        for source in ("synthetic", "real"):
            assert before["val", source] == after["val", source]
            assert after["test", source]["count"] > 0


def test_evaluation_uses_only_its_own_split(videos, monkeypatch):
    fits, evaluated = [], []
    fit_model, evaluate = train.fit, compare.evaluate

    def watch_fit(training, val, mode, **options):
        fits.append(({s["user_signer"] for s in training}, {s["user_signer"] for s in val}))
        return fit_model(training, val, mode, **options)

    def watch_evaluate(samples, thresholds, models, *, synthetic):
        evaluated.append((synthetic, {s["user_signer"] for s in samples}, {s["ref_signer"] for s in samples}))
        return evaluate(samples, thresholds, models, synthetic=synthetic)

    monkeypatch.setattr(train, "fit", watch_fit)
    monkeypatch.setattr(compare, "evaluate", watch_evaluate)
    compare.run(videos, TAGS, seeds=(0, 1), final=True, max_epochs=1)
    # 학습은 train(s01, s02)으로, 멈출 시점은 val(s03)로만 정한다
    assert fits == [({"s01", "s02"}, {"s03"})] * 4
    # 시드마다 val을 모두 평가한 뒤 test를 평가한다. 다른 split의 표본이 하나라도 섞이면 안 된다
    # 합성과 실제 영상 모두 사용자는 그 split의 촬영자, 시범은 train 촬영자뿐이다
    for kind in (True, False):
        assert [users for synthetic, users, _ in evaluated if synthetic is kind] == [{"s03"}] * 2 + [{"s04"}] * 2
    for synthetic, _, refs in evaluated:  # 합성은 영상마다 시범 하나를 뽑으므로 한 명만 나올 수도 있다
        assert refs <= {"s01", "s02"} if synthetic else refs == {"s01", "s02"}


def test_model_b_gets_every_sample_in_the_same_order_as_a(monkeypatch):
    # 한 번에 256개씩 나눠 예측하므로 여러 묶음에 걸치게 한다
    n = 600
    rng = np.random.default_rng(0)
    samples = [{"id": i, "shape_label": rng.choice(["correct", "wrong"]).item(),
                "position_label": rng.choice(["correct", "wrong"]).item(),
                "distance": {"shape": 2 * rng.random(), "position": 2 * rng.random()}} for i in range(n)]
    ids = {id(s["distance"]): s["id"] for s in samples}
    seen_a, seen_b = [], {mode: [] for mode in compare.MODES}
    verdicts = fit.verdicts

    def watch_verdicts(distance, thresholds, *, hold_uncertain=True):
        if not hold_uncertain:
            seen_a.append(ids[id(distance)])
        return verdicts(distance, thresholds, hold_uncertain=hold_uncertain)

    def predict(model, batch, mode):  # A와 같은 규칙으로 답하므로 순서가 같으면 지표도 같다
        seen_b[mode] += [s["id"] for s in batch]
        return {e: ["wrong" if s["distance"][e] > 1 else "correct" for s in batch] for e in train.ELEMENTS}

    monkeypatch.setattr(fit, "verdicts", watch_verdicts)
    monkeypatch.setattr(train, "predict", predict)
    results = compare.evaluate(samples, {"shape": 1, "position": 1}, dict.fromkeys(compare.MODES), synthetic=False)
    assert seen_a == list(range(n))
    for mode in compare.MODES:
        assert seen_b[mode] == seen_a
        for e in train.ELEMENTS:
            assert results["all", e, mode] == results["all", e, "A"]
            assert results["all", e, mode]["hold_rate"]["denominator"] == n


def test_report_prints_averages_and_balanced_accuracy(capsys):
    def metrics(detected, missed, alarms, passed, held=0):
        counts = (("wrong", "wrong", detected), ("wrong", "correct", missed), ("correct", "wrong", alarms),
                  ("correct", "correct", passed), ("correct", "hold", held))
        pairs = [(truth, verdict) for truth, verdict, k in counts for _ in range(k)]
        return compute_metrics(*zip(*pairs))

    key = ("all", "shape", "diff")
    runs = [{"seed": seed, "training": {}, "stopping_count": stopping,
             ("val", "real"): {"count": 1, "skipped": {}, "metrics": {key: m}}}
            for seed, stopping, m in ((3, 21, metrics(1, 3, 1, 9)),
                                      (5, 34, metrics(2, 0, 2, 3, held=1)),
                                      (8, 55, metrics(0, 0, 1, 3)))]  # 오류 표본이 없는 시드
    compare.print_report({"thresholds": {"shape": 1, "position": 1}, "calibration_skipped": 0, "runs": runs})
    lines = capsys.readouterr().out.splitlines()
    assert [x for x in lines if "멈출 시점" in x] == [
        f"seed={seed} 멈출 시점 선택에 쓴 합성 val 표본 {k}개" for seed, k in ((3, 21), (5, 34), (8, 55))]
    start = lines.index("  all 수형 diff")
    assert lines[start + 1:] == [
        "    seed=3 검출률 25.00% (1/4), 오경보율 10.00% (1/10), 균형 정확도 57.50% ((9/10 + 1/4) / 2), 보류율 0.00% (0/14)",
        "    seed=5 검출률 100.00% (2/2), 오경보율 40.00% (2/5), 균형 정확도 80.00% ((3/5 + 2/2) / 2), 보류율 12.50% (1/8)",
        "    seed=8 검출률 - (0/0), 오경보율 25.00% (1/4), 균형 정확도 -, 보류율 0.00% (0/4)",
        "    평균 검출률 62.50% (2/3 시드), 오경보율 25.00% (3/3 시드), 균형 정확도 68.75% (2/3 시드), 보류율 4.17% (3/3 시드)",
    ]


def test_modes_are_not_swapped_and_stopping_count_keeps_unmeasured_samples(videos, monkeypatch, capsys):
    # 학습 대신 입력 방식의 이름을 모델로 쓴다. diff는 모두 맞히고 user_only는 모두 틀린다
    flip = {"correct": "wrong", "wrong": "correct"}
    epochs = {"diff": 11, "user_only": 22}
    fitted = []

    def fake_fit(training, val, mode, **options):
        fitted.append(len(val))
        return mode, {"epoch": epochs[mode], "val_loss": 0.5, "stopped": epochs[mode], "hit_max": False}

    def predict(model, batch, mode):
        assert model == mode
        truth = {e: [s.get(f"{e}_label", "correct") for s in batch] for e in train.ELEMENTS}
        return truth if mode == "diff" else {e: [flip[v] for v in truth[e]] for e in train.ELEMENTS}

    measure = fit.compare

    def unmeasured(user, ref):  # val 촬영자의 w01은 A가 거리를 못 잰다
        if (user["signer"], user["word"]) == ("s03", "w01"):
            return {"distance": None, "reason": "LOW_QUALITY"}
        return measure(user, ref)

    monkeypatch.setattr(train, "fit", fake_fit)
    monkeypatch.setattr(train, "predict", predict)
    monkeypatch.setattr(fit, "compare", unmeasured)
    result = compare.run(videos, TAGS, seeds=(0,))
    run = result["runs"][0]
    group = run["val", "synthetic"]
    assert group["skipped"]["LOW_QUALITY"] == 4  # 네 종류
    assert fitted == [run["stopping_count"]] * 2 and run["stopping_count"] == group["count"] + 4
    compare.print_report(result)
    lines = capsys.readouterr().out.splitlines()
    assert f"seed=0 멈출 시점 선택에 쓴 합성 val 표본 {run['stopping_count']}개" in lines
    for mode, score in (("diff", 1), ("user_only", 0)):
        assert any(x.startswith(f"seed=0 {mode} {epochs[mode]}번째 에폭에서 끝남") for x in lines)
        for source in ("synthetic", "real"):
            for e in train.ELEMENTS:
                m = run["val", source]["metrics"]["all", e, mode]
                assert m["detection_rate"]["value"] == score and m["false_alarm_rate"]["value"] == 1 - score
        for e in train.ELEMENTS:
            at = [i for i, x in enumerate(lines) if x == f"  all {train.ELEMENT_NAMES[e]} {mode}"]
            assert len(at) == 2  # synthetic, real
            assert all(f"검출률 {score:.2%}" in lines[i + 1] and f"균형 정확도 {score:.2%}" in lines[i + 1] for i in at)
