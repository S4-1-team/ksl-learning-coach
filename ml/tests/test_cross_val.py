"""촬영자 교차검증 테스트 (가짜 키포인트). test 촬영자, 평가용 촬영자, 안 쓴 단어가 섞이지 않는지 본다."""
import copy
import csv
import shutil
from collections import Counter

import pytest

torch = pytest.importorskip("torch", reason="ml/requirements-train.txt를 설치해야 돌아감")

from eval import compare  # noqa: E402
from judge import fit  # noqa: E402
from judge.aihub import save_npz  # noqa: E402
from judge.preprocess import preprocess_sequence  # noqa: E402
from model_b import dataset, train  # noqa: E402
from synth import H, W, make_sign  # noqa: E402

# 단어 10개를 2개씩 묶는다. 묶음마다 face와 chest가 하나씩
TAGS = {f"w{i:02d}": {"shape_group": "open" if i < 5 else "bent", "position_zone": "face" if i % 2 else "chest"}
        for i in range(10)}
# index.csv의 split이 train/val로 나뉘어 있어도 교차검증은 다시 나눈다. s03이 test라 이름순 중간이 빠진다
SPLITS = {"s01": "train", "s02": "train", "s03": "test", "s04": "train", "s05": "val", "s06": "val"}
SIGNERS = ["s01", "s02", "s04", "s05", "s06"]


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory):
    root = tmp_path_factory.mktemp("processed")
    rows = []
    for i, (signer, split) in enumerate(SPLITS.items()):
        for w, (word, tag) in enumerate(TAGS.items()):
            rows.append([word, signer, 1, split])
            if split == "test":
                continue  # 파일이 없으므로 읽으려고 하면 실패한다
            y = (0.42 if tag["position_zone"] == "face" else 0.62) + 0.004 * w
            frames = make_sign(n=18 + i, bend=(0.8 if tag["shape_group"] == "bent" else 0) + 0.02 * i,
                               path=lambda t: (0.45 + 0.006 * i, y - 0.1 * t))
            save_npz(root / word / f"{signer}_1.npz", preprocess_sequence(frames, W, H))
    with open(root / "index.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([("word_id", "signer_id", "take", "split"), *rows])
    return root


@pytest.fixture(scope="module")
def audited(data_dir):
    """교차검증을 한 번 돌리면서 읽은 영상과 학습, 임계값, 평가에 들어간 것을 모두 적어 둔다."""
    log = {"read": [], "fit": [], "calibration": [], "built": [], "judged": []}
    load, fit_model, pairs, build, judge = (dataset._load_raw, train.fit, fit.same_word_pairs, dataset.build_dataset,
                                            compare._cv_metrics)

    def spy_load(path, row):
        log["read"].append(row["signer_id"])
        return load(path, row)

    def spy_fit(training, val, mode, **options):
        log["fit"].append((training, val, mode))
        return fit_model(training, val, mode, **options)

    def spy_pairs(videos):
        log["calibration"].append({(v["signer"], v["word"]) for v in videos})
        return pairs(videos)

    def spy_build(*args, **options):
        out = build(*args, **options)
        if options.get("synthetic", True):  # 실제 쌍 개수만 먼저 확인하는 호출은 뺀다
            log["built"].append((options["splits"], out[0]))
        return out

    def spy_judge(samples, thresholds, models, inputs):
        log["judged"].append(samples)
        out = judge(samples, thresholds, models, inputs)
        assert {name for _, name in out} == {"A", *compare.CV_MODELS}
        for e in train.ELEMENTS:  # 네 모델의 분모가 모두 같다 = 같은 쌍으로 평가
            assert len({(m["false_alarm_rate"]["denominator"], m["detection_rate"]["denominator"])
                        for (element, _), m in out.items() if element == e}) == 1
        return out

    before = (data_dir / "index.csv").read_bytes()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(dataset, "_load_raw", spy_load)
        mp.setattr(train, "fit", spy_fit)
        mp.setattr(fit, "same_word_pairs", spy_pairs)
        mp.setattr(dataset, "build_dataset", spy_build)
        mp.setattr(compare, "_cv_metrics", spy_judge)
        results = compare.run_cv(data_dir, TAGS, seeds=(0,), max_epochs=2)
    assert (data_dir / "index.csv").read_bytes() == before
    return results, log


def words_of(sample):
    return {sample["word_id"], sample.get("user_word", sample["word_id"])}


def test_test_signer_is_never_read(audited, data_dir):
    results, log = audited
    assert set(log["read"]) == set(SIGNERS)
    assert [r["signer"] for r in results] == SIGNERS
    for fold in compare.cv_folds(dataset.load_index(data_dir), TAGS):
        assert "s03" not in {r["signer_id"] for r in fold["fit_rows"] + fold["eval_rows"]}


def test_roles_are_fixed(audited):
    assert [(r["signer"], r["stop"], r["train"]) for r in audited[0]] == [
        ("s01", "s02", ["s04", "s05", "s06"]), ("s02", "s04", ["s01", "s05", "s06"]),
        ("s04", "s05", ["s01", "s02", "s06"]), ("s05", "s06", ["s01", "s02", "s04"]),
        ("s06", "s01", ["s02", "s04", "s05"])]
    assert sorted(w for r in audited[0] for w in r["unseen"]) == sorted(TAGS)


def test_held_out_signer_and_words_are_not_used_for_fitting(audited):
    results, log = audited
    assert len(log["calibration"]) == 5 and len(log["fit"]) == 5 * len(compare.CV_MODELS)
    for i, fold in enumerate(results):
        seen = set(TAGS) - set(fold["unseen"])
        # A 임계값은 남은 4명, 학습한 단어 전부
        assert log["calibration"][i] == {(s, w) for s in (*fold["train"], fold["stop"]) for w in seen}
        for training, val, _ in log["fit"][3 * i:3 * i + 3]:
            for samples, users in ((training, set(fold["train"])), (val, {fold["stop"]})):
                assert {s["user_signer"] for s in samples} == users
                assert {s["ref_signer"] for s in samples} <= set(fold["train"])
                assert set().union(*map(words_of, samples)) == seen
        # 합성 단계에서도 안 쓴 단어와 평가용 촬영자를 만들지 않는다
        splits, built = log["built"][2 * i]
        assert splits == ("train", "val")
        assert set().union(*map(words_of, built)) == seen and fold["signer"] not in {s["user_signer"] for s in built}


def test_models_differ_only_by_real_pairs_and_input(audited):
    for i in range(5):
        (base, base_val, m1), (more, more_val, m2), (user, user_val, m3) = audited[1]["fit"][3 * i:3 * i + 3]
        assert (m1, m2, m3) == ("diff", "diff", "user_only")
        assert not any(s["kind"] in dataset.REAL_KINDS for s in base + base_val + more_val + user_val)
        assert {s["kind"] for s in more} == {*dataset.KINDS, *dataset.REAL_KINDS}
        assert [id(s) for s in more if s["kind"] in dataset.KINDS] == [id(s) for s in base]
        assert [id(s) for s in more] == [id(s) for s in user]
        assert [id(s) for s in base_val] == [id(s) for s in more_val] == [id(s) for s in user_val]


def test_evaluation_pairs_are_separated(audited):
    results, log = audited
    assert len(log["judged"]) == 5 * 4
    for i, fold in enumerate(results):
        unseen = set(fold["unseen"])
        for j, samples in enumerate(log["judged"][4 * i:4 * i + 4]):  # 학습한 단어 합성·실제, 안 쓴 단어 합성·실제
            assert samples and {s["user_signer"] for s in samples} == {fold["signer"]}
            assert {s["ref_signer"] for s in samples} <= set(fold["train"])
            for s in samples:
                assert words_of(s) <= unseen if j >= 2 else not words_of(s) & unseen
            if j % 2:
                assert {s["ref_signer"] for s in samples} == set(fold["train"])
                assert {len(words_of(s)) for s in samples} == {1, 2}


def test_word_groups_are_even_and_fixed():
    tags = {f"w{i:02d}": {"shape_group": "aaaaaaaaaaaaaaabbbbbbbbbbbccccccdddddeeeefffggghhh"[i],
                          "position_zone": "face" if i * 7 % 50 < 24 else "torso"} for i in range(50)}
    groups = compare.word_groups(tags, tags)
    assert groups == compare.word_groups(list(tags)[::-1], tags)
    assert [len(g) for g in groups] == [10] * 5 and sorted(sum(groups, [])) == sorted(tags)
    for name in ("shape_group", "position_zone"):
        for value, total in Counter(t[name] for t in tags.values()).items():
            counts = [sum(tags[w][name] == value for w in g) for g in groups]
            assert max(counts) - min(counts) <= 1, (name, value, total)
    with pytest.raises(ValueError, match="단어가"):
        compare.word_groups(list(tags)[:4], tags)


def test_signer_count_must_be_five(data_dir):
    rows = [r for r in dataset.load_index(data_dir) if r["signer_id"] != "s01"]
    with pytest.raises(ValueError, match="지금 4명"):
        compare.cv_folds(rows, TAGS)


def metrics(detected, missed, alarms, passed):
    pairs = [p for p, n in ((("wrong", "wrong"), detected), (("wrong", "correct"), missed),
                            (("correct", "wrong"), alarms), (("correct", "correct"), passed)) for _ in range(n)]
    return compare.compute_metrics([t for t, _ in pairs], [p for _, p in pairs])


def test_summary_averages_seeds_then_signers():
    def fold(*per_seed):
        return {"groups": {("real", "seen"): {"metrics": [{("shape", "A"): m} for m in per_seed]}}}

    results = [fold(metrics(1, 1, 0, 2), metrics(2, 0, 0, 2)),  # 검출 0.5, 1.0
               fold(metrics(0, 4, 1, 1), metrics(1, 3, 1, 1)),  # 0, 0.25
               fold(metrics(0, 0, 0, 2), metrics(0, 0, 0, 2))]  # 오류 표본 없음
    signers, average, low, high, count, by_seed = compare.cv_summary(results, "real", "seen", "shape", "A", "검출률")
    assert signers == [0.75, 0.125, None]
    assert (average, low, high, count, by_seed) == (0.4375, 0.125, 0.75, 2, [0.25, 0.625])
    assert compare.cv_summary(results, "real", "seen", "shape", "A", "오경보율")[0] == [0, 0.5, 0]
    assert compare.cv_summary(results, "real", "seen", "shape", "A", "균형 정확도")[0] == [0.875, 0.3125, None]


def test_report_and_cli(audited, capsys, monkeypatch, data_dir):
    calls = []
    monkeypatch.setattr(compare, "run_cv", lambda *args, **kw: calls.append(args) or audited[0])
    monkeypatch.setattr(fit, "load_tags", lambda path: TAGS)
    compare.main(["--cv", "--data", str(data_dir), "--seeds", "0"])
    assert calls == [(str(data_dir), TAGS, [0])]
    lines = capsys.readouterr().out.splitlines()
    for words in ("학습한 단어", "안 쓴 단어"):
        for source in ("합성", "실제"):
            for element in ("수형", "수위"):
                start = lines.index(f"[{words}, {source}] {element}")
                assert lines[start + 1].split() == [*SIGNERS, "mean", "min", "max", "n"]
                block = lines[start + 4:start + 19]
                assert [x.strip() for x in block[::5]] == ["균형 정확도", "검출률", "오경보율"]
                assert [x.split()[0] for x in block if x.startswith("    ")] == ["A", *compare.CV_MODELS] * 3
    with pytest.raises(SystemExit):
        compare.main(["--cv", "--final"])


def test_only_words_trained_in_every_seed_count_as_seen(data_dir, tmp_path, monkeypatch, capsys):
    # w00은 s01, s02만 찍었다. 학습 촬영자가 한 명뿐인 fold에서는 합성 학습 표본을 만들 수 없지만 평가 쌍은 만들 수 있다
    # w03은 seed=1에서만 합성 학습 표본이 없다
    root = tmp_path / "processed"
    shutil.copytree(data_dir, root)
    rows = [r for r in dataset.load_index(root) if r["word_id"] != "w00" or r["signer_id"] in ("s01", "s02")]
    with open(root / "index.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([dataset.INDEX_COLUMNS, *([r[c] for c in dataset.INDEX_COLUMNS] for r in rows)])
    build, judge, judged, trained = dataset.build_dataset, compare._cv_metrics, [], []

    def drop(*args, **options):
        samples, report = build(*args, **options)
        if options["splits"] == ("train", "val"):
            if options["seed"] == 1:
                samples = [s for s in samples if (s["word_id"], s["split"]) != ("w03", "train")
                           or s["kind"] in dataset.REAL_KINDS]
            trained.append({s["word_id"] for s in samples if s["split"] == "train" and s["kind"] in dataset.KINDS})
        return samples, report

    def spy(samples, *args):
        judged.append(samples)
        return judge(samples, *args)

    monkeypatch.setattr(dataset, "build_dataset", drop)
    monkeypatch.setattr(compare, "_cv_metrics", spy)
    results = compare.run_cv(root, TAGS, seeds=(0, 1), max_epochs=1)
    lost = set()
    for i, fold in enumerate(results):
        seen = trained[2 * i] & trained[2 * i + 1]
        for j, samples in enumerate(judged[8 * i:8 * i + 8]):  # 시드마다 학습한 단어 합성·실제, 안 쓴 단어 합성·실제
            words = set().union(*map(words_of, samples))
            if j % 4 >= 2:
                assert words <= set(fold["unseen"])
            elif j % 4 == 0 and fold["signer"] not in ("s01", "s02"):
                assert words == seen - {"w00"}  # 평가용 촬영자의 영상이 없으면 합성 평가 표본도 없다
            else:
                assert words == seen
        gone = set(TAGS) - seen - set(fold["unseen"])
        assert (fold["seen"], fold["excluded"]) == (sorted(seen), sorted(gone))
        lost |= {(fold["signer"], w) for w in gone}
    assert ("s02", "w00") in lost and ("s04", "w00") not in lost
    assert {w for _, w in lost} == {"w00", "w03"}
    compare.print_cv_report(results, (0, 1))
    lines = [x for x in capsys.readouterr().out.splitlines() if "평가에서 뺀 단어" in x]
    assert [x.split(": ")[1] for x in lines] == [", ".join(fold["excluded"]) or "없음" for fold in results]


def test_fold_without_real_pairs_stops_before_training(data_dir, monkeypatch):
    # 태그가 있는 단어가 둘뿐이면, 그중 하나를 안 쓰는 fold에는 다른 단어 쌍이 없어 실제 쌍이 0개다
    tags = {w: TAGS[w] for w in ("w00", "w09")}
    empty = [f"fold {i}/5 (평가 {fold['signer']})"
             for i, fold in enumerate(compare.cv_folds(dataset.load_index(data_dir), tags), 1)
             if set(tags) & set(fold["unseen"])]
    assert 1 <= len(empty) <= 2
    started = []
    monkeypatch.setattr(train, "fit", lambda *args, **options: started.append(1))
    with pytest.raises(ValueError, match="실제 학습 쌍이 0개") as error:
        compare.run_cv(data_dir, tags, seeds=(0,))
    assert not started and str(error.value).count("fold ") == len(empty) and all(x in str(error.value) for x in empty)


def test_report_shows_real_pair_counts(audited, capsys):
    results, log = audited
    compare.print_cv_report(results, (0,))
    lines = [x.strip() for x in capsys.readouterr().out.splitlines() if "실제 학습 쌍" in x]
    want = []
    for i in range(5):
        real = [s for s in log["fit"][3 * i + 1][0] if s["kind"] in dataset.REAL_KINDS]
        same = sum(s["user_word"] == s["word_id"] for s in real)
        words = len({s["user_word"] for s in real})
        assert same and words
        want.append(f"seed=0 실제 학습 쌍: 같은 단어 {same}쌍, 다른 단어 {len(real) - same}쌍, 실제 쌍이 들어간 단어 {words}개")
    assert lines == want


def test_report_shows_how_many_signers_were_computed(audited, capsys):
    results = copy.deepcopy(audited[0])
    for m in results[1]["groups"]["real", "seen"]["metrics"]:  # s02만 수형 correct 쌍이 없다
        m["shape", "A"] = metrics(1, 1, 0, 0)
    compare.print_cv_report(results, (0,))
    text = capsys.readouterr().out
    assert "5명 기준" not in text
    lines = text.splitlines()
    start = lines.index("[학습한 단어, 실제] 수형")
    assert lines[start + 1].split()[-1] == "n"
    # 균형 정확도와 오경보율은 4명, 검출률은 5명. 칸은 모델 이름, 촬영자 5명, mean, min, max, n
    rows = [x.split() for x in lines[start + 4:start + 19] if x.split()[0] == "A"]
    assert [(r[2] == "-", r[9]) for r in rows] == [(True, "4/5"), (False, "5/5"), (True, "4/5")]
