"""팀 촬영본 평가 테스트. 촬영 JSON과 시범은 모두 가짜 좌표, 모델은 출력을 정해 둔 것이다."""
import itertools
import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="ml/requirements-train.txt를 설치해야 돌아감")
pytest.importorskip("pydantic", reason="server/requirements.txt를 설치해야 돌아감")

from eval import filmed  # noqa: E402
from judge.preprocess import RESAMPLE_T  # noqa: E402
from model_b import dataset, train  # noqa: E402
from model_b.inputs import make_input  # noqa: E402
from model_b.model import ModelB  # noqa: E402
from synth import H, W, make_body, make_hand, make_sign  # noqa: E402

judging = filmed.judging
WORDS = {"w01": {}, "w02": {}}  # w02는 시범이 없다
HEADER = "file,signer,shape_label,position_label\n"


def moved(dx):
    """시범(make_sign의 기본 동작)에서 옆으로 dx만큼 옮긴 동작. 어깨 너비가 0.25라 수위 거리는 dx / 0.25."""
    return make_sign(path=lambda t: (0.45 - 0.05 * t + dx, 0.45 - 0.1 * t))


IDLE = {"hands": [], "body": make_body()}
GOOD = make_sign()
BENT = make_sign(bend=0.8)
FAR = moved(0.2)
UNCERTAIN = moved(0.082)  # 거리 약 0.328, 임계값 0.317의 ±10% 안


LEFT = make_sign(hand="l", path=lambda t: (0.55 + 0.05 * t, 0.45 - 0.1 * t))


def both_hands(frames):
    """오른손 동작에 내리고 있는 왼손도 보이게 한다 (make_body의 왼손목 위치)."""
    return [{**f, "hands": [*f["hands"], {"points": make_hand((0.625, 0.6)), "score": 0.95}]} for f in frames]


STARTS = itertools.count()


def request(frames, word="w01"):
    """부를 때마다 시작 시각(판정에는 안 쓰임)이 달라서, 같은 동작이어도 다른 촬영이다."""
    start = next(STARTS)
    frames = [{"t": start + i * 33, **f} for i, f in enumerate(frames)]
    return {"word_id": word, "session_id": "test", "capture": {"fps": 30, "width": W, "height": H, "frames": frames}}


def set_reference(frames):
    (judging.REFERENCE_DIR / "w01.json").write_text(
        json.dumps({"width": W, "height": H, "frames": frames}), encoding="utf-8")
    judging.load_reference.cache_clear()


@pytest.fixture(autouse=True)
def references(monkeypatch, tmp_path):
    folder = tmp_path / "references"
    folder.mkdir()
    monkeypatch.setattr(judging, "REFERENCE_DIR", folder)
    set_reference(GOOD)
    yield
    judging.load_reference.cache_clear()


def fixed_model(shape=1.0, position=-1.0):
    """입력과 상관없이 정해진 로짓을 내는 모델. 기본은 수형 wrong, 수위 correct."""
    raw = judging.load_reference("w01")
    side = dataset._model_input(raw)
    model = ModelB(make_input({"user": side, "ref": side, "hands": [1]}, "diff").shape[0])
    with torch.no_grad():
        model.head[1].weight.zero_()
        model.head[1].bias.copy_(torch.tensor([shape, position]))
    return model


def save_model(path, model, **changes):
    torch.save({"input": "diff", "seed": 0, "elements": train.ELEMENTS, "state_dict": model.state_dict(), **changes}, path)
    return path


@pytest.fixture
def b_samples(monkeypatch):
    """모델 B가 받은 표본을 순서대로 모은다."""
    seen, predict = [], train.predict
    monkeypatch.setattr(train, "predict", lambda model, samples, mode: seen.extend(samples) or predict(model, samples, mode))
    return seen


def assert_same_side(actual, frames):
    """B의 한쪽 입력이 이 동작을 전처리해 재표본화한 것과 같다."""
    want = dataset._model_input(judging.preprocess_sequence(frames, W, H))
    assert actual.keys() == want.keys()
    for name, array in want.items():
        np.testing.assert_array_equal(actual[name], array)


@pytest.fixture
def captures(tmp_path):
    folder = tmp_path / "captures"
    folder.mkdir()
    return folder


def write(folder, name, body):
    (folder / name).write_text(body if isinstance(body, str) else json.dumps(body), encoding="utf-8")


def judge_one(path):
    capture, reason = filmed.read_request(path)
    assert reason is None
    return filmed.judge_request(capture, fixed_model(), WORDS)


def write_csv(folder, *rows, encoding="utf-8"):
    path = folder / "labels.csv"
    path.write_bytes((HEADER + "\n".join(rows) + "\n").encode(encoding))
    return path


@pytest.mark.parametrize("frames", [GOOD, BENT, FAR, UNCERTAIN, GOOD[:5]])
def test_a_is_the_server_judgement(captures, frames):
    body = request(frames)
    write(captures, "x.json", body)
    served = judging.judge_capture("w01", filmed.JudgeRequest.model_validate(body).capture)
    got = judge_one(captures / "x.json")
    assert got["hold"] == served["hold_reason"]
    assert got["A"] == {e: served[e]["verdict"] for e in filmed.ELEMENTS}
    if served["hold_reason"] is None:  # 보류가 아니면 보류를 꺼도 판정이 같다 (임계값이 서버와 같음)
        assert got["A_binary"] == got["A"]


@pytest.fixture
def mixed_records(captures, tmp_path):
    """라벨과 보류가 섞인 촬영본 6개를 수형은 늘 wrong, 수위는 늘 correct라고 하는 모델로 판정한 것."""
    for name, frames in {"good": GOOD, "good2": GOOD, "bent": BENT, "far": FAR, "near": UNCERTAIN, "short": GOOD[:5]}.items():
        write(captures, f"{name}.json", request(frames))
    labels = filmed.read_labels(write_csv(
        tmp_path, "good.json,a,correct,correct", "good2.json,b,correct,", "bent.json,a,wrong,correct",
        "far.json,a,correct,wrong", "near.json,b,correct,wrong", "short.json,a,correct,correct"))
    return filmed.judge_folder(captures, labels, fixed_model(), WORDS)


def test_rates_denominators_and_common_samples(mixed_records):
    records = mixed_records
    judged, holds = filmed.hold_counts(records)
    assert judged == 6 and holds == {"UNCERTAIN": 1, "TOO_FEW_FRAMES": 1}

    def rates(result, element, model):
        m = result["metrics"][element, model]
        return [(m[k]["numerator"], m[k]["denominator"]) for k in ("detection_rate", "false_alarm_rate")]

    served = filmed.compare(records, uncertain=False)
    assert [r["file"] for r in served["used"]] == ["bent.json", "far.json", "good.json", "good2.json"]
    assert served["skipped"] == {"A 보류 UNCERTAIN": ["near.json"], "A 보류 TOO_FEW_FRAMES": ["short.json"]}
    assert rates(served, "shape", "A") == [(1, 1), (0, 3)]
    assert rates(served, "shape", "B") == [(1, 1), (3, 3)]  # 수형은 늘 wrong이라고 하는 모델
    assert rates(served, "position", "A") == [(1, 1), (0, 2)]  # good2는 수위 라벨이 빈칸
    assert rates(served, "position", "B") == [(0, 1), (0, 2)]
    assert train.balanced_accuracy(served["metrics"]["shape", "B"]) == 0.5

    both = filmed.compare(records, uncertain=True)
    assert len(both["used"]) == 5 and both["skipped"] == {"A 보류 TOO_FEW_FRAMES": ["short.json"]}
    # near는 수위 거리만 임계값보다 크다. 보류를 끄면 수위만 wrong이고 수형은 correct여야 한다
    assert rates(both, "position", "A") == [(2, 2), (0, 2)]
    assert rates(both, "shape", "A") == [(1, 1), (0, 4)]
    for result in (served, both):
        for e in filmed.ELEMENTS:
            a, b = rates(result, e, "A"), rates(result, e, "B")
            assert [d for _, d in a] == [d for _, d in b]


def judge_by_motion(model, samples, mode):
    """모델 대신 쓰는 대역. 표본마다 시범과의 차이를 재서 판정하므로 파일마다 결과가 다르다."""
    def far(sample, name, limit):
        gap = np.linalg.norm(sample["user"][name][:, 1] - sample["ref"][name][:, 1], axis=-1).mean()
        return "wrong" if gap > limit else "correct"

    return {"shape": [far(s, "hand_shape", 0.1) for s in samples], "position": [far(s, "position", 0.5) for s in samples]}


def test_b_verdicts_stay_with_their_files(captures, tmp_path, monkeypatch):
    monkeypatch.setattr(train, "predict", judge_by_motion)
    files = {  # 이름순: (동작, 수형 라벨, 수위 라벨). 순서를 뒤집으면 두 요소 모두 분자가 달라진다
        "a": (GOOD, "correct", "correct"), "b": (GOOD, "correct", "correct"), "c": (GOOD, "correct", "correct"),
        "d": (UNCERTAIN, "correct", "wrong"),  # B 대역은 수위 오류를 놓친다
        "e": (BENT, "wrong", "correct"), "f": (FAR, "correct", "wrong"), "g": (FAR, "correct", "wrong"),
    }
    for name, (frames, _, _) in files.items():
        write(captures, f"{name}.json", request(frames))
    labels = filmed.read_labels(write_csv(tmp_path, *(f"{n}.json,a,{s},{p}" for n, (_, s, p) in files.items())))
    records = filmed.judge_folder(captures, labels, None, WORDS)

    def b_rates(uncertain):
        metrics = filmed.compare(records, uncertain=uncertain)["metrics"]
        return {(e, k): (metrics[e, "B"][k]["numerator"], metrics[e, "B"][k]["denominator"])
                for e in filmed.ELEMENTS for k in ("detection_rate", "false_alarm_rate")}

    assert b_rates(False) == {("shape", "detection_rate"): (1, 1), ("shape", "false_alarm_rate"): (0, 5),
                              ("position", "detection_rate"): (2, 2), ("position", "false_alarm_rate"): (0, 4)}
    assert b_rates(True) == {("shape", "detection_rate"): (1, 1), ("shape", "false_alarm_rate"): (0, 6),
                             ("position", "detection_rate"): (2, 3), ("position", "false_alarm_rate"): (0, 4)}


def test_b_is_predicted_with_diff_input(captures, monkeypatch):
    modes, predict = [], train.predict
    monkeypatch.setattr(train, "predict", lambda model, samples, mode: modes.append(mode) or predict(model, samples, mode))
    write(captures, "x.json", request(GOOD))
    judge_one(captures / "x.json")
    assert modes == ["diff"]  # user_only와 ref_only도 채널 수가 같아서 잘못 넣어도 오류가 나지 않는다


@pytest.mark.parametrize("element, below, above", [
    ("shape", make_sign(bend=0.134), make_sign(bend=0.149)),
    ("position", moved(0.0753), moved(0.0832)),
])
def test_binary_a_uses_the_threshold_of_each_element(captures, tmp_path, element, below, above):
    """표 2의 A: 임계값 바로 아래는 correct, 바로 위는 wrong."""
    write(captures, "below.json", request(below))
    write(captures, "above.json", request(above))
    wrong = ",".join("wrong" if e == element else "correct" for e in filmed.ELEMENTS)
    labels = filmed.read_labels(write_csv(tmp_path, "below.json,a,correct,correct", f"above.json,a,{wrong}"))
    records = filmed.judge_folder(captures, labels, fixed_model(), WORDS)
    assert [r["hold"] for r in records] == ["UNCERTAIN"] * 2  # 둘 다 임계값의 ±10% 안
    assert filmed.compare(records, uncertain=False)["used"] == []
    metrics = filmed.compare(records, uncertain=True)["metrics"]
    for e in filmed.ELEMENTS:
        m = metrics[e, "A"]
        got = [(m[k]["numerator"], m[k]["denominator"]) for k in ("detection_rate", "false_alarm_rate")]
        assert got == ([(1, 1), (0, 1)] if e == element else [(0, 0), (0, 2)])


def test_resaved_capture_is_used_once(captures, tmp_path):
    body = request(GOOD)
    write(captures, "b.json", body)
    write(captures, "a.json", {**body, "session_id": "다른 값"})
    write(captures, "c.json", body)
    write(captures, "other_word.json", {**body, "word_id": "w02"})
    write(captures, "other_take.json", request(GOOD))
    names = ("a", "b", "c", "other_word", "other_take")
    labels = filmed.read_labels(write_csv(tmp_path, *(f"{n}.json,a,correct,correct" for n in names)))
    records = filmed.judge_folder(captures, labels, fixed_model(), WORDS)
    for uncertain in (False, True):
        result = filmed.compare(records, uncertain=uncertain)
        assert [r["file"] for r in result["used"]] == ["a.json", "other_take.json"]
        assert result["skipped"] == {"같은 촬영을 다시 저장한 파일": ["b.json", "c.json"], "시범이 없는 단어": ["other_word.json"]}
    assert "같은 촬영을 다시 저장한 파일 2개: b.json, c.json" in filmed.format_report(records, {"input": "diff"})


@pytest.mark.parametrize("second", ["b,correct,correct", "a,wrong,correct", "a,correct,", "a,,"])
def test_resaved_capture_with_other_labels_is_error(captures, tmp_path, capsys, second):
    body = request(GOOD)
    write(captures, "x1.json", body)
    write(captures, "x2.json", body)
    path = write_csv(tmp_path, "x1.json,a,correct,correct", f"x2.json,{second}")
    with pytest.raises(ValueError, match="다름: x1.json, x2.json"):
        filmed.judge_folder(captures, filmed.read_labels(path), fixed_model(), WORDS)
    with pytest.raises(SystemExit):
        filmed.main(["--captures", str(captures), "--labels", str(path),
                     "--model", str(save_model(tmp_path / "b.pt", fixed_model()))])
    assert "x1.json, x2.json" in capsys.readouterr().err


def test_report_lines(mixed_records):
    report = filmed.format_report(mixed_records, {"input": "diff", "seed": 0})
    first, second = (part.splitlines()[1:] for part in report.split("\n\n[")[1:])
    assert first == [
        "비교한 표본 4개 (촬영자별 a 3, b 1)",
        "뺀 표본 2개",
        "  A 보류 TOO_FEW_FRAMES 1개: short.json",
        "  A 보류 UNCERTAIN 1개: near.json",
        "사용자와 시범의 손이 다른 표본 (빼지 않고 시범의 손만 판정) 0개",
        "수형",
        "  A: 검출률 100.0% (1/1), 오경보율 0.0% (0/3), 균형 정확도 100.0%",
        "  B: 검출률 100.0% (1/1), 오경보율 100.0% (3/3), 균형 정확도 50.0%",  # 일반 정확도는 25%
        "수위",
        "  라벨이 빈칸이라 뺀 표본 1개: good2.json",
        "  A: 검출률 100.0% (1/1), 오경보율 0.0% (0/2), 균형 정확도 100.0%",
        "  B: 검출률 0.0% (0/1), 오경보율 0.0% (0/2), 균형 정확도 50.0%",  # 일반 정확도는 66.7%
    ]
    assert second[:3] == ["비교한 표본 5개 (촬영자별 a 3, b 2)", "뺀 표본 1개", "  A 보류 TOO_FEW_FRAMES 1개: short.json"]
    assert "  A: 검출률 100.0% (1/1), 오경보율 0.0% (0/4), 균형 정확도 100.0%" in second
    assert "  B: 검출률 0.0% (0/2), 오경보율 0.0% (0/2), 균형 정확도 50.0%" in second


@pytest.mark.parametrize("reference, frames, hands", [
    (GOOD, BENT[:25], [1]),
    (LEFT, LEFT[:25], [0]),
    (both_hands(GOOD), both_hands(BENT[:25]), [0, 1]),
])
def test_b_gets_user_reference_and_reference_hands(captures, b_samples, reference, frames, hands):
    set_reference(reference)
    write(captures, "x.json", request(frames))
    got = judge_one(captures / "x.json")
    [sample] = b_samples
    assert sample["hands"] == hands and got["hands_differ"] is False
    assert_same_side(sample["user"], frames)
    assert_same_side(sample["ref"], reference)
    assert got["B"] == {"shape": "wrong", "position": "correct"}


def test_different_hands_are_compared_with_reference_hands(captures, tmp_path, b_samples):
    write(captures, "both.json", request(both_hands(GOOD)))
    write(captures, "late.json", request([IDLE] * 40 + GOOD + [IDLE] * 40))  # 쉬는 시간 때문에 손이 다르다고 하지 않는다
    labels = filmed.read_labels(write_csv(tmp_path, "both.json,a,correct,correct", "late.json,a,correct,correct"))
    records = filmed.judge_folder(captures, labels, fixed_model(), WORDS)
    assert [s["hands"] for s in b_samples] == [[1], [1]]
    assert [s["user_hands"] for s in b_samples] == [[0, 1], [1]]
    for uncertain in (False, True):
        assert len(filmed.compare(records, uncertain=uncertain)["used"]) == 2
    report = filmed.format_report(records, {"input": "diff"})
    assert report.count("사용자와 시범의 손이 다른 표본 (빼지 않고 시범의 손만 판정) 1개: both.json\n") == 2


def test_unreadable_file_does_not_stop_the_rest(captures, tmp_path, monkeypatch):
    for name in ("a", "locked", "z"):
        write(captures, f"{name}.json", request(GOOD))
    (captures / "folder.json").mkdir()
    write(captures, "deep.json", "[" * 200_000)
    read_text = Path.read_text

    def locked(self, *args, **kwargs):
        if self.name == "locked.json":
            raise PermissionError(13, "Permission denied")
        return read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", locked)
    labels = filmed.read_labels(write_csv(tmp_path, *(f"{n}.json,a,correct,correct" for n in ("a", "locked", "z", "deep"))))
    result = filmed.compare(filmed.judge_folder(captures, labels, fixed_model(), WORDS), uncertain=False)
    assert [r["file"] for r in result["used"]] == ["a.json", "z.json"]
    assert result["skipped"] == {"파일을 읽지 못함 (PermissionError)": ["locked.json"],
                                 "앱에서 저장한 촬영 JSON이 아님": ["deep.json"]}


def test_every_skipped_file_has_a_reason(captures, tmp_path, monkeypatch):
    write(captures, "broken.json", "{")
    write(captures, "nan.json", json.dumps(request(GOOD)).replace("0.95", "NaN"))
    write(captures, "other.json", {"frames": []})
    write(captures, "unknown.json", request(GOOD, "../w01"))
    write(captures, "noref.json", request(GOOD, "w02"))
    write(captures, "nolabel.json", request(GOOD))
    write(captures, "blank.json", request(GOOD))
    write(captures, "overlap.json", request(GOOD))
    labels = filmed.read_labels(write_csv(tmp_path, *(f"{n}.json,a,correct,correct" for n in (
        "broken", "nan", "other", "unknown", "noref", "gone", "overlap")), "blank.json,a,,"))
    monkeypatch.setattr(filmed, "_enough_overlap", lambda *_: False)
    records = filmed.judge_folder(captures, labels, fixed_model(), WORDS)
    for uncertain in (False, True):
        result = filmed.compare(records, uncertain=uncertain)
        assert result["used"] == [] and result["skipped"] == {
            "앱에서 저장한 촬영 JSON이 아님": ["broken.json", "nan.json", "other.json"],
            "단어 목록에 없는 word_id": ["unknown.json"], "시범이 없는 단어": ["noref.json"],
            "라벨 CSV에 없는 파일": ["nolabel.json"], "촬영 폴더에 없는 파일": ["gone.json"],
            "라벨이 모두 빈칸": ["blank.json"], "B 입력에서 시범과 겹치는 프레임이 부족함": ["overlap.json"]}
    assert filmed.hold_counts(records) == (1, {})
    assert "검출률 - (0/0)" in filmed.format_report(records, {"input": "diff"})


def test_b_ignores_time_before_and_after_the_sign(captures, b_samples):
    write(captures, "a.json", request(GOOD))
    write(captures, "b.json", request([IDLE] * 40 + GOOD + [IDLE] * 40))
    a, b = (judge_one(captures / f"{n}.json") for n in "ab")
    assert a["hold"] is b["hold"] is None and a["B"] == b["B"]
    plain, padded = (make_input(s, "diff") for s in b_samples)
    assert (plain == padded).all() and plain.shape[1] == RESAMPLE_T


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "cp949"])
def test_labels_from_excel(tmp_path, encoding):
    path = write_csv(tmp_path, "a.json,최민기, Correct ,", ",,,", "b.json,,WRONG,wrong", encoding=encoding)
    assert filmed.read_labels(path) == {
        "a.json": {"signer": "최민기", "labels": {"shape": "correct"}},
        "b.json": {"signer": "", "labels": {"shape": "wrong", "position": "wrong"}}}


@pytest.mark.parametrize("signer, memo, without_bom", [("최민기", "손목을 90°로 꺾음", "읽음"), ("민기", "90°", "오류")])
def test_symbols_in_korean_csv(signer, memo, without_bom):
    text = f"file,signer,shape_label,position_label,메모\na.json,{signer},wrong,,{memo}\n"
    for encoding in ("utf-8-sig", "cp949"):
        assert filmed._decode(text.encode(encoding)) == text
    try:  # BOM 없는 UTF-8은 오류일 수 있지만, 다른 글자로 읽히면 안 된다
        assert filmed._decode(text.encode("utf-8")) == text
        result = "읽음"
    except ValueError:
        result = "오류"
    assert result == without_bom  # 두 경우를 모두 확인하는지


@pytest.mark.parametrize("row, encoding", [
    ("a.json,철,wrong,", "cp949"),  # UTF-8로는 "ö"
    ("철.json,\uf9e1경남,wrong,", "cp949"),  # 호환용 한자 李. UTF-8로는 "ö.json,찰泲"
    ("a.json,José,wrong,", "utf-8"),  # CP949로는 "Jos챕"
])
def test_ambiguous_encoding_is_error(tmp_path, row, encoding):
    data = row.encode(encoding)
    assert data.decode("utf-8") != data.decode("cp949")
    with pytest.raises(ValueError, match=r"서로 다름.*CSV UTF-8\(쉼표로 분리\)"):
        filmed.read_labels(write_csv(tmp_path, row, encoding=encoding))
    name, signer = row.split(",")[:2]
    path = write_csv(tmp_path, row, encoding="utf-8-sig")  # BOM이 있으면 UTF-8이 확실하다
    assert filmed.read_labels(path)[name]["signer"] == signer


@pytest.mark.parametrize("names, encoding", [
    (["Иван", "Δx"], "utf-8"),
    (["최민기", "이승혜", "이서현", "최재혁"], "cp949"),
])
def test_names_without_bom(tmp_path, names, encoding):
    for group in ([n] for n in names), [names]:  # 한 명씩, 모두 함께
        for signers in group:
            path = write_csv(tmp_path, *(f"{i}.json,{n},wrong," for i, n in enumerate(signers)), encoding=encoding)
            assert [v["signer"] for v in filmed.read_labels(path).values()] == signers


def test_unknown_encoding_is_error(tmp_path):
    for data in (b"\xff\xff", b"\xef\xbb\xbf\xff"):
        (tmp_path / "labels.csv").write_bytes(data)
        with pytest.raises(ValueError, match="읽을 수 없는 글자"):
            filmed.read_labels(tmp_path / "labels.csv")


def test_empty_columns_at_the_end_and_blank_lines_are_allowed(tmp_path):
    path = tmp_path / "labels.csv"
    path.write_text("\nfile,signer,shape_label,position_label,memo,,\n\na.json,a,wrong,,,,,,\n,,,\nb.json,b,,wrong,메모\n",
                    encoding="utf-8-sig")
    assert filmed.read_labels(path) == {"a.json": {"signer": "a", "labels": {"shape": "wrong"}},
                                        "b.json": {"signer": "b", "labels": {"position": "wrong"}}}


@pytest.mark.parametrize("text, message", [
    ("file,signer,shape_label,position_label,shape_label\n", "1번째 줄: 같은 열이 두 번 있음: shape_label"),
    (HEADER + "a.json,a,wrong,correct\n\nb.json,a,wrong,correct,x\n", "4번째 줄: 칸이 5개인데 헤더는 4개"),
    (HEADER + "a.json,a,wrong\n", "2번째 줄: 칸이 3개인데 헤더는 4개"),
    (HEADER + 'a.json,"a,wrong,correct\nb.json,a,wrong,correct\n', "2번째 줄: CSV 형식이 아님"),
    ("", "1번째 줄: 없는 열"),
])
def test_wrong_csv_shape_is_error_with_line(tmp_path, text, message):
    (tmp_path / "labels.csv").write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        filmed.read_labels(tmp_path / "labels.csv")


@pytest.mark.parametrize("rows, message", [
    (["a.json,a,ok,correct"], "2번째 줄: shape_label"),
    (["a.json,a,wrong,", "a.json,a,correct,"], "두 번"),
    ([",a,wrong,"], "file이 비어"),
])
def test_bad_labels_are_errors(tmp_path, rows, message):
    with pytest.raises(ValueError, match=message):
        filmed.read_labels(write_csv(tmp_path, *rows))


def test_missing_label_column_is_error(tmp_path):
    (tmp_path / "labels.csv").write_text("file,shape_label\na.json,wrong\n", encoding="utf-8")
    with pytest.raises(ValueError, match="signer, position_label"):
        filmed.read_labels(tmp_path / "labels.csv")


def test_only_diff_model_files_are_loaded(tmp_path):
    model = fixed_model()
    loaded, saved = filmed.load_model(save_model(tmp_path / "ok.pt", model))
    assert saved["seed"] == 0
    assert all(torch.equal(v, loaded.state_dict()[k]) for k, v in model.state_dict().items())
    with pytest.raises(ValueError, match="diff 모델이 아님"):
        filmed.load_model(save_model(tmp_path / "pair.pt", model, input="pair"))
    with pytest.raises(ValueError, match="출력 순서"):
        filmed.load_model(save_model(tmp_path / "order.pt", model, elements=("position", "shape")))
    (tmp_path / "text.pt").write_text("모델이 아님", encoding="utf-8")
    torch.save([1, 2], tmp_path / "list.pt")
    for name in ("text.pt", "list.pt"):
        with pytest.raises(ValueError, match="모델 파일이 아님"):
            filmed.load_model(tmp_path / name)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_model_with_broken_weights_is_error(tmp_path, value):
    model = fixed_model()
    with torch.no_grad():
        model.conv[2].weight[0, 0, 0] = value
    with pytest.raises(ValueError, match="NaN이나 무한대"):
        filmed.load_model(save_model(tmp_path / "broken.pt", model))


def test_command_line(captures, tmp_path, capsys):
    write(captures, "w01_a.json", request(GOOD))
    write(captures, "w01_b.json", request(UNCERTAIN))
    labels = write_csv(tmp_path, "w01_a.json,a,correct,correct", "w01_b.json,a,correct,wrong")
    model = save_model(tmp_path / "b.pt", fixed_model())
    filmed.main(["--captures", str(captures), "--labels", str(labels), "--model", str(model)])
    out = capsys.readouterr().out
    assert "A 보류 1/2개" in out and "UNCERTAIN 1개" in out and "A 보류 UNCERTAIN 1개: w01_b.json" in out
    assert "비교한 표본 1개 (촬영자별 a 1)" in out and "비교한 표본 2개 (촬영자별 a 2)" in out
    with pytest.raises(SystemExit):
        filmed.main(["--captures", str(captures / "none"), "--labels", str(labels), "--model", str(model)])
    assert "촬영 폴더가 없음" in capsys.readouterr().err
