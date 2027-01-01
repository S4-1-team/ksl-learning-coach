"""팀 촬영본 평가 테스트. 촬영 JSON과 시범은 모두 가짜 좌표, 모델은 출력을 정해 둔 것이다."""
import json

import pytest

torch = pytest.importorskip("torch", reason="ml/requirements-train.txt를 설치해야 돌아감")
pytest.importorskip("pydantic", reason="server/requirements.txt를 설치해야 돌아감")

from eval import filmed  # noqa: E402
from judge.preprocess import RESAMPLE_T  # noqa: E402
from model_b import dataset, train  # noqa: E402
from model_b.inputs import make_input  # noqa: E402
from model_b.model import ModelB  # noqa: E402
from synth import H, W, make_body, make_sign  # noqa: E402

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


def request(frames, word="w01"):
    frames = [{"t": i * 33, **f} for i, f in enumerate(frames)]
    return {"word_id": word, "session_id": "test", "capture": {"fps": 30, "width": W, "height": H, "frames": frames}}


@pytest.fixture(autouse=True)
def references(monkeypatch, tmp_path):
    folder = tmp_path / "references"
    folder.mkdir()
    (folder / "w01.json").write_text(json.dumps({"width": W, "height": H, "frames": GOOD}), encoding="utf-8")
    monkeypatch.setattr(judging, "REFERENCE_DIR", folder)
    judging.load_reference.cache_clear()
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
def captures(tmp_path):
    folder = tmp_path / "captures"
    folder.mkdir()
    return folder


def write(folder, name, body):
    (folder / name).write_text(body if isinstance(body, str) else json.dumps(body), encoding="utf-8")


def write_csv(folder, *rows, encoding="utf-8"):
    path = folder / "labels.csv"
    path.write_bytes((HEADER + "\n".join(rows) + "\n").encode(encoding))
    return path


@pytest.mark.parametrize("frames", [GOOD, BENT, FAR, UNCERTAIN, GOOD[:5]])
def test_a_is_the_server_judgement(captures, frames):
    body = request(frames)
    write(captures, "x.json", body)
    served = judging.judge_capture("w01", filmed.JudgeRequest.model_validate(body).capture)
    got = filmed.judge_file(captures / "x.json", fixed_model(), WORDS)
    assert got["hold"] == served["hold_reason"]
    assert got["A"] == {e: served[e]["verdict"] for e in filmed.ELEMENTS}
    if served["hold_reason"] is None:  # 보류가 아니면 보류를 꺼도 판정이 같다 (임계값이 서버와 같음)
        assert got["A_binary"] == got["A"]


def test_rates_denominators_and_common_samples(captures, tmp_path):
    for name, frames in {"good": GOOD, "good2": GOOD, "bent": BENT, "far": FAR, "near": UNCERTAIN, "short": GOOD[:5]}.items():
        write(captures, f"{name}.json", request(frames))
    labels = filmed.read_labels(write_csv(
        tmp_path, "good.json,a,correct,correct", "good2.json,b,correct,", "bent.json,a,wrong,correct",
        "far.json,a,correct,wrong", "near.json,b,correct,wrong", "short.json,a,correct,correct"))
    records = filmed.judge_folder(captures, labels, fixed_model(), WORDS)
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
    assert rates(both, "position", "A") == [(2, 2), (0, 2)]  # 거리가 임계값보다 커서 보류 없이는 wrong
    for result in (served, both):
        for e in filmed.ELEMENTS:
            a, b = rates(result, e, "A"), rates(result, e, "B")
            assert [d for _, d in a] == [d for _, d in b]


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


def test_b_ignores_time_before_and_after_the_sign(captures, monkeypatch):
    seen = []
    predict = train.predict
    monkeypatch.setattr(train, "predict", lambda model, samples, mode: seen.extend(samples) or predict(model, samples, mode))
    write(captures, "a.json", request(GOOD))
    write(captures, "b.json", request([IDLE] * 40 + GOOD + [IDLE] * 40))
    a, b = (filmed.judge_file(captures / f"{n}.json", fixed_model(), WORDS) for n in "ab")
    assert a["hold"] is b["hold"] is None and a["B"] == b["B"]
    plain, padded = (make_input(s, "diff") for s in seen)
    assert (plain == padded).all() and plain.shape[1] == RESAMPLE_T
    assert seen[0]["hands"] == [1]


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "cp949"])
def test_labels_from_excel(tmp_path, encoding):
    path = write_csv(tmp_path, "a.json,민기, Correct ,", ",,,", "b.json,,WRONG,wrong", encoding=encoding)
    assert filmed.read_labels(path) == {
        "a.json": {"signer": "민기", "labels": {"shape": "correct"}},
        "b.json": {"signer": "", "labels": {"shape": "wrong", "position": "wrong"}}}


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
