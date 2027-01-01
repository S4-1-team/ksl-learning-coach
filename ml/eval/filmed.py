"""팀 촬영본(맞는 동작 / 일부러 틀린 동작)을 기준선 A와 모델 B로 판정해 비교한다.

- 촬영 JSON: 앱의 "키포인트 JSON 저장"으로 받은 파일. 한 폴더에 모아 둔다 (하위 폴더는 보지 않음)
- 라벨 CSV: file, signer, shape_label, position_label. 라벨은 correct 또는 wrong, 모르면 빈칸
- 라벨 CSV는 엑셀의 "CSV UTF-8(쉼표로 분리)"로 저장한다. CP949도 읽지만, UTF-8과 구별할 수 없으면 오류로 멈춘다
- word_id와 capture가 같은 파일(같은 촬영을 다시 저장한 것, session_id만 다름)은 이름순으로 첫 파일만 쓴다.
  촬영자나 라벨이 서로 다르면 어느 쪽이 맞는지 알 수 없으므로 오류로 멈춘다
- 시범은 server/app/references, 단어는 JSON의 word_id
- A는 서버의 judge_capture()를 그대로 부른다. 요청 형식 검사, 전처리, 임계값이 모두 서버와 같다
- B에는 판정하는 손이 처음 보인 프레임부터 마지막으로 보인 프레임까지만 넣는다. 5초 촬영에는 손을 올리기 전과
  내린 뒤가 섞이는데, 학습 데이터(AI Hub)와 시범은 동작 구간만 잘라 둔 것이기 때문이다
- 서버의 A처럼 시범에서 보이는 손만 판정한다. 그래서 사용자에게 보이는 손(active_hands, 위의 동작 구간 기준)이
  시범과 달라도 빼지 않고 그대로 비교한다. 단, B는 두 손이 같은 쌍으로만 학습했으므로 학습 때는 없던 조건이다.
  표마다 이런 표본의 개수와 파일 이름을 출력한다
- 표는 두 개다. 표마다 A와 B가 같은 표본을 쓰고, 뺀 표본은 이유와 함께 출력한다
    1. A가 서비스처럼 보류하지 않은 표본
    2. 1에 UNCERTAIN(임계값 근처)을 더한 표본. A는 보류를 끄고 임계값만으로 맞음/틀림을 정한다.
       1만 보면 A가 어려워한 표본이 빠져 A에 유리할 수 있다

준비: pip install -r server/requirements.txt -r ml/requirements-train.txt
실행 (프로젝트 맨 위 폴더에서):
    python ml/eval/filmed.py --captures 촬영폴더 --labels 라벨.csv --model model_b.pt
촬영 JSON, 라벨 CSV, 모델 파일은 저장소에 올리지 않는다.
"""
import argparse
import codecs
import csv
import hashlib
import io
import json
import pickle
import sys
from collections import Counter
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
for folder in (ROOT, ROOT / "ml"):  # server 패키지와 ml 안의 패키지를 모두 불러온다
    if str(folder) not in sys.path:
        sys.path.append(str(folder))

from eval.metrics import compute_metrics  # noqa: E402
from judge.baseline_a import DEFAULT_THRESHOLD, _sign_span, active_hands  # noqa: E402
from judge.fit import load_tags, verdicts  # noqa: E402
from model_b import train  # noqa: E402
from model_b.dataset import _enough_overlap, _model_input  # noqa: E402
from model_b.model import ModelB  # noqa: E402
from server.app import judging  # noqa: E402
from server.app.schemas import JudgeRequest  # noqa: E402

ELEMENTS = train.ELEMENTS
LABEL_COLUMNS = ("file", "signer", "shape_label", "position_label")
HOLD_REASONS = ("BODY_NOT_VISIBLE", "HAND_NOT_VISIBLE", "TOO_FEW_FRAMES", "LOW_QUALITY", "UNCERTAIN")
WORDS_FILE = ROOT / "server" / "app" / "words.json"


def _decode(data):
    """CSV 바이트 → 문자열. 엑셀의 CP949 CSV도 읽는다. 어느 쪽인지 알 수 없으면 추측하지 않고 ValueError.

    CP949 한글 2바이트가 우연히 올바른 UTF-8이면 U+0080~U+07FF 글자가 된다 ("철" → "ö"). 이때 U+0800 이상
    글자(UTF-8로 저장한 한글 등)는 나오지 않으므로, 하나라도 있으면 UTF-8이 맞다.
    """
    if data.startswith(codecs.BOM_UTF8):
        encodings = ("utf-8-sig",)
    else:
        encodings = ("utf-8", "cp949")
    for encoding in encodings:
        try:
            text = data.decode(encoding)
        except UnicodeDecodeError:
            continue
        if encoding == "utf-8" and any("\u0080" <= c <= "\u07ff" for c in text) and not any(c >= "\u0800" for c in text):
            break
        return text
    raise ValueError('라벨 CSV의 인코딩을 알 수 없음. 엑셀에서 "CSV UTF-8(쉼표로 분리)"로 다시 저장해야 함')


def _csv_rows(text):
    """완전히 빈 줄을 뺀 (줄 번호, 칸 목록). 칸의 앞뒤 공백은 지운다."""
    reader = csv.reader(io.StringIO(text, newline=""), strict=True)
    line = 1
    try:
        for row in reader:
            cells = [c.strip() for c in row]
            if any(cells):
                yield line, cells
            line = reader.line_num + 1
    except csv.Error as exc:
        raise ValueError(f"라벨 CSV {line}번째 줄: CSV 형식이 아님 ({exc})") from exc


def _drop_empty_tail(cells, size=0):
    """size칸을 넘는 부분에서 끝에 남은 빈칸을 지운다."""
    while len(cells) > size and not cells[-1]:
        cells = cells[:-1]
    return cells


def read_labels(path):
    """라벨 CSV → {파일 이름: {"signer", "labels": {요소: 정답}}}. 빈칸인 요소는 labels에 없다."""
    rows = _csv_rows(_decode(Path(path).read_bytes()))
    line, header = next(rows, (1, []))
    header = _drop_empty_tail(header)
    repeated = [c or "(빈 이름)" for c, n in Counter(header).items() if n > 1]
    if repeated:
        raise ValueError(f"라벨 CSV {line}번째 줄: 같은 열이 두 번 있음: {', '.join(repeated)}")
    lost = [c for c in LABEL_COLUMNS if c not in header]
    if lost:
        raise ValueError(f"라벨 CSV {line}번째 줄: 없는 열: {', '.join(lost)}")
    out = {}
    for line, cells in rows:
        cells = _drop_empty_tail(cells, len(header))
        if len(cells) != len(header):
            raise ValueError(f"라벨 CSV {line}번째 줄: 칸이 {len(cells)}개인데 헤더는 {len(header)}개임")
        values = dict(zip(header, cells))
        name = values["file"]
        if not name:
            raise ValueError(f"라벨 CSV {line}번째 줄: file이 비어 있음")
        if name in out:
            raise ValueError(f"라벨 CSV {line}번째 줄: 같은 파일이 두 번 있음: {name}")
        labels = {}
        for e in ELEMENTS:
            label = values[f"{e}_label"].lower()
            if label not in ("", "correct", "wrong"):
                raise ValueError(f"라벨 CSV {line}번째 줄: {e}_label은 correct, wrong, 빈칸 중 하나여야 함 ({label!r})")
            if label:
                labels[e] = label
        out[name] = {"signer": values["signer"], "labels": labels}
    return out


def load_model(path):
    """train.py --save로 저장한 diff 모델 → (모델, 저장된 정보)."""
    try:
        saved = torch.load(path, weights_only=True)
        if saved["input"] != "diff":
            raise ValueError(f"diff 모델이 아님 (입력 방식 {saved['input']}). train.py에 --inputs diff를 주고 학습해야 함")
        if tuple(saved["elements"]) != ELEMENTS:
            raise ValueError("모델 출력 순서가 지금 코드와 다름")
        model = ModelB(saved["state_dict"]["conv.0.weight"].shape[1])
        model.load_state_dict(saved["state_dict"])
        if not all(v.isfinite().all() for v in model.state_dict().values()):
            raise ValueError("모델 가중치에 NaN이나 무한대가 있음. 다시 학습해야 함")
    except (KeyError, TypeError, RuntimeError, EOFError, pickle.UnpicklingError) as exc:
        raise ValueError(f"train.py --save로 저장한 모델 파일이 아님 ({type(exc).__name__})") from exc
    return model, saved


def _b_sample(user, reference):
    """전처리한 두 동작 → 모델 B 표본. 학습 때의 조건만큼 겹치지 않으면 None.

    판정할 손(hands)은 시범의 손이다. user_hands는 동작 구간에서 사용자에게 보이는 손으로, 다른지 알리는 데만 쓴다.
    """
    hands = active_hands(reference)
    span = _sign_span(user["mask_raw"], hands)
    user = {k: v[span] for k, v in user.items()}
    sample = {"user": _model_input(user), "ref": _model_input(reference), "hands": hands, "user_hands": active_hands(user)}
    return sample if _enough_overlap(sample["user"], sample["ref"], hands) else None


def read_request(path):
    """촬영 JSON → (판정 요청, None). 읽을 수 없으면 (None, 이유)."""
    try:
        return JudgeRequest.model_validate(json.loads(path.read_text(encoding="utf-8"))), None
    except OSError as exc:
        return None, f"파일을 읽지 못함 ({type(exc).__name__})"
    except (ValueError, RecursionError):  # JSON, 인코딩, 형식 오류
        return None, "앱에서 저장한 촬영 JSON이 아님"


def judge_request(request, model, words):
    """판정 요청 하나 → {"skip": 판정하지 못한 이유 또는 None, "hold": A 보류 사유, "A", "A_binary", "B", "hands_differ"}.

    판정은 {요소: verdict}. A_binary는 거리를 잰 표본에만, B와 hands_differ(사용자와 시범의 손이 다름)는 B의 입력을
    만들 수 있는 표본에만 있다.
    """
    word, capture = request.word_id, request.capture
    if word not in words:  # word_id가 시범 파일 이름이 되므로 서버처럼 먼저 확인한다
        return {"skip": "단어 목록에 없는 word_id"}
    try:
        reference = judging.load_reference(word)
    except judging.ReferenceNotFound:
        return {"skip": "시범이 없는 단어"}

    served = judging.judge_capture(word, capture)
    out = {"skip": None, "word": word, "hold": served["hold_reason"], "A": {e: served[e]["verdict"] for e in ELEMENTS}}
    if out["hold"] not in (None, "UNCERTAIN"):
        return out
    # judge_capture()는 거리를 돌려주지 않아서 같은 함수로 한 번 더 잰다
    user = judging.preprocess_sequence([f.model_dump() for f in capture.frames], capture.width, capture.height)
    distance = judging.judge(user, reference)["distance"]
    out["A_binary"] = verdicts(distance, DEFAULT_THRESHOLD, hold_uncertain=False)
    sample = _b_sample(user, reference)
    if sample:
        out["B"] = {e: v[0] for e, v in train.predict(model, [sample], "diff").items()}
        out["hands_differ"] = sample["user_hands"] != sample["hands"]
    return out


def judge_folder(captures, labels, model, words):
    """폴더의 촬영 JSON과 라벨 CSV에 있는 파일을 모두 한 번씩 다룬다. → judge_request() 결과에 file, signer, labels를 더한 목록.

    같은 촬영을 다시 저장한 파일끼리 촬영자나 라벨이 다르면 ValueError.
    """
    files = {p.name: p for p in Path(captures).glob("*.json") if p.is_file()}
    records, first = [], {}  # first: 촬영 내용 → 그 내용이 처음 나온 파일 이름
    for name in sorted(files.keys() | labels.keys()):
        label = labels.get(name)
        if label is None:
            result = {"skip": "라벨 CSV에 없는 파일"}
        elif name not in files:
            result = {"skip": "촬영 폴더에 없는 파일"}
        else:
            request, reason = read_request(files[name])
            if request:
                key = request.word_id, hashlib.sha256(request.capture.model_dump_json().encode()).digest()
                same = first.setdefault(key, name)
                if labels[same] != label:
                    raise ValueError(f"같은 촬영을 다시 저장한 파일인데 촬영자나 라벨이 다름: {same}, {name}")
                if same != name:
                    reason = "같은 촬영을 다시 저장한 파일"
                elif not label["labels"]:
                    reason = "라벨이 모두 빈칸"
            result = {"skip": reason} if reason else judge_request(request, model, words)
        records.append({"file": name, **(label or {"signer": "", "labels": {}}), **result})
    return records


def compare(records, *, uncertain):
    """A와 B를 같은 표본으로 비교한다. uncertain이면 UNCERTAIN도 넣고 A는 보류 없는 판정(A_binary)을 쓴다.

    → {"used": 비교한 표본, "skipped": {이유: [파일 이름]}, "metrics": {(요소, "A"/"B"): 지표}}
    """
    used, skipped = [], {}
    for r in records:
        reason = r["skip"]
        if not reason and r["hold"] and not (uncertain and r["hold"] == "UNCERTAIN"):
            reason = f"A 보류 {r['hold']}"
        if not reason and "B" not in r:
            reason = "B 입력에서 시범과 겹치는 프레임이 부족함"
        if reason:
            skipped.setdefault(reason, []).append(r["file"])
        else:
            used.append(r)
    metrics = {}
    for e in ELEMENTS:
        known = [r for r in used if e in r["labels"]]
        for name, key in (("A", "A_binary" if uncertain else "A"), ("B", "B")):
            metrics[e, name] = compute_metrics([r["labels"][e] for r in known], [r[key][e] for r in known])
    return {"used": used, "skipped": skipped, "metrics": metrics}


def hold_counts(records):
    """A가 판정한 표본 전체의 (표본 수, 보류 사유별 개수)."""
    judged = [r for r in records if not r["skip"]]
    return len(judged), Counter(r["hold"] for r in judged if r["hold"])


def _ratio(r):
    return f"{'-' if r['value'] is None else format(r['value'], '.1%')} ({r['numerator']}/{r['denominator']})"


def _file_list(title, files):
    return f"{title} {len(files)}개" + (f": {', '.join(files)}" if files else "")


def _format_comparison(title, result):
    used, skipped = result["used"], result["skipped"]
    signers = Counter(r["signer"] or "(빈칸)" for r in used)
    lines = [f"\n[{title}]", f"비교한 표본 {len(used)}개"
             + (f" (촬영자별 {', '.join(f'{s} {n}' for s, n in sorted(signers.items()))})" if used else "")]
    lines.append(f"뺀 표본 {sum(map(len, skipped.values()))}개")
    lines += [f"  {_file_list(reason, files)}" for reason, files in sorted(skipped.items())]
    lines.append(_file_list("사용자와 시범의 손이 다른 표본 (빼지 않고 시범의 손만 판정)",
                            [r["file"] for r in used if r["hands_differ"]]))
    for e in ELEMENTS:
        lines.append(train.ELEMENT_NAMES[e])
        unknown = [r["file"] for r in used if e not in r["labels"]]
        if unknown:
            lines.append("  " + _file_list("라벨이 빈칸이라 뺀 표본", unknown))
        for name in ("A", "B"):
            m = result["metrics"][e, name]
            balanced = train.balanced_accuracy(m)
            lines.append(f"  {name}: 검출률 {_ratio(m['detection_rate'])}, 오경보율 {_ratio(m['false_alarm_rate'])}, "
                         f"균형 정확도 {'-' if balanced is None else format(balanced, '.1%')}")
    return lines


def format_report(records, saved):
    judged, holds = hold_counts(records)
    lines = [f"모델 B: 입력 방식 {saved['input']}, seed {saved.get('seed', '-')}",
             "A 임계값: " + ", ".join(f"{train.ELEMENT_NAMES[e]} {DEFAULT_THRESHOLD[e]}" for e in ELEMENTS),
             f"\nA 보류 {sum(holds.values())}/{judged}개"]
    lines += [f"  {reason} {holds[reason]}개" for reason in HOLD_REASONS]
    lines += _format_comparison("1. A가 보류하지 않은 표본 (서비스 판정)", compare(records, uncertain=False))
    lines += _format_comparison("2. UNCERTAIN 포함 (A는 보류 없이 임계값만으로 판정)", compare(records, uncertain=True))
    lines.append("\n검출률 = 틀린 동작을 틀렸다고 한 비율, 오경보율 = 맞는 동작을 틀렸다고 한 비율. -는 분모가 없는 지표.")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description="팀 촬영본으로 기준선 A와 모델 B(diff) 비교")
    ap.add_argument("--captures", type=Path, required=True, help="앱에서 저장한 촬영 JSON 폴더")
    ap.add_argument("--labels", type=Path, required=True, help="file, signer, shape_label, position_label CSV")
    ap.add_argument("--model", type=Path, required=True, help="train.py --inputs diff --save로 저장한 .pt")
    a = ap.parse_args(argv)
    if not a.captures.is_dir():
        ap.error(f"촬영 폴더가 없음: {a.captures}")
    try:
        labels = read_labels(a.labels)
        model, saved = load_model(a.model)
        records = judge_folder(a.captures, labels, model, load_tags(WORDS_FILE))
    except (OSError, ValueError) as exc:
        ap.error(str(exc))
    print(format_report(records, saved))


if __name__ == "__main__":
    main()
