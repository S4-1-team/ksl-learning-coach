"""팀 촬영본(맞는 동작 / 일부러 틀린 동작)을 기준선 A와 모델 B로 판정해 비교한다.

- 촬영 JSON: 앱의 "키포인트 JSON 저장"으로 받은 파일. 한 폴더에 모아 둔다 (하위 폴더는 보지 않음)
- 라벨 CSV: file, signer, shape_label, position_label. 라벨은 correct 또는 wrong, 모르면 빈칸
- 시범은 server/app/references, 단어는 JSON의 word_id
- A는 서버의 judge_capture()를 그대로 부른다. 요청 형식 검사, 전처리, 임계값이 모두 서버와 같다
- B에는 판정하는 손이 처음 보인 프레임부터 마지막으로 보인 프레임까지만 넣는다. 5초 촬영에는 손을 올리기 전과
  내린 뒤가 섞이는데, 학습 데이터(AI Hub)와 시범은 동작 구간만 잘라 둔 것이기 때문이다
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
import csv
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


def read_labels(path):
    """라벨 CSV → {파일 이름: {"signer", "labels": {요소: 정답}}}. 빈칸인 요소는 labels에 없다."""
    data = Path(path).read_bytes()
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = data.decode("cp949")  # 한글 윈도우 엑셀의 기본 CSV
    reader = csv.DictReader(io.StringIO(text, newline=""))
    lost = [c for c in LABEL_COLUMNS if c not in (reader.fieldnames or [])]
    if lost:
        raise ValueError(f"라벨 CSV에 없는 열: {', '.join(lost)}")
    out = {}
    for row in reader:
        values = {c: (row[c] or "").strip() for c in LABEL_COLUMNS}
        name = values["file"]
        if not any(values.values()):
            continue  # 엑셀이 남긴 빈 줄
        if not name:
            raise ValueError(f"라벨 CSV {reader.line_num}번째 줄: file이 비어 있음")
        if name in out:
            raise ValueError(f"라벨 CSV에 같은 파일이 두 번 있음: {name}")
        labels = {}
        for e in ELEMENTS:
            label = values[f"{e}_label"].lower()
            if label not in ("", "correct", "wrong"):
                raise ValueError(f"라벨 CSV {reader.line_num}번째 줄: {e}_label은 correct, wrong, 빈칸 중 하나여야 함 ({label!r})")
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
    except (KeyError, TypeError, RuntimeError, EOFError, pickle.UnpicklingError) as exc:
        raise ValueError(f"train.py --save로 저장한 모델 파일이 아님 ({type(exc).__name__})") from exc
    return model, saved


def _b_sample(user, reference):
    """전처리한 두 동작 → 모델 B 표본. 학습 때의 조건만큼 겹치지 않으면 None."""
    hands = active_hands(reference)
    span = _sign_span(user["mask_raw"], hands)
    sample = {"user": _model_input({k: v[span] for k, v in user.items()}), "ref": _model_input(reference), "hands": hands}
    return sample if _enough_overlap(sample["user"], sample["ref"], hands) else None


def judge_file(path, model, words):
    """촬영 JSON 하나 → {"skip": 판정하지 못한 이유 또는 None, "hold": A 보류 사유, "A", "A_binary", "B"}.

    판정은 {요소: verdict}. A_binary는 거리를 잰 표본에만, B는 입력을 만들 수 있는 표본에만 있다.
    """
    try:
        request = JudgeRequest.model_validate(json.loads(path.read_text(encoding="utf-8")))
    except ValueError:  # JSON, 인코딩, 형식 오류
        return {"skip": "앱에서 저장한 촬영 JSON이 아님"}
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
    return out


def judge_folder(captures, labels, model, words):
    """폴더의 촬영 JSON과 라벨 CSV에 있는 파일을 모두 한 번씩 다룬다. → judge_file() 결과에 file, signer, labels를 더한 목록."""
    files = {p.name: p for p in Path(captures).glob("*.json")}
    records = []
    for name in sorted(files.keys() | labels.keys()):
        label = labels.get(name)
        if label is None:
            result = {"skip": "라벨 CSV에 없는 파일"}
        elif name not in files:
            result = {"skip": "촬영 폴더에 없는 파일"}
        elif not label["labels"]:
            result = {"skip": "라벨이 모두 빈칸"}
        else:
            result = judge_file(files[name], model, words)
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


def _format_comparison(title, result):
    used, skipped = result["used"], result["skipped"]
    signers = Counter(r["signer"] or "(빈칸)" for r in used)
    lines = [f"\n[{title}]", f"비교한 표본 {len(used)}개"
             + (f" (촬영자별 {', '.join(f'{s} {n}' for s, n in sorted(signers.items()))})" if used else "")]
    lines.append(f"뺀 표본 {sum(map(len, skipped.values()))}개")
    lines += [f"  {reason} {len(files)}개: {', '.join(files)}" for reason, files in sorted(skipped.items())]
    for e in ELEMENTS:
        unknown = sum(e not in r["labels"] for r in used)
        lines.append(f"{train.ELEMENT_NAMES[e]}" + (f" (라벨이 빈칸이라 뺀 표본 {unknown}개)" if unknown else ""))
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
    except (OSError, ValueError) as exc:
        ap.error(str(exc))
    print(format_report(judge_folder(a.captures, labels, model, load_tags(WORDS_FILE)), saved))


if __name__ == "__main__":
    main()
