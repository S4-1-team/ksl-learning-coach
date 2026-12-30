"""판정: ml/judge(기준선 A)를 불러서 쓰고, 결과를 명세 5.3 모양으로 정리한다.

HTTP는 모르고 계산만 하는 파일이다. 요청·응답·오류 코드는 main.py가 맡는다.
"""
import json
from functools import lru_cache
from pathlib import Path

from ml.judge.baseline_a import judge
from ml.judge.preprocess import preprocess_sequence

from .schemas import Capture

# 단어별 시범 동작: references/<단어 ID>.json (ml/judge/reference.py로 만든다)
REFERENCE_DIR = Path(__file__).parent / "references"


class ReferenceNotFound(Exception):
    """단어는 있지만 시범 파일이 아직 없다."""


def has_reference(word_id: str) -> bool:
    """시범이 있어서 판정할 수 있는 단어인지."""
    return (REFERENCE_DIR / f"{word_id}.json").is_file()


@lru_cache(maxsize=None)
def load_reference(word_id: str) -> dict:
    """단어의 시범을 읽어 전처리한다. lru_cache 덕분에 단어마다 처음 한 번만 계산한다.

    word_id가 파일 이름이 되므로 단어 목록에 있는 ID만 넘긴다. (main.py가 먼저 확인한다)
    """
    try:
        text = (REFERENCE_DIR / f"{word_id}.json").read_text(encoding="utf-8")
    except FileNotFoundError:
        raise ReferenceNotFound(word_id) from None
    reference = json.loads(text)
    return preprocess_sequence(reference["frames"], reference["width"], reference["height"])


def overall_verdict(shape: str, position: str) -> str:
    """하나라도 wrong이면 wrong, 둘 다 correct면 correct, 나머지는 hold."""
    verdicts = (shape, position)
    if "wrong" in verdicts:
        return "wrong"
    if verdicts == ("correct", "correct"):
        return "correct"
    return "hold"


def judge_capture(word_id: str, capture: Capture) -> dict:
    """촬영 좌표를 그 단어의 시범과 비교한 결과. word_id와 latency_ms는 main.py가 채운다."""
    reference = load_reference(word_id)
    # ml 코드는 일반 dict를 받으므로 model_dump()로 바꿔서 넘긴다
    frames = [frame.model_dump() for frame in capture.frames]
    user = preprocess_sequence(frames, capture.width, capture.height)
    result = judge(user, reference)

    shape, position = result["shape"], result["position"]
    # 필요한 값만 골라 담는다. 내부 값인 distance는 여기서 빠진다
    return {
        "module": "A",
        "overall": overall_verdict(shape["verdict"], position["verdict"]),
        "shape": {"verdict": shape["verdict"], "score": shape["score"], "hint_code": None},
        "position": {
            "verdict": position["verdict"],
            "score": position["score"],
            "direction": position["direction"],
        },
        "hold_reason": result["hold_reason"],
        "attempt_id": None,  # 기록 저장은 아직 없다
    }
