"""수형과 수위 각각에 대해 정답과 해당 요소의 verdict를 비교한다."""
from collections import Counter


def _ratio(numerator, denominator):
    return {
        "value": numerator / denominator if denominator else None,
        "numerator": numerator,
        "denominator": denominator,
    }


def compute_metrics(y_true, y_pred):
    """한 요소의 정답과 판정 목록으로 비율, 분자, 분모를 계산한다."""
    if len(y_true) != len(y_pred):
        raise ValueError("정답과 판정의 길이가 다릅니다")

    counts = Counter()
    for truth, verdict in zip(y_true, y_pred):
        if truth not in ("correct", "wrong"):
            raise ValueError(f"알 수 없는 정답: {truth!r}")
        if verdict not in ("correct", "wrong", "hold"):
            raise ValueError(f"알 수 없는 판정: {verdict!r}")
        counts[truth, verdict] += 1

    false_alarms = counts["correct", "wrong"]
    detected = counts["wrong", "wrong"]
    correct_decided = counts["correct", "correct"] + false_alarms
    wrong_decided = counts["wrong", "correct"] + detected
    held = counts["correct", "hold"] + counts["wrong", "hold"]
    return {
        "accuracy": _ratio(counts["correct", "correct"] + detected, correct_decided + wrong_decided),
        "false_alarm_rate": _ratio(false_alarms, correct_decided),
        "detection_rate": _ratio(detected, wrong_decided),
        "detection_rate_all": _ratio(detected, wrong_decided + counts["wrong", "hold"]),
        "hold_rate": _ratio(held, len(y_true)),
    }


def grouped_metrics(y_true, y_pred, group_ids):
    """group_ids에 촬영자 ID 목록 또는 단어 ID 목록을 넣어 ID별 지표를 구한다."""
    if len(y_true) != len(y_pred) or len(y_true) != len(group_ids):
        raise ValueError("정답, 판정, 그룹 ID의 길이가 다릅니다")

    groups = {}
    for truth, verdict, group in zip(y_true, y_pred, group_ids):
        truths, verdicts = groups.setdefault(group, ([], []))
        truths.append(truth)
        verdicts.append(verdict)
    return {group: compute_metrics(*labels) for group, labels in groups.items()}
