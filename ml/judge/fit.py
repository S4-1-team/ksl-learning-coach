"""기준선 A의 임계값을 촬영자들 사이의 거리로 정한다.

- 같은 단어를 다른 촬영자와 비교한 거리 = 정상 범위. 95% 지점을 임계값으로 쓴다 (baseline_a.fit_threshold)
- 임계값을 정한 촬영자로 다시 평가하면 결과가 좋게 나온다. 그래서 한 명씩 빼고 정한 임계값으로 그 한 명을
  판정해 오탐률을 잰다 (촬영자 3명부터). 이때 쓰는 지표는 eval/metrics.py와 같다
- 검출률은 다른 단어의 동작을 넣어서 잰다. 수형은 shape_group이, 수위는 position_zone이 다른 단어만 쓴다.
  실제 학습자의 오류보다 차이가 커서 쉬운 시험이다. 실촬영 검출률로 읽지 않는다
- index.csv의 split이 test인 촬영자는 쓰지 않는다 (최종 평가용)

실행 (프로젝트 맨 위 폴더에서, aihub.py로 변환한 뒤):
    python ml/judge/fit.py --json thresholds.json
출력과 JSON에는 거리의 요약만 들어 있고 좌표는 없다.
"""
import argparse
import csv
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

if __package__ in (None, ""):  # python ml/judge/fit.py 로 실행할 때
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.metrics import compute_metrics  # noqa: E402
from eval.split import SPLITS  # noqa: E402
from judge.baseline_a import THRESHOLD_QUANTILE, UNCERTAIN_MARGIN, BadReference, fit_threshold, measure  # noqa: E402

ELEMENTS = ("shape", "position")
TAGS = {"shape": "shape_group", "position": "position_zone"}
RAW_KEYS = ("hand_shape_raw", "hand_angle_raw", "position_raw", "position_valid_raw", "hand_score_raw", "mask_raw")
OTHER_WORDS = 5  # 검출률을 잴 때 시범 하나에 넣어 볼 다른 단어 수


def load_samples(data_dir):
    """index.csv → [{word, signer, raw}]. 한 행이라도 test인 촬영자는 모두 뺀다.

    split이 전부 비어 있으면 모두 쓴다. 일부만 비어 있으면 ValueError (나눈 뒤에 단어를 더 변환한 경우라,
    그대로 쓰면 test 촬영자의 새 행이 섞인다). train, val, test가 아닌 값도 ValueError (오타를 test가 아닌 것으로 읽지 않게).
    """
    data_dir = Path(data_dir)
    with open(data_dir / "index.csv", newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    splits = [(r.get("split") or "").strip() for r in rows]
    if any(splits) and not all(splits):
        raise ValueError(f"index.csv의 split이 {splits.count('')}개 행에서 비어 있음. ml/eval/split.py를 다시 돌려야 함")
    unknown = sorted(set(splits) - {"", *SPLITS})
    if unknown:
        raise ValueError(f"index.csv의 split에 알 수 없는 값이 있음: {', '.join(unknown)} (쓸 수 있는 값: {', '.join(SPLITS)})")
    test = {r["signer_id"] for r, split in zip(rows, splits) if split == "test"}
    samples = []
    for r in rows:
        if r["signer_id"] in test:
            continue
        with np.load(data_dir / r["word_id"] / f"{r['signer_id']}_{r['take']}.npz") as z:
            samples.append({"word": r["word_id"], "signer": r["signer_id"], "raw": {k: z[k] for k in RAW_KEYS}})
    return samples


def compare(user, ref):
    """한 쌍의 거리. 입력 상태 때문에 보류되면 distance는 None. 좌표에 NaN이 있으면 어느 쌍인지 적어 ValueError."""
    pair = {"word": ref["word"], "user_word": user["word"], "user": user["signer"], "ref": ref["signer"],
            "distance": None, "reason": None}
    try:
        distance, _, reason = measure(user["raw"], ref["raw"])
    except BadReference:
        return dict(pair, reason="BAD_REFERENCE")
    except ValueError as exc:
        raise ValueError(f"사용자 {user['word']}/{user['signer']}, 시범 {ref['word']}/{ref['signer']}: {exc}") from exc
    return dict(pair, distance=distance, reason=reason)


def same_word_pairs(samples, ref_signer=None):
    """같은 단어, 다른 촬영자의 모든 쌍. ref_signer를 주면 그 촬영자만 시범으로 쓴다."""
    by_word = defaultdict(list)
    for s in samples:
        by_word[s["word"]].append(s)
    return [compare(u, r) for ws in by_word.values() for r in ws for u in ws
            if u["signer"] != r["signer"] and ref_signer in (None, r["signer"])]


def other_word_pairs(samples, tags, ref_signer=None, seed=0):
    """시범마다 태그가 다른 단어를 다른 촬영자가 한 영상 몇 개."""
    rng, pairs = random.Random(seed), []
    for r in samples:
        if ref_signer not in (None, r["signer"]) or r["word"] not in tags:
            continue
        pool = [u for u in samples if u["signer"] != r["signer"] and u["word"] in tags
                and any(differs(tags, u["word"], r["word"], e) for e in ELEMENTS)]
        pairs += [compare(u, r) for u in rng.sample(pool, min(OTHER_WORDS, len(pool)))]
    return pairs


def differs(tags, a, b, element):
    """두 단어의 태그가 확실히 다른지. 하나라도 비어 있으면 모르는 것이므로 False."""
    x, y = tags[a].get(TAGS[element]), tags[b].get(TAGS[element])
    return bool(x and y and x != y)


def fit(pairs, q=THRESHOLD_QUANTILE):
    """거리 목록 → {"shape": 임계값, "position": 임계값}."""
    ok = [p["distance"] for p in pairs if p["distance"]]
    if not ok:
        raise ValueError("거리를 잴 수 있는 쌍이 없음 (같은 단어를 한 촬영자가 2명 이상 있어야 함)")
    return {e: fit_threshold([d[e] for d in ok], q) for e in ELEMENTS}


def verdicts(distance, thresholds, *, hold_uncertain=True):
    """기본은 서비스와 같이 판정. 강제 이진 비교에서는 임계값 근처의 보류만 끈다."""
    if distance is None or (hold_uncertain and any(
        abs(distance[e] - thresholds[e]) <= UNCERTAIN_MARGIN * thresholds[e] for e in ELEMENTS
    )):
        return dict.fromkeys(ELEMENTS, "hold")
    return {e: "correct" if distance[e] <= thresholds[e] else "wrong" for e in ELEMENTS}


def evaluate(same, other, tags, q=THRESHOLD_QUANTILE):
    """촬영자를 한 명씩 빼고 임계값을 정해 그 사람을 판정한다. 촬영자가 3명보다 적으면 None.

    시범 영상을 쓸 수 없는 쌍(BAD_REFERENCE)은 사용자 동작과 상관없으므로 모든 지표에서 뺀다.
    """
    signers = sorted({p["user"] for p in same} | {p["ref"] for p in same})
    truth, pred = {e: [] for e in ELEMENTS}, {e: [] for e in ELEMENTS}
    for s in signers:
        rest = [p for p in same if s not in (p["user"], p["ref"]) and p["distance"]]
        if not rest:
            continue
        th = fit(rest, q)
        for p in same + other:
            if p["user"] != s or p["reason"] == "BAD_REFERENCE":
                continue
            v = verdicts(p["distance"], th)
            for e in ELEMENTS:
                if p["user_word"] == p["word"]:
                    truth[e].append("correct")
                elif differs(tags, p["user_word"], p["word"], e):
                    truth[e].append("wrong")
                else:
                    continue  # 다른 단어여도 이 요소는 같을 수 있어 정답을 모른다
                pred[e].append(v[e])
    if not truth["shape"]:
        return None
    result = {}
    for e in ELEMENTS:
        normal = [v for t, v in zip(truth[e], pred[e]) if t == "correct"]
        result[e] = compute_metrics(truth[e], pred[e])
        # 전체 보류율은 섞은 다른 단어 수에 따라 달라지므로 정상 동작만의 보류율을 따로 둔다
        result[e]["hold_rate_normal"] = compute_metrics(["correct"] * len(normal), normal)["hold_rate"]
    return result


def far_words(same, element, n=5):
    """촬영자끼리 가장 다른 단어. 같은 이름의 다른 수어가 섞였는지 확인하는 용도."""
    by_word = defaultdict(list)
    for p in same:
        if p["distance"]:
            by_word[p["word"]].append(p["distance"][element])
    return sorted(((float(np.median(v)), w) for w, v in by_word.items()), reverse=True)[:n]


def load_tags(path):
    words = json.loads(Path(path).read_text(encoding="utf-8"))
    return {w["id"]: w for w in words}


def _pct(m):
    return "-" if m["value"] is None else f"{m['value']:.1%} ({m['numerator']}/{m['denominator']})"


def main(argv=None):
    ap = argparse.ArgumentParser(description="기준선 A 임계값 정하기")
    ap.add_argument("--data", default="data/processed", help="aihub.py가 만든 폴더")
    ap.add_argument("--words", default="server/app/words.json", help="shape_group, position_zone이 있는 단어 목록")
    ap.add_argument("--ref", help="시범으로 쓸 촬영자 (예: s01). 없으면 모든 촬영자를 번갈아 시범으로 쓴다")
    ap.add_argument("--quantile", type=float, default=THRESHOLD_QUANTILE)
    ap.add_argument("--json", help="결과를 저장할 경로")
    a = ap.parse_args(argv)

    try:
        samples, tags = load_samples(a.data), load_tags(a.words)
    except ValueError as exc:
        ap.error(str(exc))
    signers = sorted({s["signer"] for s in samples})
    if a.ref and a.ref not in signers:
        ap.error(f"{a.ref} 촬영자가 없음 (있는 촬영자: {', '.join(signers) or '없음'})")
    if len(signers) < 2:
        ap.error("촬영자가 2명 이상 있어야 함")
    try:
        same = same_word_pairs(samples, a.ref)
        th = fit(same, a.quantile)
        result = evaluate(same, other_word_pairs(samples, tags, a.ref), tags, a.quantile)
    except ValueError as exc:
        ap.error(str(exc))

    name = lambda w: tags[w]["gloss"] if w in tags else w
    ok = [p["distance"] for p in same if p["distance"]]
    print(f"촬영자 {len(signers)}명 ({', '.join(signers)}), 단어 {len({s['word'] for s in samples})}개, "
          f"비교한 쌍 {len(same)}개 중 {len(ok)}개 사용")
    held = Counter(p["reason"] for p in same if p["reason"])
    if held:
        print("쓰지 못한 쌍:", ", ".join(f"{k} {v}" for k, v in held.most_common()))
    for e, label in zip(ELEMENTS, ("수형", "수위")):
        mid = float(np.median([d[e] for d in ok]))
        print(f"\n[{label}] 임계값 {th[e]:.3f} (정상 거리 가운데값 {mid:.3f})")
        if result:
            m = result[e]
            print(f"  오탐률 {_pct(m['false_alarm_rate'])}, 다른 단어 검출률 {_pct(m['detection_rate'])}, "
                  f"정상 동작 보류율 {_pct(m['hold_rate_normal'])}")
        print("  촬영자끼리 가장 다른 단어:", ", ".join(f"{name(w)} {d:.2f}" for d, w in far_words(same, e)))
    if not result:
        print("\n오탐률과 검출률은 촬영자가 3명 이상일 때 나옵니다.")
    if a.json:
        out = {"thresholds": th, "quantile": a.quantile, "ref": a.ref, "signers": signers,
               "n_pairs": len(ok), "held": dict(held), "leave_one_out": result}
        Path(a.json).write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
