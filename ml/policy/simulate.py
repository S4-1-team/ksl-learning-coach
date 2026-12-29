"""정책 시뮬레이터 (D5): 가상 학습자로 P1~P3를 비교한다.

학습자 모델 (잠정, 실촬영 결과를 보고 고친다)
- 단어마다 요소(수형·수위)별로 "맞게 할 확률"(실력)을 가진다.
- 처음 실력은 태그(shape_group, position_zone)별 적성 + 단어별 흔들림으로 정한다.
  같은 태그 단어는 처음 실력도 비슷하다.
- 한 번 연습하면 그 단어의 실력이 오른다: s += LR * (1 - s)
- 같은 태그 단어로도 조금 옮겨 간다: s += TRANSFER * LR * (1 - s)
  P3(오류 요소 기반)가 효과를 보려면 이 전이가 있어야 한다.
- 판정은 HOLD_RATE 확률로 보류(실력 변화 없음), 아니면 JUDGE_ERROR 확률로 뒤집힌다.

습득 판정은 앱과 같은 recommend.is_mastered (최근 5회 중 4회)를 쓴다.
모든 단어를 습득하면 그 학습자는 끝난다. 추천 목록이 비었는지로 보지 않는다: P2·P3는 다 습득해도
마지막 결과가 틀림이면 그 단어를 다시 권하기 때문이다.

비교 지표 (docs/feature-spec.md D5)
- attempts_to_all: 모든 단어를 습득할 때까지 시도 수 (예산 안에 못 끝내면 None)
- unmastered_ratio: 예산을 다 썼을 때 습득 못 한 단어 비율
- true_unmastered_ratio: 실제 실력(두 요소 모두 MASTERY_SKILL 이상) 기준 미습득 비율
- attempts_per_word: 습득한 단어 하나에 들어간 평균 시도 수

정책마다 같은 학습자(같은 seed)를 쓰므로 정책 간 차이는 정책 때문이다.

실행 (프로젝트 맨 위 폴더에서):
    python ml/policy/simulate.py --learners 200 --budget 500
    python ml/policy/simulate.py --words server/app/words.json --json result.json
"""
import argparse
import json
import random
import statistics
import sys
from pathlib import Path

if __package__ in (None, ""):  # python ml/policy/simulate.py 로 실행할 때
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from policy.recommend import ELEMENTS, TAG_KEY, is_mastered, recommend, summarize  # noqa: E402

# 학습자 모델 기본값 (잠정)
LR = 0.15             # 연습 한 번에 오르는 정도
TRANSFER = 0.3        # 같은 태그 단어로 옮겨 가는 비율 (LR에 곱함)
HOLD_RATE = 0.1       # 보류 비율
JUDGE_ERROR = 0.1     # 판정이 뒤집힐 확률
APTITUDE = {"shape": (0.15, 0.6), "position": (0.35, 0.8)}  # 태그별 처음 실력 범위
WORD_NOISE = 0.1      # 같은 태그 안에서 단어별 흔들림
MASTERY_SKILL = 0.8   # 실제 습득으로 보는 실력
POLICY_NAMES = ("P1", "P2", "P3")


def default_words(n=50, n_shape=10, zones=("head_above", "face", "torso")):
    """단어 목록이 아직 없을 때 쓰는 가짜 단어 n개. 수형 그룹 n_shape개, 위치 3곳."""
    return [
        {
            "id": f"w{i + 1:02d}",
            "gloss": f"단어{i + 1}",
            "order": i + 1,
            "shape_group": chr(ord("A") + i % n_shape),
            "position_zone": zones[i % len(zones)],
        }
        for i in range(n)
    ]


def load_words(path):
    words = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(words, dict):  # GET /api/v1/words 응답 모양도 받는다
        words = words["words"]
    return sorted(words, key=lambda w: w["order"])


class Learner:
    """가상 학습자 한 명. 같은 seed면 같은 학습자다."""

    def __init__(self, words, seed, lr=LR, transfer=TRANSFER, aptitude=APTITUDE, word_noise=WORD_NOISE):
        rng = random.Random(seed)
        self.words = words
        self.lr, self.transfer = lr, transfer
        self.skill = {}
        apt = {el: {} for el in ELEMENTS}
        for w in words:
            self.skill[w["id"]] = {}
            for el in ELEMENTS:
                tag = w.get(TAG_KEY[el]) or f"_{w['id']}"  # 태그가 없으면 단어 혼자 한 그룹
                if tag not in apt[el]:
                    apt[el][tag] = rng.uniform(*aptitude[el])
                s = apt[el][tag] + rng.uniform(-word_noise, word_noise)
                self.skill[w["id"]][el] = min(max(s, 0.01), 0.99)
        self.same_tag = {
            el: {
                w["id"]: [
                    v["id"] for v in words
                    if v["id"] != w["id"] and w.get(TAG_KEY[el]) and v.get(TAG_KEY[el]) == w.get(TAG_KEY[el])
                ]
                for w in words
            }
            for el in ELEMENTS
        }

    def perform(self, word_id, rng):
        """실제로 맞게 했는지 (요소별 True/False)."""
        return {el: rng.random() < self.skill[word_id][el] for el in ELEMENTS}

    def practice(self, word_id):
        for el in ELEMENTS:
            s = self.skill[word_id][el]
            self.skill[word_id][el] = s + self.lr * (1 - s)
            for other in self.same_tag[el][word_id]:
                t = self.skill[other][el]
                self.skill[other][el] = t + self.transfer * self.lr * (1 - t)

    def truly_mastered(self, word_id, threshold=MASTERY_SKILL):
        return all(self.skill[word_id][el] >= threshold for el in ELEMENTS)


def judge(true_ok, rng, hold_rate=HOLD_RATE, judge_error=JUDGE_ERROR):
    """실제 수행 → 판정 결과 (보류, 오판 포함)."""
    if rng.random() < hold_rate:
        return {el: "hold" for el in ELEMENTS}
    out = {}
    for el in ELEMENTS:
        ok = true_ok[el] if rng.random() >= judge_error else not true_ok[el]
        out[el] = "correct" if ok else "wrong"
    return out


def run_learner(policy, words, seed, budget=500, hold_rate=HOLD_RATE, judge_error=JUDGE_ERROR, **learner_kw):
    """학습자 한 명이 정책을 따라 예산만큼 연습한 결과."""
    if not words:
        raise ValueError("단어 목록이 비어 있음")
    learner = Learner(words, seed, **learner_kw)
    rng = random.Random(seed * 7919 + 1)  # 수행·판정 난수 (정책마다 같은 순서로 시작)
    attempts = []
    spent = {w["id"]: 0 for w in words}
    mastered_at = {}
    attempts_to_all = None
    summary = summarize(attempts)
    for step in range(1, budget + 1):
        wid = recommend(policy, words, summary)[0]
        verdict = judge(learner.perform(wid, rng), rng, hold_rate, judge_error)
        if verdict["shape"] != "hold":
            learner.practice(wid)
        spent[wid] += 1
        attempts.append({
            "word_id": wid,
            "shape_verdict": verdict["shape"],
            "position_verdict": verdict["position"],
            "hold_reason": "UNCERTAIN" if verdict["shape"] == "hold" else None,
            "policy": policy,
        })
        summary = summarize(attempts)
        if wid not in mastered_at and is_mastered(summary, wid):
            mastered_at[wid] = spent[wid]
        if all(is_mastered(summary, w["id"]) for w in words):
            attempts_to_all = step
            break
    n = len(words)
    unmastered = sum(not is_mastered(summary, w["id"]) for w in words)
    true_unmastered = sum(not learner.truly_mastered(w["id"]) for w in words)
    return {
        "policy": policy,
        "seed": seed,
        "attempts": len(attempts),
        "attempts_to_all": attempts_to_all,
        "unmastered_ratio": unmastered / n,
        "true_unmastered_ratio": true_unmastered / n,
        "attempts_per_word": statistics.mean(mastered_at.values()) if mastered_at else None,
        "history": attempts,
    }


def _stats(values):
    vals = [v for v in values if v is not None]
    if not vals:
        return {"mean": None, "std": None, "n": 0}
    return {
        "mean": statistics.mean(vals),
        "std": statistics.stdev(vals) if len(vals) > 1 else 0.0,
        "n": len(vals),
    }


def compare(words=None, learners=200, budget=500, seed=0, policies=POLICY_NAMES, **kw):
    """정책별로 같은 학습자 무리를 돌려 지표를 모은다."""
    if words is None:
        words = default_words()
    seeds = [seed + i for i in range(learners)]
    out = {}
    for p in policies:
        runs = [run_learner(p, words, s, budget, **kw) for s in seeds]
        out[p] = {
            "attempts_to_all": _stats([r["attempts_to_all"] for r in runs]),
            "finished_ratio": sum(r["attempts_to_all"] is not None for r in runs) / len(runs),
            "unmastered_ratio": _stats([r["unmastered_ratio"] for r in runs]),
            "true_unmastered_ratio": _stats([r["true_unmastered_ratio"] for r in runs]),
            "attempts_per_word": _stats([r["attempts_per_word"] for r in runs]),
        }
    return out


def _fmt(st, pct=False):
    if st["mean"] is None:
        return "-"
    if pct:
        return f"{st['mean'] * 100:.1f}% ± {st['std'] * 100:.1f}"
    return f"{st['mean']:.1f} ± {st['std']:.1f} (n={st['n']})"


def format_table(result):
    head = "| 정책 | 전체 습득까지 시도 수 | 예산 안에 끝낸 비율 | 미습득 비율 | 실제 미습득 비율 | 단어당 시도 수 |"
    lines = [head, "| --- | --- | --- | --- | --- | --- |"]
    for p, r in result.items():
        lines.append(
            f"| {p} | {_fmt(r['attempts_to_all'])} | {r['finished_ratio'] * 100:.0f}% | "
            f"{_fmt(r['unmastered_ratio'], True)} | {_fmt(r['true_unmastered_ratio'], True)} | "
            f"{_fmt(r['attempts_per_word'])} |"
        )
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description="P1~P3 정책 시뮬레이터")
    ap.add_argument("--words", help="단어 목록 JSON (없으면 가짜 단어 50개)")
    ap.add_argument("--learners", type=int, default=200)
    ap.add_argument("--budget", type=int, default=500, help="학습자 한 명의 최대 시도 수")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=LR)
    ap.add_argument("--transfer", type=float, default=TRANSFER)
    ap.add_argument("--hold-rate", type=float, default=HOLD_RATE)
    ap.add_argument("--judge-error", type=float, default=JUDGE_ERROR)
    ap.add_argument("--json", help="결과를 JSON으로 저장할 경로")
    a = ap.parse_args(argv)
    words = load_words(a.words) if a.words else default_words()
    result = compare(
        words, a.learners, a.budget, a.seed,
        lr=a.lr, transfer=a.transfer, hold_rate=a.hold_rate, judge_error=a.judge_error,
    )
    print(f"단어 {len(words)}개, 학습자 {a.learners}명, 예산 {a.budget}회")
    print(format_table(result))
    if a.json:
        Path(a.json).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
