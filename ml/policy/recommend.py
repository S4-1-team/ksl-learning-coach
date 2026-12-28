"""추천 정책 P1~P3 (순수 함수).

형식과 규칙: docs/test-format.md, 기대 결과: shared/policy_cases.json
JS 버전 frontend/src/policy/recommend.mjs 와 같은 결과를 내야 한다.
"""

# 습득 기준 (잠정): 같은 단어·요소의 최근 5회 중 4회 이상 맞으면 습득
MASTERY_WINDOW = 5
MASTERY_MIN_CORRECT = 4

ELEMENTS = ("shape", "position")
TAG_KEY = {"shape": "shape_group", "position": "position_zone"}


def summarize(attempts):
    """시도 기록 → 요약 JSON. attempts는 오래된 것부터 최근 순서."""
    results = {}
    last_word_id = None
    for a in attempts:
        last_word_id = a["word_id"]
        r = results.setdefault(a["word_id"], {"shape": [], "position": []})
        for el in ELEMENTS:
            v = a[f"{el}_verdict"]
            if v == "hold":  # 보류는 집계에서 뺀다
                continue
            r[el] = (r[el] + [v])[-MASTERY_WINDOW:]
    results = {k: v for k, v in results.items() if v["shape"] or v["position"]}
    return {"last_word_id": last_word_id, "results": results}


def _element_mastered(lst):
    if len(lst) < MASTERY_WINDOW:
        return False
    return lst[-MASTERY_WINDOW:].count("correct") >= MASTERY_MIN_CORRECT


def is_mastered(summary, word_id):
    r = summary["results"].get(word_id)
    return bool(r) and _element_mastered(r["shape"]) and _element_mastered(r["position"])


def _wrong_rate(lst):
    return lst.count("wrong") / len(lst) if lst else 0


def _p1(words, summary):
    ids = [w["id"] for w in words]
    last = summary["last_word_id"]
    start = ids.index(last) + 1 if last in ids else 0
    order = ids[start:] + ids[:start]
    return [i for i in order if not is_mastered(summary, i)]


def _p2(words, summary):
    last = summary["last_word_id"]
    # 단어 목록이 바뀌어 지금은 없는 단어면 다시 권하지 않는다
    r = summary["results"].get(last) if any(w["id"] == last for w in words) else None
    last_wrong = bool(r) and any(r[el] and r[el][-1] == "wrong" for el in ELEMENTS)
    if not last_wrong:
        return _p1(words, summary)
    return [last] + [i for i in _p1(words, summary) if i != last]


def _p3(words, summary):
    # 지금 단어 목록에 있는 단어의 기록만 본다
    all_results = [summary["results"][w["id"]] for w in words if w["id"] in summary["results"]]
    if not all_results:
        return _p1(words, summary)

    # ① 오답률이 높은 요소 (동점이면 수형)
    def rate(el):
        return _wrong_rate([v for r in all_results for v in r[el]])

    el = "shape" if rate("shape") >= rate("position") else "position"
    if rate(el) == 0:
        return _p2(words, summary)

    # ② 그 요소에서 오답률이 높은 태그 (빈 태그 제외, 동점이면 words 앞쪽)
    key = TAG_KEY[el]
    by_tag = {}
    for w in words:
        if not w.get(key):
            continue
        # 기록이 없는 단어도 태그 순서에는 넣는다 (동점이면 words 앞쪽 태그)
        r = summary["results"].get(w["id"])
        by_tag.setdefault(w[key], []).extend(r[el] if r else [])
    best_tag, best_rate = None, 0
    for tag, lst in by_tag.items():
        if _wrong_rate(lst) > best_rate:
            best_tag, best_rate = tag, _wrong_rate(lst)

    # ③ 태그가 같고 습득 전이며 직전 단어가 아닌 단어
    candidates = []
    if best_tag is not None:
        candidates = [
            w["id"]
            for w in words
            if w.get(key) == best_tag
            and not is_mastered(summary, w["id"])
            and w["id"] != summary["last_word_id"]
        ]
    # ④ 후보가 없으면 P2처럼
    return candidates or _p2(words, summary)


POLICIES = {"P1": _p1, "P2": _p2, "P3": _p3}


def recommend(policy, words, summary):
    """요약 JSON → 추천 순서대로 된 단어 ID 목록. 첫 단어가 다음 연습 단어."""
    if policy not in POLICIES:
        raise ValueError(f"알 수 없는 정책: {policy}")
    return POLICIES[policy](words, summary)
