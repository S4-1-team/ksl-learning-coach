// 추천 정책 P1~P3 (순수 함수)
// 형식과 규칙: docs/test-format.md, 기대 결과: shared/policy_cases.json
// Python 버전 ml/policy/recommend.py 와 같은 결과를 내야 한다.

// 습득 기준 (잠정): 같은 단어·요소의 최근 5회 중 4회 이상 맞으면 습득
export const MASTERY_WINDOW = 5;
export const MASTERY_MIN_CORRECT = 4;

const ELEMENTS = ["shape", "position"];
const TAG_KEY = { shape: "shape_group", position: "position_zone" };

// 시도 기록 → 요약 JSON. attempts는 오래된 것부터 최근 순서.
export function summarize(attempts) {
  const results = {};
  let lastWordId = null;
  for (const a of attempts) {
    lastWordId = a.word_id;
    const r = (results[a.word_id] ??= { shape: [], position: [] });
    for (const el of ELEMENTS) {
      const v = a[`${el}_verdict`];
      if (v === "hold") continue; // 보류는 집계에서 뺀다
      r[el] = [...r[el], v].slice(-MASTERY_WINDOW);
    }
  }
  for (const [id, r] of Object.entries(results)) {
    if (r.shape.length === 0 && r.position.length === 0) delete results[id];
  }
  return { last_word_id: lastWordId, results };
}

function elementMastered(list) {
  if (list.length < MASTERY_WINDOW) return false;
  return list.slice(-MASTERY_WINDOW).filter((v) => v === "correct").length >= MASTERY_MIN_CORRECT;
}

export function isMastered(summary, wordId) {
  const r = summary.results[wordId];
  return Boolean(r) && elementMastered(r.shape) && elementMastered(r.position);
}

function wrongRate(list) {
  return list.length ? list.filter((v) => v === "wrong").length / list.length : 0;
}

function p1(words, summary) {
  const ids = words.map((w) => w.id);
  const last = summary.last_word_id;
  const start = last && ids.includes(last) ? ids.indexOf(last) + 1 : 0;
  const order = [...ids.slice(start), ...ids.slice(0, start)];
  return order.filter((id) => !isMastered(summary, id));
}

function p2(words, summary) {
  const last = summary.last_word_id;
  // 단어 목록이 바뀌어 지금은 없는 단어면 다시 권하지 않는다
  const r = words.some((w) => w.id === last) ? summary.results[last] : null;
  const lastWrong = r && ELEMENTS.some((el) => r[el].length && r[el][r[el].length - 1] === "wrong");
  if (!lastWrong) return p1(words, summary);
  return [last, ...p1(words, summary).filter((id) => id !== last)];
}

function p3(words, summary) {
  // 지금 단어 목록에 있는 단어의 기록만 본다
  const all = words.map((w) => summary.results[w.id]).filter(Boolean);
  if (all.length === 0) return p1(words, summary);
  // ① 오답률이 높은 요소 (동점이면 수형)
  const rate = (el) => wrongRate(all.flatMap((r) => r[el]));
  const el = rate("shape") >= rate("position") ? "shape" : "position";
  if (rate(el) === 0) return p2(words, summary);
  // ② 그 요소에서 오답률이 높은 태그 (빈 태그 제외, 동점이면 words 앞쪽)
  const key = TAG_KEY[el];
  const byTag = new Map();
  for (const w of words) {
    if (!w[key]) continue;
    // 기록이 없는 단어도 태그 순서에는 넣는다 (동점이면 words 앞쪽 태그)
    byTag.set(w[key], [...(byTag.get(w[key]) ?? []), ...(summary.results[w.id]?.[el] ?? [])]);
  }
  let bestTag = null;
  let bestRate = 0;
  for (const [tag, list] of byTag) {
    if (wrongRate(list) > bestRate) {
      bestTag = tag;
      bestRate = wrongRate(list);
    }
  }
  // ③ 태그가 같고 습득 전이며 직전 단어가 아닌 단어
  const candidates = bestTag
    ? words
        .filter((w) => w[key] === bestTag && !isMastered(summary, w.id) && w.id !== summary.last_word_id)
        .map((w) => w.id)
    : [];
  // ④ 후보가 없으면 P2처럼
  return candidates.length ? candidates : p2(words, summary);
}

const POLICIES = { P1: p1, P2: p2, P3: p3 };

// 요약 JSON → 추천 순서대로 된 단어 ID 목록. 첫 단어가 다음 연습 단어.
export function recommend(policy, words, summary) {
  const fn = POLICIES[policy];
  if (!fn) throw new Error(`알 수 없는 정책: ${policy}`);
  return fn(words, summary);
}
