// 실행: node --test frontend/src/policy/recommend.test.mjs
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { summarize, recommend } from "./recommend.mjs";

const cases = JSON.parse(
  readFileSync(new URL("../../../shared/policy_cases.json", import.meta.url), "utf8"),
);

for (const c of cases.summarize_cases) {
  test(`summarize: ${c.name}`, () => {
    assert.deepEqual(summarize(c.attempts), c.expected);
  });
}

for (const c of cases.recommend_cases) {
  test(`recommend: ${c.name}`, () => {
    assert.deepEqual(recommend(c.policy, cases.words, c.summary), c.expected);
  });
}
