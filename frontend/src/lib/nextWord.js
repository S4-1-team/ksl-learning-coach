// 다음 연습 단어 고르기 (이슈 #32, docs/test-format.md)
// 게스트 기록 → summarize → recommend, 첫 단어가 다음 단어. 정책 함수는 src/policy/recommend.mjs
import { isMastered, recommend, summarize } from '../policy/recommend.mjs'

// 게스트 기본 정책. 이승혜 확인 전 잠정값 (#32). 주소 뒤에 ?policy=P1 처럼 붙이면 바꿔서 볼 수 있다
export const DEFAULT_POLICY = 'P3'
const POLICIES = ['P1', 'P2', 'P3']

export function policyFromUrl(search) {
  const value = new URLSearchParams(search).get('policy')?.toUpperCase()
  return POLICIES.includes(value) ? value : DEFAULT_POLICY
}

// attempts는 created_at 오름차순 (guestRecords.js의 list())
// 돌려주는 값: { wordId, again } (again: 방금 단어를 한 번 더), 모든 단어를 습득했으면 null
export function pickNext(policy, words, attempts) {
  if (!words?.length) return null
  const ids = recommend(policy, words, summarize(attempts))
  const wordId = ids[0] ?? null
  if (!wordId) return null
  const last = attempts.length ? attempts[attempts.length - 1].word_id : null
  return { wordId, again: wordId === last }
}

// 단어별 습득 여부 (단어 고르기 목록에 표시)
export function masteredIds(words, attempts) {
  const summary = summarize(attempts)
  return new Set((words ?? []).filter((w) => isMastered(summary, w.id)).map((w) => w.id))
}
