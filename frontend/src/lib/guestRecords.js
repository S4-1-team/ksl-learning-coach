// 게스트 기록 (이슈 #32, docs/api-spec.md 6절)
// - 판정 결과만 브라우저 localStorage에 저장한다. 키포인트·영상은 저장하지 않는다.
// - 형식은 서버 attempts와 같다 (서버 전용인 id, user_id만 없음). 그래야 추천 코드가 한 벌로 동작한다.
// - 저장이 안 되는 브라우저(시크릿 창, 용량 초과 등)에서도 학습은 계속되고, 기록은 이번 창에서만 남는다.

export const SCHEMA_VERSION = 1
export const MAX_RECORDS = 500 // 오래된 것부터 지운다 (localStorage 용량 보호)

const VERDICTS = new Set(['correct', 'wrong', 'hold'])
const POLICIES = new Set(['P1', 'P2', 'P3'])

export function storageKey(mode) {
  // 가짜 응답 모드 기록이 실제 기록과 섞이지 않게 키를 나눈다
  return mode === 'mock' ? 'ksl.guest.attempts.v1.mock' : 'ksl.guest.attempts.v1'
}

// 판정 응답(명세 5.3) → 기록 한 줄
// policy: 이 시도를 고르게 한 정책. 추천과 다른 단어를 직접 골라 찍었으면 null (nextWord.js의 policyForAttempt)
export function toAttempt({ result, sessionId, policy, now = new Date(), uuid = crypto.randomUUID() }) {
  const positionWrong = result.position.verdict === 'wrong'
  return {
    attempt_uuid: uuid,
    schema_version: SCHEMA_VERSION,
    session_id: sessionId,
    word_id: result.word_id,
    created_at: now.toISOString().replace(/\.\d{3}Z$/, 'Z'), // UTC, 초 단위 (명세 3절 예시와 같은 모양)
    module: result.module,
    shape_verdict: result.shape.verdict,
    position_verdict: result.position.verdict,
    position_direction: positionWrong ? (result.position.direction ?? null) : null,
    overall: result.overall,
    hold_reason: result.hold_reason ?? null,
    policy,
  }
}

// 저장된 값이 깨졌거나 다른 형식이면 버린다 (다른 기록까지 못 쓰게 되지 않도록 한 줄씩 검사)
export function isValidAttempt(a) {
  return (
    a !== null &&
    typeof a === 'object' &&
    a.schema_version === SCHEMA_VERSION &&
    typeof a.attempt_uuid === 'string' &&
    typeof a.word_id === 'string' &&
    typeof a.created_at === 'string' &&
    VERDICTS.has(a.shape_verdict) &&
    VERDICTS.has(a.position_verdict) &&
    VERDICTS.has(a.overall) &&
    (a.policy === null || POLICIES.has(a.policy))
  )
}

// created_at 오름차순 (추천 함수에 넘기는 순서, 명세 6절). 시각이 같으면 저장한 순서 유지
export function sortAttempts(attempts) {
  return attempts
    .map((a, i) => [a, i])
    .sort(([a, i], [b, j]) => (a.created_at < b.created_at ? -1 : a.created_at > b.created_at ? 1 : i - j))
    .map(([a]) => a)
}

// storage: localStorage와 같은 getItem/setItem/removeItem을 가진 객체 (테스트에서 바꿔 끼움). 없으면 메모리만 씀
export function createGuestStore(storage, key) {
  let memory = []
  let persistent = Boolean(storage)

  function read() {
    if (!persistent) return memory
    try {
      const raw = storage.getItem(key)
      const list = raw ? JSON.parse(raw) : []
      return Array.isArray(list) ? sortAttempts(list.filter(isValidAttempt)) : []
    } catch {
      // 읽을 수 없거나 JSON이 깨짐 → 비어 있는 것으로 보고 계속
      return []
    }
  }

  function write(list) {
    memory = list
    if (!persistent) return false
    try {
      storage.setItem(key, JSON.stringify(list))
      return true
    } catch {
      // 용량 초과·권한 없음 → 이번 창에서는 메모리로 계속
      persistent = false
      return false
    }
  }

  memory = read()

  return {
    // 저장되는지 (false면 화면에 "이번 창에서만 남아요" 안내)
    get persistent() {
      return persistent
    },
    list() {
      return persistent ? read() : memory
    },
    add(attempt) {
      const next = sortAttempts([...this.list(), attempt]).slice(-MAX_RECORDS)
      write(next)
      return next
    },
    clear() {
      memory = []
      // 저장에 실패해 persistent가 false여도 저장소에는 옛 기록이 남아 있으므로 지운다 (안 지우면 새로고침 때 다시 나옴)
      if (!storage) return []
      try {
        storage.removeItem(key)
        persistent = true // 지워서 공간이 생겼으니 다음 기록부터 다시 저장해 본다. 또 실패하면 write가 false로 돌린다
      } catch {
        persistent = false
      }
      return []
    },
  }
}

// 브라우저 localStorage를 쓸 수 있으면 돌려주고, 아니면 null (시크릿 창 등에서는 접근만 해도 오류가 날 수 있음)
export function browserStorage() {
  try {
    const s = globalThis.localStorage
    const probe = '__ksl_probe__'
    s.setItem(probe, '1')
    s.removeItem(probe)
    return s
  } catch {
    return null
  }
}
