import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { test } from 'node:test'

import { summarize } from '../policy/recommend.mjs'
import { createGuestStore, isValidAttempt, MAX_RECORDS, SCHEMA_VERSION, storageKey, toAttempt } from './guestRecords.js'

// localStorage 대신 쓰는 가짜 저장소
function fakeStorage({ failWrite = false, failRead = false } = {}) {
  const data = new Map()
  return {
    data,
    getItem: (k) => {
      if (failRead) throw new Error('SecurityError')
      return data.has(k) ? data.get(k) : null
    },
    setItem: (k, v) => {
      if (failWrite) throw new Error('QuotaExceededError')
      data.set(k, String(v))
    },
    removeItem: (k) => data.delete(k),
  }
}

const result = (overrides = {}) => ({
  word_id: 'w01',
  module: 'A',
  overall: 'wrong',
  shape: { verdict: 'correct', score: 0.9, hint_code: null },
  position: { verdict: 'wrong', score: 0.3, direction: 'up' },
  hold_reason: null,
  attempt_id: null,
  latency_ms: 300,
  ...overrides,
})

let n = 0
const attempt = (overrides = {}, at = `2026-12-30T00:00:${String(n % 60).padStart(2, '0')}Z`) =>
  toAttempt({ result: result(overrides), sessionId: 's1', policy: 'P3', now: new Date(at), uuid: `u${n++}` })

test('판정 응답 → 명세 6절 기록 형식 (서버 전용 id, user_id 없음)', () => {
  const a = toAttempt({ result: result(), sessionId: 's1', policy: 'P2', now: new Date('2026-12-30T01:02:03.456Z'), uuid: 'u1' })
  assert.deepEqual(a, {
    attempt_uuid: 'u1',
    schema_version: SCHEMA_VERSION,
    session_id: 's1',
    word_id: 'w01',
    created_at: '2026-12-30T01:02:03Z',
    module: 'A',
    shape_verdict: 'correct',
    position_verdict: 'wrong',
    position_direction: 'up',
    overall: 'wrong',
    hold_reason: null,
    policy: 'P2',
  })
})

test('수위가 틀리지 않았으면 방향은 null (보류 이유는 그대로)', () => {
  const held = attempt({
    overall: 'hold',
    shape: { verdict: 'hold', score: null, hint_code: null },
    position: { verdict: 'hold', score: null, direction: 'left' },
    hold_reason: 'HAND_NOT_VISIBLE',
  })
  assert.equal(held.position_direction, null)
  assert.equal(held.hold_reason, 'HAND_NOT_VISIBLE')
})

test('저장하고 다시 열면 created_at 오름차순으로 남아 있음', () => {
  const storage = fakeStorage()
  const key = storageKey('development')
  const store = createGuestStore(storage, key)
  store.add(attempt({}, '2026-12-30T00:00:20Z'))
  store.add(attempt({ word_id: 'w02' }, '2026-12-30T00:00:10Z'))
  const reopened = createGuestStore(storage, key)
  assert.deepEqual(
    reopened.list().map((a) => a.created_at),
    ['2026-12-30T00:00:10Z', '2026-12-30T00:00:20Z'],
  )
  assert.equal(reopened.persistent, true)
})

test('가짜 응답 모드는 다른 키에 저장 (실제 기록과 안 섞임)', () => {
  assert.notEqual(storageKey('mock'), storageKey('development'))
})

test('깨진 JSON이나 다른 형식의 줄은 버리고 나머지는 씀', () => {
  const storage = fakeStorage()
  const key = storageKey('development')
  storage.setItem(key, '{깨짐')
  assert.deepEqual(createGuestStore(storage, key).list(), [])
  const good = attempt()
  storage.setItem(key, JSON.stringify([good, { word_id: 'w01' }, null, { ...good, schema_version: 99 }]))
  assert.deepEqual(createGuestStore(storage, key).list(), [good])
  assert.equal(isValidAttempt({ ...good, policy: 'P9' }), false)
  assert.equal(isValidAttempt({ ...good, policy: null }), true) // 직접 고른 단어
})

test('저장이 안 되는 브라우저에서도 이번 창에서는 기록이 남음', () => {
  for (const storage of [fakeStorage({ failWrite: true }), fakeStorage({ failRead: true, failWrite: true }), null]) {
    const store = createGuestStore(storage, storageKey('development'))
    store.add(attempt())
    store.add(attempt({ word_id: 'w02' }))
    assert.equal(store.list().length, 2)
    assert.equal(store.persistent, false)
  }
})

test('최대 개수를 넘으면 오래된 것부터 지움', () => {
  const store = createGuestStore(fakeStorage(), storageKey('development'))
  const base = Date.parse('2026-12-30T00:00:00Z')
  for (let i = 0; i < MAX_RECORDS + 3; i++) store.add(attempt({}, new Date(base + i * 1000).toISOString()))
  const list = store.list()
  assert.equal(list.length, MAX_RECORDS)
  assert.equal(list[0].created_at, new Date(base + 3000).toISOString().replace(/\.\d{3}Z$/, 'Z'))
})

test('기록 지우기', () => {
  const storage = fakeStorage()
  const key = storageKey('development')
  const store = createGuestStore(storage, key)
  store.add(attempt())
  store.clear()
  assert.deepEqual(createGuestStore(storage, key).list(), [])
})

test('저장에 실패한 뒤 기록을 지워도 새로고침하면 옛 기록이 다시 나오지 않음', () => {
  const storage = fakeStorage()
  const key = storageKey('development')
  const store = createGuestStore(storage, key)
  store.add(attempt())
  // 저장 공간이 꽉 참 → 이번 창에서만 기록
  const setItem = storage.setItem
  storage.setItem = () => {
    throw new Error('QuotaExceededError')
  }
  store.add(attempt({ word_id: 'w02' }))
  assert.equal(store.persistent, false)

  storage.setItem = setItem
  store.clear()
  assert.deepEqual(createGuestStore(storage, key).list(), [])

  // 지운 뒤에는 다시 저장됨
  assert.equal(store.persistent, true)
  store.add(attempt({ word_id: 'w03' }))
  assert.deepEqual(
    createGuestStore(storage, key).list().map((a) => a.word_id),
    ['w03'],
  )
})

test('저장한 기록을 그대로 summarize에 넣으면 공통 테스트 케이스와 같은 요약', () => {
  const cases = JSON.parse(readFileSync(new URL('../../../shared/policy_cases.json', import.meta.url), 'utf-8'))
  for (const c of cases.summarize_cases) {
    const store = createGuestStore(fakeStorage(), storageKey('development'))
    const base = Date.parse('2026-12-30T00:00:00Z')
    c.attempts.forEach((a, i) => {
      store.add(
        toAttempt({
          result: {
            word_id: a.word_id,
            module: 'A',
            overall: 'hold',
            shape: { verdict: a.shape_verdict },
            position: { verdict: a.position_verdict, direction: null },
            hold_reason: a.hold_reason ?? null,
          },
          sessionId: 's1',
          policy: 'P1',
          now: new Date(base + i * 1000),
          uuid: `c${i}`,
        }),
      )
    })
    assert.deepEqual(summarize(store.list()), c.expected, c.name)
  }
})
