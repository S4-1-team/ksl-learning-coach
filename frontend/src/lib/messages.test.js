import assert from 'node:assert/strict'
import { test } from 'node:test'

import { describeResult, errorText, HOLD_MESSAGE, holdText, positionText, shapeText } from './messages.js'
import { MOCK_RESULTS } from './mockApi.js'

const res = (overrides) => ({
  word_id: 'w01',
  module: 'A',
  overall: 'wrong',
  shape: { verdict: 'correct', score: 0.9, hint_code: null },
  position: { verdict: 'correct', score: 0.9, direction: null },
  hold_reason: null,
  attempt_id: null,
  latency_ms: 100,
  ...overrides,
})

test('보류 이유 5종 모두 문장이 있고, 모르는 코드는 기본 문장', () => {
  for (const code of ['BODY_NOT_VISIBLE', 'HAND_NOT_VISIBLE', 'TOO_FEW_FRAMES', 'LOW_QUALITY', 'UNCERTAIN']) {
    assert.ok(HOLD_MESSAGE[code], code)
    assert.equal(holdText(code), HOLD_MESSAGE[code])
  }
  assert.ok(holdText('NEW_CODE'))
  assert.ok(holdText(null))
})

test('수형: hint_code가 null이거나 모르는 코드면 기본 문장', () => {
  const base = shapeText({ verdict: 'wrong', hint_code: null })
  assert.ok(base)
  assert.equal(shapeText({ verdict: 'wrong', hint_code: 'UNKNOWN' }), base)
  assert.equal(shapeText({ verdict: 'correct', hint_code: null }), '손 모양이 맞아요.')
  assert.equal(shapeText({ verdict: 'hold', hint_code: null }, 'HAND_NOT_VISIBLE'), HOLD_MESSAGE.HAND_NOT_VISIBLE)
})

test('수위: 방향 4가지는 문장과 화살표, null이면 화살표 없음', () => {
  const arrows = { up: '↑', down: '↓', left: '←', right: '→' }
  for (const [direction, arrow] of Object.entries(arrows)) {
    const d = describeResult(res({ position: { verdict: 'wrong', score: 0.3, direction } }))
    assert.equal(d.position.arrow, arrow)
    assert.match(d.position.text, /옮겨 보세요/)
  }
  const none = describeResult(res({ position: { verdict: 'wrong', score: 0.3, direction: null } }))
  assert.equal(none.position.arrow, null)
  assert.ok(positionText({ verdict: 'wrong', direction: null }))
})

test('맞은 수위에는 방향이 와도 화살표를 그리지 않음', () => {
  const d = describeResult(res({ position: { verdict: 'correct', score: 0.9, direction: 'up' } }))
  assert.equal(d.position.arrow, null)
})

test('종합 보류면 보류 문장을 따로 보여 줌', () => {
  const d = describeResult(
    res({
      overall: 'hold',
      shape: { verdict: 'hold', score: null, hint_code: null },
      position: { verdict: 'hold', score: null, direction: null },
      hold_reason: 'BODY_NOT_VISIBLE',
    }),
  )
  assert.equal(d.holdText, HOLD_MESSAGE.BODY_NOT_VISIBLE)
  assert.equal(d.shape.label, '보류')
  assert.notEqual(d.shape.text, d.holdText) // 같은 안내를 세 번 반복하지 않음
  assert.equal(describeResult(res({ overall: 'correct' })).holdText, null)
})

test('가짜 응답 전부 문장으로 바뀜 (빈 문장 없음)', () => {
  for (const r of MOCK_RESULTS) {
    const d = describeResult(res(r))
    assert.ok(d.title && d.shape.text && d.position.text)
  }
})

test('오류 코드 → 문장, 모르는 코드는 기본 문장', () => {
  assert.match(errorText({ code: 'NETWORK_ERROR' }), /서버에 연결하지 못했어요/)
  assert.match(errorText({ code: 'WORD_NOT_FOUND' }), /단어/)
  assert.match(errorText({ code: 'TIMEOUT' }), /응답하지 않아요/)
  assert.ok(errorText({ code: 'SOMETHING' }))
  assert.ok(errorText(undefined))
})

test('한 요소만 보류이고 종합이 틀림이면 그 칸에 보류 이유를 적음', () => {
  const d = describeResult(
    res({
      overall: 'wrong',
      shape: { verdict: 'hold', score: null, hint_code: null },
      position: { verdict: 'wrong', score: 0.3, direction: 'down' },
      hold_reason: 'HAND_NOT_VISIBLE',
    }),
  )
  assert.equal(d.holdText, null)
  assert.equal(d.shape.text, HOLD_MESSAGE.HAND_NOT_VISIBLE)
})
