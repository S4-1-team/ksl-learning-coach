import assert from 'node:assert/strict'
import { test } from 'node:test'

import { DEFAULT_POLICY, masteredIds, pickNext, policyForAttempt, policyFromUrl } from './nextWord.js'

const words = [
  { id: 'w01', shape_group: '검지', position_zone: 'face' },
  { id: 'w02', shape_group: '편손', position_zone: 'torso' },
  { id: 'w03', shape_group: '검지', position_zone: 'torso' },
  { id: 'w04', shape_group: '새끼', position_zone: 'face' },
]
const a = (word_id, shape_verdict, position_verdict = 'correct') => ({ word_id, shape_verdict, position_verdict })

test('기록이 없으면 목록 첫 단어', () => {
  for (const policy of ['P1', 'P2', 'P3']) assert.deepEqual(pickNext(policy, words, []), { wordId: 'w01', again: false })
})

test('P1: 직전 단어 다음 단어', () => {
  assert.deepEqual(pickNext('P1', words, [a('w01', 'wrong')]), { wordId: 'w02', again: false })
})

test('P2: 직전 단어가 틀렸으면 같은 단어 한 번 더', () => {
  assert.deepEqual(pickNext('P2', words, [a('w01', 'wrong')]), { wordId: 'w01', again: true })
  assert.deepEqual(pickNext('P2', words, [a('w01', 'correct')]), { wordId: 'w02', again: false })
})

test('P3: 많이 틀린 수형 그룹의 다른 단어', () => {
  assert.deepEqual(pickNext('P3', words, [a('w01', 'wrong')]), { wordId: 'w03', again: false })
})

test('모든 단어를 습득하면 null, 습득한 단어 목록', () => {
  const all = words.flatMap((w) => Array.from({ length: 5 }, () => a(w.id, 'correct')))
  assert.equal(pickNext('P1', words, all), null)
  assert.deepEqual([...masteredIds(words, all)], ['w01', 'w02', 'w03', 'w04'])
  assert.deepEqual([...masteredIds(words, [])], [])
})

test('주소의 ?policy= 값, 없거나 틀리면 기본 정책', () => {
  assert.equal(policyFromUrl('?policy=p1'), 'P1')
  assert.equal(policyFromUrl('?policy=P9'), DEFAULT_POLICY)
  assert.equal(policyFromUrl(''), DEFAULT_POLICY)
})

test('기록의 정책: 추천한 단어를 찍었을 때만 넣고, 직접 고른 다른 단어면 null', () => {
  assert.equal(policyForAttempt('P3', words, [], 'w01'), 'P3') // 기록이 없으면 첫 단어 추천
  assert.equal(policyForAttempt('P3', words, [], 'w04'), null)
  const before = [a('w01', 'wrong')]
  assert.equal(policyForAttempt('P2', words, before, 'w01'), 'P2') // 틀린 단어 한 번 더
  assert.equal(policyForAttempt('P3', words, before, 'w03'), 'P3') // 같은 수형 그룹
  assert.equal(policyForAttempt('P3', words, before, 'w02'), null)
})
