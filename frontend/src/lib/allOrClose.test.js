import assert from 'node:assert/strict'
import { test } from 'node:test'

import { allOrClose } from './allOrClose.js'

const item = (name, log) => ({ name, close: () => log.push(`close ${name}`) })
const later = (ms, fn) => new Promise((resolve, reject) => setTimeout(() => fn(resolve, reject), ms))

test('둘 다 성공하면 순서대로 돌려주고 아무것도 닫지 않음', async () => {
  const log = []
  const [a, b] = await allOrClose([later(5, (ok) => ok(item('hand', log))), later(1, (ok) => ok(item('pose', log)))])
  assert.deepEqual([a.name, b.name], ['hand', 'pose'])
  assert.deepEqual(log, [])
})

test('하나가 실패하면 다른 쪽이 끝나기 전에 바로 오류', async () => {
  const log = []
  const slow = later(200, (ok) => ok(item('pose', log)))
  const started = Date.now()
  await assert.rejects(allOrClose([later(1, (_, fail) => fail(new Error('hand 실패'))), slow]), /hand 실패/)
  assert.ok(Date.now() - started < 150, '느린 쪽을 기다리지 않아야 함')
  await slow
  await new Promise((r) => setTimeout(r, 0))
  assert.deepEqual(log, ['close pose']) // 실패 뒤에 만들어진 것도 닫음
})

test('먼저 만들어진 쪽은 실패할 때 닫음', async () => {
  const log = []
  await assert.rejects(
    allOrClose([later(1, (ok) => ok(item('hand', log))), later(10, (_, fail) => fail(new Error('pose 실패')))]),
    /pose 실패/,
  )
  assert.deepEqual(log, ['close hand'])
})
