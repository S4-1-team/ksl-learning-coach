import assert from 'node:assert/strict'
import { test } from 'node:test'

import { framingHint } from './framing.js'

// 어깨(11, 12번)만 원하는 값으로 둔 33점 포즈
const pose = (lx, rx, visibility = 0.99) =>
  Array.from({ length: 33 }, (_, i) => {
    if (i === 11) return { x: lx, y: 0.6, z: 0, visibility }
    if (i === 12) return { x: rx, y: 0.6, z: 0, visibility }
    return { x: 0.5, y: 0.5, z: 0, visibility: 0.99 }
  })

const WIDE = 16 / 9
const STD = 4 / 3

test('시험에서 나온 거리(16:9에서 어깨 너비 0.30~0.44)는 안내 없음', () => {
  for (const width of [0.3, 0.37, 0.44]) {
    assert.equal(framingHint(pose(0.5 + width / 2, 0.5 - width / 2), WIDE), '', String(width))
  }
})

test('4:3 웹캠에서도 같은 거리면 안내 없음 (좌우가 잘려 너비 값이 1.33배)', () => {
  for (const width16x9 of [0.3, 0.37, 0.44]) {
    const width = (width16x9 * WIDE) / STD
    assert.equal(framingHint(pose(0.5 + width / 2, 0.5 - width / 2), STD), '', String(width))
  }
})

test('너무 가까우면 뒤로, 너무 멀면 앞으로', () => {
  assert.match(framingHint(pose(0.76, 0.24), WIDE), /뒤로/)
  assert.match(framingHint(pose(0.6, 0.4), WIDE), /앞으로/)
  assert.match(framingHint(pose(0.85, 0.15), STD), /뒤로/)
})

test('몸을 못 찾거나 어깨가 안 보이면 안내', () => {
  assert.match(framingHint(undefined), /몸이 보이지 않아요/)
  assert.match(framingHint(pose(0.68, 0.32, 0.2)), /어깨/)
})
