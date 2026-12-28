import assert from 'node:assert/strict'
import { test } from 'node:test'

import { BODY_POINTS, round4, toBody, toFrame, toHands, toJudgeRequest } from './keypoints.js'

const point = (x, y, z = 0, visibility = 1) => ({ x, y, z, visibility })
const pose33 = () => Array.from({ length: 33 }, (_, i) => point(i / 100, i / 50, -0.1, 0.9))
const hand21 = (x0 = 0.3) => Array.from({ length: 21 }, (_, i) => point(x0 + i / 1000, 0.8, -0.01))

test('소수점 4자리로 반올림', () => {
  assert.equal(round4(0.123456), 0.1235)
  assert.equal(round4(-0.00004), -0)
})

test('몸: 명세의 이름 키 7개, [x, y, z, visibility] 4칸, MediaPipe 번호와 맞음', () => {
  const body = toBody(pose33())
  assert.deepEqual(Object.keys(body), BODY_POINTS.map(([name]) => name))
  assert.deepEqual(body.l_shoulder, [0.11, 0.22, -0.1, 0.9]) // 11번
  assert.deepEqual(body.r_wrist, [0.16, 0.32, -0.1, 0.9]) // 16번
})

test('몸을 못 찾으면 키 7개 모두 null ({} 아님)', () => {
  const body = toBody(undefined)
  assert.equal(Object.keys(body).length, 7)
  assert.ok(Object.values(body).every((v) => v === null))
})

test('손: 라벨 없이 points 21점 [x, y, z] + score', () => {
  const hands = toHands({
    landmarks: [hand21(0.3), hand21(0.6)],
    handedness: [[{ score: 0.97, categoryName: 'Right' }], [{ score: 0.88, categoryName: 'Left' }]],
  })
  assert.equal(hands.length, 2)
  assert.deepEqual(Object.keys(hands[0]), ['points', 'score'])
  assert.equal(hands[0].points.length, 21)
  assert.equal(hands[0].points[0].length, 3)
  assert.equal(hands[1].score, 0.88)
})

test('손이 없으면 빈 목록', () => {
  assert.deepEqual(toHands({ landmarks: [], handedness: [] }), [])
  assert.deepEqual(toHands(undefined), [])
})

test('프레임과 판정 요청 모양이 명세와 같음', () => {
  const frame = toFrame(33.4, { landmarks: [hand21()], handedness: [[{ score: 0.9 }]] }, { landmarks: [pose33()] })
  assert.deepEqual(Object.keys(frame), ['t', 'hands', 'body'])
  assert.equal(frame.t, 33)

  const req = toJudgeRequest({ wordId: 'w01', sessionId: 's1', capture: { fps: 30, width: 1280, height: 720, frames: [frame] } })
  assert.deepEqual(Object.keys(req), ['word_id', 'session_id', 'capture'])
  assert.deepEqual(Object.keys(req.capture), ['fps', 'width', 'height', 'frames'])
  assert.equal('mirrored' in req.capture, false)
})
