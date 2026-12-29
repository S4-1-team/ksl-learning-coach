import assert from 'node:assert/strict'
import { test } from 'node:test'

import { ApiError, requestJson } from './api.js'

// fetch 대신 쓰는 가짜 응답
const reply = (status, body) => async () => ({
  ok: status >= 200 && status < 300,
  status,
  json: async () => {
    if (body === undefined) throw new SyntaxError('no json')
    return body
  },
})

test('성공하면 본문 JSON을 그대로 돌려줌', async () => {
  const body = await requestJson('/api/v1/words', undefined, reply(200, { words: [] }))
  assert.deepEqual(body, { words: [] })
})

test('명세 3절 오류 모양이면 code와 status를 담은 ApiError', async () => {
  const fetchImpl = reply(404, { error: { code: 'WORD_NOT_FOUND', message: '없는 단어입니다' } })
  await assert.rejects(requestJson('/api/v1/judge', {}, fetchImpl), (err) => {
    assert.ok(err instanceof ApiError)
    assert.equal(err.status, 404)
    assert.equal(err.code, 'WORD_NOT_FOUND')
    return true
  })
})

test('연결 자체가 안 되면 NETWORK_ERROR', async () => {
  const fetchImpl = async () => {
    throw new TypeError('Failed to fetch')
  }
  await assert.rejects(requestJson('/api/v1/words', undefined, fetchImpl), { code: 'NETWORK_ERROR', status: 0 })
})

test('서버가 꺼져서 프록시가 본문 없는 5xx를 주면 SERVER_UNREACHABLE', async () => {
  await assert.rejects(requestJson('/api/v1/words', undefined, reply(502)), { code: 'SERVER_UNREACHABLE' })
})

test('200인데 JSON이 아니면 INVALID_RESPONSE', async () => {
  await assert.rejects(requestJson('/api/v1/words', undefined, reply(200)), { code: 'INVALID_RESPONSE' })
})

test('서버가 제한 시간 안에 응답하지 않으면 TIMEOUT', async () => {
  // signal이 끊길 때까지 응답하지 않는 가짜 fetch
  const hang = (path, options) =>
    new Promise((_, reject) => {
      options.signal.addEventListener('abort', () => reject(new DOMException('aborted', 'AbortError')))
    })
  const started = Date.now()
  await assert.rejects(requestJson('/api/v1/judge', { method: 'POST' }, hang, 30), { code: 'TIMEOUT', status: 0 })
  assert.ok(Date.now() - started < 1000)
})

test('응답이 오면 제한 시간 타이머는 정리됨 (요청이 끝난 뒤 끊기지 않음)', async () => {
  let signal
  const fetchImpl = async (path, options) => {
    signal = options.signal
    return reply(200, { words: [] })()
  }
  const body = await requestJson('/api/v1/words', undefined, fetchImpl, 30)
  assert.deepEqual(body, { words: [] })
  await new Promise((r) => setTimeout(r, 60))
  assert.equal(signal.aborted, false)
})
