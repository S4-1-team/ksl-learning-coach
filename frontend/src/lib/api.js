// 서버 API 호출 (docs/api-spec.md 3절, 5.2, 5.3)
// - 개발 중에는 Vite 프록시가 /api 요청을 서버(127.0.0.1:8000)로 넘긴다 (vite.config.js)
// - mock 모드(npm run dev:mock = vite --mode mock)이면 서버 없이 mockApi.js의 가짜 응답을 쓴다
import { mockFetchWords, mockPostJudge } from './mockApi.js'

const USE_MOCK = import.meta.env?.MODE === 'mock'
// 서버가 응답하지 않으면 이 시간 뒤에 오류로 넘긴다 (판정 목표는 2초 이내)
export const REQUEST_TIMEOUT_MS = 10000

// 서버 오류는 명세 3절의 { error: { code, message } } 모양. code로 화면 문장을 고른다 (messages.js)
export class ApiError extends Error {
  constructor(status, code, message) {
    super(message)
    this.name = 'ApiError'
    this.status = status
    this.code = code
  }
}

// fetch 한 번 + 오류를 ApiError로 통일. fetchImpl, timeoutMs는 테스트에서 바꿔 끼우는 용도
export async function requestJson(path, options, fetchImpl = globalThis.fetch, timeoutMs = REQUEST_TIMEOUT_MS) {
  const controller = new AbortController()
  const timer = setTimeout(() => controller.abort(), timeoutMs)
  const timeoutError = () => new ApiError(0, 'TIMEOUT', '서버가 응답하지 않습니다')
  try {
    let res
    try {
      res = await fetchImpl(path, { ...options, signal: controller.signal })
    } catch {
      if (controller.signal.aborted) throw timeoutError()
      throw new ApiError(0, 'NETWORK_ERROR', '서버에 연결하지 못했습니다')
    }

    let body = null
    try {
      body = await res.json()
    } catch {
      // 본문이 JSON이 아님 (프록시 오류 페이지 등)
    }
    if (controller.signal.aborted) throw timeoutError()
    return checkResponse(res, body)
  } finally {
    clearTimeout(timer)
  }
}

function checkResponse(res, body) {
  if (!res.ok) {
    const error = body?.error
    if (error?.code) throw new ApiError(res.status, error.code, error.message ?? '')
    // 서버가 꺼져 있으면 Vite 프록시가 본문 없이 5xx를 준다
    if (res.status >= 500) throw new ApiError(res.status, 'SERVER_UNREACHABLE', '서버에 연결하지 못했습니다')
    throw new ApiError(res.status, 'HTTP_ERROR', `HTTP ${res.status}`)
  }
  if (body === null) throw new ApiError(res.status, 'INVALID_RESPONSE', '응답 형식이 올바르지 않습니다')
  return body
}

// 단어 목록 (order 순서). [{ id, gloss, order, shape_group, position_zone }]
export async function fetchWords() {
  if (USE_MOCK) return mockFetchWords()
  const body = await requestJson('/api/v1/words')
  return body.words
}

// 판정 요청. body는 keypoints.js의 toJudgeRequest 결과
export async function postJudge(body) {
  if (USE_MOCK) return mockPostJudge(body)
  return requestJson('/api/v1/judge', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  })
}
