// MediaPipe 결과 → API 명세(docs/api-spec.md 4절) 형식 변환.
// 순수 함수만 두어서 브라우저 없이 `npm test`로 확인할 수 있게 한다.

// 몸 7점: 명세의 이름 키와 MediaPipe Pose 번호.
// MediaPipe의 left/right는 사람(사용자) 기준이라 명세의 l_/r_와 그대로 맞는다.
export const BODY_POINTS = [
  ['nose', 0],
  ['l_shoulder', 11],
  ['r_shoulder', 12],
  ['l_elbow', 13],
  ['r_elbow', 14],
  ['l_wrist', 15],
  ['r_wrist', 16],
]

export const HAND_POINT_COUNT = 21

// 소수점 4자리 (전송 크기 절약)
export function round4(v) {
  return Math.round(v * 10000) / 10000
}

// 포즈 한 명분 랜드마크(33점) → body. 사람을 못 찾으면 키 7개를 모두 null로.
export function toBody(poseLandmarks) {
  const body = {}
  for (const [name, index] of BODY_POINTS) {
    const p = poseLandmarks?.[index]
    body[name] = p ? [round4(p.x), round4(p.y), round4(p.z), round4(p.visibility ?? 0)] : null
  }
  return body
}

// 손 결과 → hands 목록. 좌우 라벨은 보내지 않는다 (서버 전처리가 정함).
// score는 handedness의 점수: 브라우저 Hand Landmarker는 손별 검출 신뢰도를 따로 주지 않는다.
export function toHands(handResult) {
  const landmarks = handResult?.landmarks ?? []
  return landmarks
    .map((points, i) => ({
      points: points.map((p) => [round4(p.x), round4(p.y), round4(p.z)]),
      score: round4(handResult.handedness?.[i]?.[0]?.score ?? 0),
    }))
    .filter((hand) => hand.points.length === HAND_POINT_COUNT)
}

// 프레임 하나. t는 촬영 시작 후 경과 밀리초.
export function toFrame(t, handResult, poseResult) {
  return {
    t: Math.round(t),
    hands: toHands(handResult),
    body: toBody(poseResult?.landmarks?.[0]),
  }
}

// 판정 요청의 capture 부분.
export function toCapture({ fps, width, height, frames }) {
  return { fps, width, height, frames }
}

// 판정 요청 본문 (POST /api/v1/judge).
export function toJudgeRequest({ wordId, sessionId, capture }) {
  return { word_id: wordId, session_id: sessionId, capture }
}

// 첫 프레임과 마지막 프레임 사이 간격으로 fps 계산 (첫 프레임 t가 0이 아닐 수 있음)
// 프레임이 2개 이상이면 최소 1. 반올림해서 0이 되면 서버가 400을 돌려주기 때문
export function measureFps(frames) {
  if (frames.length < 2) return 0
  const spanS = (frames[frames.length - 1].t - frames[0].t) / 1000
  if (spanS <= 0) return 1
  return Math.max(1, Math.round((frames.length - 1) / spanS))
}
