// 서버 없이 화면을 만들 때 쓰는 가짜 응답 (npm run dev:mock)
// 응답 모양은 docs/api-spec.md 5.2, 5.3과 같다. 촬영할 때마다 MOCK_RESULTS를 차례로 돌려줘서
// 맞음, 틀림(수형, 수위 방향 4가지), 보류 5종 화면을 모두 확인할 수 있다.

// server/app/words.json(#36) 중 처음 해볼 단어 10개. 걷다(w07) 대신 회사(w20)
const MOCK_WORDS = [
  { id: 'w01', gloss: '이마', order: 1, shape_group: '검지', position_zone: 'face' },
  { id: 'w02', gloss: '술', order: 2, shape_group: '검지중지', position_zone: 'face' },
  { id: 'w03', gloss: '생각', order: 3, shape_group: '검지', position_zone: 'face' },
  { id: 'w04', gloss: '알다', order: 4, shape_group: '편손', position_zone: 'torso' },
  { id: 'w05', gloss: '여자', order: 5, shape_group: '새끼', position_zone: 'torso' },
  { id: 'w06', gloss: '깨끗하다', order: 6, shape_group: '편손', position_zone: 'face' },
  { id: 'w20', gloss: '회사', order: 20, shape_group: '검지중지', position_zone: 'torso' },
  { id: 'w08', gloss: '바쁘다', order: 8, shape_group: '편손', position_zone: 'torso' },
  { id: 'w09', gloss: '딸', order: 9, shape_group: '새끼', position_zone: 'torso' },
  { id: 'w10', gloss: '코', order: 10, shape_group: '검지', position_zone: 'face' },
]

const shape = (verdict, score = null, hint_code = null) => ({ verdict, score, hint_code })
const position = (verdict, score = null, direction = null) => ({ verdict, score, direction })
const hold = (reason) => ({ overall: 'hold', shape: shape('hold'), position: position('hold'), hold_reason: reason })

export const MOCK_RESULTS = [
  { overall: 'correct', shape: shape('correct', 0.91), position: position('correct', 0.88), hold_reason: null },
  { overall: 'wrong', shape: shape('wrong', 0.42), position: position('correct', 0.86), hold_reason: null },
  { overall: 'wrong', shape: shape('correct', 0.83), position: position('wrong', 0.35, 'up'), hold_reason: null },
  { overall: 'wrong', shape: shape('correct', 0.8), position: position('wrong', 0.4, 'down'), hold_reason: null },
  { overall: 'wrong', shape: shape('wrong', 0.3), position: position('wrong', 0.38, 'left'), hold_reason: null },
  { overall: 'wrong', shape: shape('correct', 0.85), position: position('wrong', 0.44, 'right'), hold_reason: null },
  hold('BODY_NOT_VISIBLE'),
  hold('HAND_NOT_VISIBLE'),
  hold('TOO_FEW_FRAMES'),
  hold('LOW_QUALITY'),
  hold('UNCERTAIN'),
]

const MOCK_DELAY_MS = 500
const wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms))
let nextIndex = 0

export async function mockFetchWords() {
  await wait(200)
  return MOCK_WORDS.map((word) => ({ ...word }))
}

export async function mockPostJudge(body) {
  await wait(MOCK_DELAY_MS)
  const result = structuredClone(MOCK_RESULTS[nextIndex % MOCK_RESULTS.length])
  nextIndex += 1
  return { word_id: body.word_id, module: 'A', ...result, attempt_id: null, latency_ms: MOCK_DELAY_MS }
}
