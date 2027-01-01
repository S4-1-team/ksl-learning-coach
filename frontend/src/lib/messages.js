// 서버가 준 코드 → 화면 문장 (docs/api-spec.md 5.3)
// 서버는 문장을 보내지 않고 코드만 보낸다. 문장은 모두 이 파일에서 만든다.

export const VERDICT_LABEL = { correct: '맞음', wrong: '틀림', hold: '보류' }

export const OVERALL_TITLE = {
  correct: '잘했어요! 손 모양과 위치 모두 맞았어요',
  wrong: '아쉬워요. 틀린 부분을 확인하고 다시 해 봐요',
  hold: '다시 촬영이 필요해요',
}

// 보류 이유 5종 (명세 5.3 표 순서)
export const HOLD_MESSAGE = {
  BODY_NOT_VISIBLE: '상체가 화면에 다 나오지 않았어요. 카메라에서 조금 떨어져서 어깨와 팔꿈치가 보이게 해 주세요.',
  // 한 손 단어를 왼손으로 해도 이 보류가 나온다 (시범이 오른손이라 비교할 손이 없음)
  HAND_NOT_VISIBLE: '손이 잘 보이지 않았어요. 손이 화면 안에 들어오게 하고, 한 손 단어는 오른손으로 다시 촬영해 주세요.',
  TOO_FEW_FRAMES: '촬영이 너무 짧았어요. 동작을 끝까지 하고 촬영을 마쳐 주세요.',
  LOW_QUALITY: '인식이 불안정했어요. 조명을 밝게 하고 배경이 단순한 곳에서 다시 촬영해 주세요.',
  UNCERTAIN: '판정하기 애매했어요. 한 번 더 촬영해 주세요.',
}
const HOLD_DEFAULT = '판정하지 못했어요. 다시 촬영해 주세요.'

// 수형이 틀린 이유(hint_code)별 문장. 코드 범위는 아직 미정(명세 7절)이고,
// 기준선 A는 이유를 구분하지 않아 null을 보낸다. 없는 코드나 null이면 기본 문장을 쓴다.
export const HINT_MESSAGE = {}
const SHAPE_WRONG_DEFAULT = '손 모양이 시범과 달라요. 손가락을 펴고 접은 모양을 다시 확인해 보세요.'

// 수위 방향은 사용자 기준이고, 화면이 거울이라 화면 방향과 같다. 화살표를 그대로 그린다
export const DIRECTION = {
  up: { arrow: '↑', text: '위로' },
  down: { arrow: '↓', text: '아래로' },
  left: { arrow: '←', text: '왼쪽으로' },
  right: { arrow: '→', text: '오른쪽으로' },
}

export function holdText(reason) {
  return HOLD_MESSAGE[reason] ?? HOLD_DEFAULT
}

export function shapeText(shape, holdReason) {
  if (shape.verdict === 'correct') return '손 모양이 맞아요.'
  if (shape.verdict === 'wrong') return HINT_MESSAGE[shape.hint_code] ?? SHAPE_WRONG_DEFAULT
  return holdText(holdReason)
}

export function positionText(position, holdReason) {
  if (position.verdict === 'correct') return '손 위치가 맞아요.'
  if (position.verdict === 'wrong') {
    const dir = DIRECTION[position.direction]
    return dir ? `손을 조금 ${dir.text} 옮겨 보세요.` : '손 위치가 시범과 달라요. 시범 위치를 다시 확인해 보세요.'
  }
  return holdText(holdReason)
}

// 판정 응답 → 결과 화면에 그릴 값
// 종합 보류면 보류 안내는 위에 한 번만 보여 주고, 수형·수위 칸에는 짧게 적는다
const ITEM_HOLD_SHORT = '판정하지 못했어요.'

export function describeResult(res) {
  const holdReason = res.hold_reason
  const itemText = (verdict, text) => (verdict === 'hold' && res.overall === 'hold' ? ITEM_HOLD_SHORT : text)
  return {
    overall: res.overall,
    title: OVERALL_TITLE[res.overall] ?? OVERALL_TITLE.hold,
    holdText: res.overall === 'hold' ? holdText(holdReason) : null,
    shape: {
      verdict: res.shape.verdict,
      label: VERDICT_LABEL[res.shape.verdict] ?? res.shape.verdict,
      text: itemText(res.shape.verdict, shapeText(res.shape, holdReason)),
    },
    position: {
      verdict: res.position.verdict,
      label: VERDICT_LABEL[res.position.verdict] ?? res.position.verdict,
      text: itemText(res.position.verdict, positionText(res.position, holdReason)),
      arrow: res.position.verdict === 'wrong' ? (DIRECTION[res.position.direction]?.arrow ?? null) : null,
    },
  }
}

// API 오류(api.js의 ApiError) → 화면 문장
const ERROR_MESSAGE = {
  NETWORK_ERROR: '서버에 연결하지 못했어요. 서버가 켜져 있는지 확인하고 다시 시도해 주세요.',
  TIMEOUT: '서버가 응답하지 않아요. 잠시 뒤 다시 보내 주세요.',
  SERVER_UNREACHABLE: '서버에 연결하지 못했어요. 서버가 켜져 있는지 확인하고 다시 시도해 주세요.',
  INVALID_FRAMES: '촬영 데이터를 보내지 못했어요. 다시 촬영해 주세요.',
  INVALID_REQUEST: '촬영 데이터를 보내지 못했어요. 다시 촬영해 주세요.',
  INVALID_WORD_ID: '선택한 단어를 찾지 못했어요. 단어를 다시 골라 주세요.',
  WORD_NOT_FOUND: '선택한 단어를 찾지 못했어요. 단어를 다시 골라 주세요.',
  REFERENCE_NOT_FOUND: '이 단어는 아직 시범이 없어서 판정할 수 없어요. 다른 단어를 골라 주세요.',
  UNPROCESSABLE_KEYPOINTS: '촬영한 동작을 판정할 수 없었어요. 다시 촬영해 주세요.',
}
const ERROR_DEFAULT = '서버에서 오류가 났어요. 잠시 뒤 다시 시도해 주세요.'

export function errorText(error) {
  return ERROR_MESSAGE[error?.code] ?? ERROR_DEFAULT
}
