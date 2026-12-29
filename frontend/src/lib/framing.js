// 촬영 전 자리 안내 (이슈 #21, docs/webcam-test.md)
// 환경 시험에서 어깨 너비(영상 너비 대비)는 0.30~0.44였다.
// 평소 자세에서는 안내가 뜨지 않도록 그보다 조금 넓게 잡았다. 촬영을 막지는 않고 안내만 한다.
export const SHOULDER_WIDTH_MIN = 0.26
export const SHOULDER_WIDTH_MAX = 0.48
const VIS_MIN = 0.5

const L_SHOULDER = 11
const R_SHOULDER = 12

// pose: Pose Landmarker의 landmarks[0] (33점). 자리가 괜찮으면 빈 문자열
export function framingHint(pose) {
  if (!pose) return '몸이 보이지 않아요. 카메라 앞에 앉아 주세요.'
  const l = pose[L_SHOULDER]
  const r = pose[R_SHOULDER]
  if (!l || !r || (l.visibility ?? 1) < VIS_MIN || (r.visibility ?? 1) < VIS_MIN) {
    return '양 어깨가 화면에 나오게 해 주세요.'
  }
  const width = Math.abs(l.x - r.x)
  if (width > SHOULDER_WIDTH_MAX) return '조금 뒤로 물러나 주세요. 팔꿈치까지 보이면 좋아요.'
  if (width < SHOULDER_WIDTH_MIN) return '조금 앞으로 와 주세요.'
  return ''
}
