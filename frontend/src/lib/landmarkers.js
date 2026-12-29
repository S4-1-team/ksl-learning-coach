// MediaPipe Hand / Pose Landmarker 준비.
// WASM은 설치한 패키지와 같은 버전을 CDN에서 받고, 모델 파일은 Google 저장소에서 받는다.
// (모델을 저장소에 넣을지는 아직 미정이라 지금은 CDN 사용)
import { FilesetResolver, HandLandmarker, PoseLandmarker } from '@mediapipe/tasks-vision'

const TASKS_VISION_VERSION = '1.5.0' // package.json과 같은 버전
const WASM_URL = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${TASKS_VISION_VERSION}/wasm`
const HAND_MODEL_URL =
  'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task'
const POSE_MODEL_URL =
  'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task'

export async function createLandmarkers() {
  const vision = await FilesetResolver.forVisionTasks(WASM_URL)
  // 하나가 실패해도 다른 하나가 끝날 때까지 기다렸다가, 만들어진 쪽은 닫고 오류를 던진다
  const results = await Promise.allSettled([
    HandLandmarker.createFromOptions(vision, {
      baseOptions: { modelAssetPath: HAND_MODEL_URL, delegate: 'GPU' },
      runningMode: 'VIDEO',
      numHands: 2,
    }),
    PoseLandmarker.createFromOptions(vision, {
      baseOptions: { modelAssetPath: POSE_MODEL_URL, delegate: 'GPU' },
      runningMode: 'VIDEO',
      numPoses: 1,
    }),
  ])
  const failed = results.find((r) => r.status === 'rejected')
  if (failed) {
    for (const r of results) if (r.status === 'fulfilled') r.value.close()
    throw failed.reason
  }
  const [hand, pose] = results.map((r) => r.value)
  return { hand, pose }
}
