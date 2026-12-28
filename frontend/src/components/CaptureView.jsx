// 웹캠 촬영 화면: 키포인트 추출 → 명세 형식 JSON (이슈 #19)
// - 웹캠 루프는 state 대신 ref로 처리한다 (프레임마다 다시 그리지 않게)
// - 화면은 거울처럼 보여 주지만(CSS 반전), 검출과 저장은 반전 전 원본 좌표로 한다
// - 영상은 어디에도 보내거나 저장하지 않는다
import { useEffect, useRef, useState } from 'react'

import { toCapture, toFrame, toJudgeRequest } from '../lib/keypoints.js'
import { createLandmarkers } from '../lib/landmarkers.js'

const TARGET_FPS = 30 // 저장 간격 (명세 제안 15~30fps)
const MAX_MS = 5000 // 최대 촬영 길이 5초
const VIS_MIN = 0.5 // 이 값 이상이면 몸 점이 보인 것으로 셈 (요약 표시용)

// 화면에 그릴 몸 연결선: 어깨-팔꿈치-손목, 양 어깨
const BODY_LINES = [
  [11, 12],
  [11, 13],
  [13, 15],
  [12, 14],
  [14, 16],
]
const BODY_INDEXES = [0, 11, 12, 13, 14, 15, 16]

export default function CaptureView() {
  const videoRef = useRef(null)
  const canvasRef = useRef(null)
  const landmarkersRef = useRef(null)
  const recRef = useRef({ active: false, startAt: 0, lastT: -Infinity, frames: [] })

  const [status, setStatus] = useState('loading') // loading | ready | error
  const [errorMessage, setErrorMessage] = useState('')
  const [recording, setRecording] = useState(false)
  const [request, setRequest] = useState(null) // 촬영이 끝난 판정 요청 JSON
  const [wordId, setWordId] = useState('w01')

  // 카메라와 MediaPipe 준비, 검출 루프
  useEffect(() => {
    let cancelled = false
    let rafId = 0
    let stream = null
    let lastVideoTime = -1

    function drawResults(handResult, poseResult) {
      const video = videoRef.current
      const canvas = canvasRef.current
      if (!canvas || !video) return
      if (canvas.width !== video.videoWidth) canvas.width = video.videoWidth
      if (canvas.height !== video.videoHeight) canvas.height = video.videoHeight
      const ctx = canvas.getContext('2d')
      const { width: w, height: h } = canvas
      ctx.clearRect(0, 0, w, h)

      const pose = poseResult?.landmarks?.[0]
      if (pose) {
        ctx.strokeStyle = '#f59e0b'
        ctx.lineWidth = 3
        for (const [a, b] of BODY_LINES) {
          ctx.beginPath()
          ctx.moveTo(pose[a].x * w, pose[a].y * h)
          ctx.lineTo(pose[b].x * w, pose[b].y * h)
          ctx.stroke()
        }
        ctx.fillStyle = '#f59e0b'
        for (const i of BODY_INDEXES) {
          ctx.beginPath()
          ctx.arc(pose[i].x * w, pose[i].y * h, 5, 0, Math.PI * 2)
          ctx.fill()
        }
      }

      ctx.fillStyle = '#38bdf8'
      for (const hand of handResult?.landmarks ?? []) {
        for (const p of hand) {
          ctx.beginPath()
          ctx.arc(p.x * w, p.y * h, 3, 0, Math.PI * 2)
          ctx.fill()
        }
      }
    }

    function finishRecording() {
      const rec = recRef.current
      rec.active = false
      const video = videoRef.current
      const frames = rec.frames
      const durationS = frames.length > 1 ? frames[frames.length - 1].t / 1000 : 0
      const fps = durationS > 0 ? Math.round((frames.length - 1) / durationS) : 0
      const capture = toCapture({ fps, width: video.videoWidth, height: video.videoHeight, frames })
      setRecording(false)
      setRequest({ capture })
    }

    function loop() {
      const video = videoRef.current
      const lm = landmarkersRef.current
      if (video && lm && video.readyState >= 2 && video.currentTime !== lastVideoTime) {
        lastVideoTime = video.currentTime
        const now = performance.now()
        const handResult = lm.hand.detectForVideo(video, now)
        const poseResult = lm.pose.detectForVideo(video, now)
        drawResults(handResult, poseResult)

        const rec = recRef.current
        if (rec.active) {
          const t = now - rec.startAt
          if (t - rec.lastT >= 1000 / TARGET_FPS - 1) {
            rec.frames.push(toFrame(t, handResult, poseResult))
            rec.lastT = t
          }
          if (t >= MAX_MS) finishRecording()
        }
      }
      rafId = requestAnimationFrame(loop)
    }

    async function start() {
      try {
        stream = await navigator.mediaDevices.getUserMedia({
          video: { width: { ideal: 1280 }, height: { ideal: 720 } },
          audio: false,
        })
        if (cancelled) return
        videoRef.current.srcObject = stream
        await videoRef.current.play()

        const landmarkers = await createLandmarkers()
        if (cancelled) {
          landmarkers.hand.close()
          landmarkers.pose.close()
          return
        }
        landmarkersRef.current = landmarkers
        setStatus('ready')
        rafId = requestAnimationFrame(loop)
      } catch (err) {
        if (cancelled) return
        setStatus('error')
        setErrorMessage(
          err?.name === 'NotAllowedError'
            ? '카메라 권한을 허용해 주세요.'
            : err?.name === 'NotFoundError'
              ? '연결된 웹캠을 찾지 못했어요.'
              : `준비 중 오류가 났어요. 인터넷 연결을 확인해 주세요. (${err?.message ?? err})`,
        )
      }
    }

    // 버튼에서 부를 수 있게 ref에 담아 둔다
    recRef.current.finish = finishRecording
    start()

    return () => {
      cancelled = true
      cancelAnimationFrame(rafId)
      stream?.getTracks().forEach((track) => track.stop())
      landmarkersRef.current?.hand.close()
      landmarkersRef.current?.pose.close()
      landmarkersRef.current = null
    }
  }, [])

  function startRecording() {
    setRequest(null)
    recRef.current = { ...recRef.current, active: true, startAt: performance.now(), lastT: -Infinity, frames: [] }
    setRecording(true)
  }

  function stopRecording() {
    if (recRef.current.active) recRef.current.finish()
  }

  function downloadJson() {
    const body = toJudgeRequest({ wordId, sessionId: crypto.randomUUID(), capture: request.capture })
    const blob = new Blob([JSON.stringify(body)], { type: 'application/json' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = `${wordId}_${new Date().toISOString().replace(/[:.]/g, '-')}.json`
    a.click()
    URL.revokeObjectURL(url)
  }

  const summary = request ? summarize(request.capture) : null

  return (
    <section className="capture">
      <div className="stage">
        {/* video와 canvas를 함께 좌우 반전해서 거울처럼 보여 준다. 좌표 자체는 원본 그대로 */}
        <div className="mirror">
          <video ref={videoRef} playsInline muted />
          <canvas ref={canvasRef} />
        </div>
        {status === 'loading' && <p className="overlay">카메라와 모델을 준비하는 중…</p>}
        {status === 'error' && <p className="overlay error">{errorMessage}</p>}
        {recording && <p className="badge">촬영 중 (최대 {MAX_MS / 1000}초)</p>}
      </div>

      <div className="controls">
        <label>
          단어 ID <input value={wordId} onChange={(e) => setWordId(e.target.value)} size={6} />
        </label>
        {!recording ? (
          <button onClick={startRecording} disabled={status !== 'ready'}>
            촬영 시작
          </button>
        ) : (
          <button onClick={stopRecording}>촬영 종료</button>
        )}
        <button onClick={downloadJson} disabled={!request}>
          키포인트 JSON 저장
        </button>
      </div>

      {summary && (
        <dl className="summary">
          <dt>프레임</dt>
          <dd>{summary.frames}개 ({summary.seconds}초, {summary.fps}fps)</dd>
          <dt>손 검출</dt>
          <dd>{summary.handRatio}% 프레임</dd>
          <dt>양 어깨 검출</dt>
          <dd>{summary.shoulderRatio}% 프레임</dd>
          <dt>영상 크기</dt>
          <dd>
            {summary.width}×{summary.height}
          </dd>
        </dl>
      )}
    </section>
  )
}

// 촬영 결과 요약 (화면 확인용)
function summarize(capture) {
  const { frames, fps, width, height } = capture
  const n = frames.length || 1
  const visible = (p) => p && p[3] >= VIS_MIN
  const handFrames = frames.filter((f) => f.hands.length > 0).length
  const shoulderFrames = frames.filter((f) => visible(f.body.l_shoulder) && visible(f.body.r_shoulder)).length
  return {
    frames: frames.length,
    seconds: frames.length ? (frames[frames.length - 1].t / 1000).toFixed(1) : '0',
    fps,
    width,
    height,
    handRatio: Math.round((handFrames / n) * 100),
    shoulderRatio: Math.round((shoulderFrames / n) * 100),
  }
}
