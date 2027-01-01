// 웹캠 촬영 화면: 키포인트 추출 → 명세 형식 JSON (이슈 #19)
// - 촬영이 끝나면 onCaptured({ wordId, capture })로 넘긴다. 판정 요청은 App이 한다 (이슈 #20)
// - 웹캠 루프는 state 대신 ref로 처리한다 (프레임마다 다시 그리지 않게)
// - 화면은 거울처럼 보여 주지만(CSS 반전), 검출과 저장은 반전 전 원본 좌표로 한다
// - 영상은 어디에도 보내거나 저장하지 않는다
import { useEffect, useRef, useState } from 'react'

import { framingHint } from '../lib/framing.js'
import { measureFps, toCapture, toFrame, toJudgeRequest } from '../lib/keypoints.js'
import { createLandmarkers } from '../lib/landmarkers.js'

const TARGET_FPS = 30 // 저장 간격 (명세 제안 15~30fps)
const MAX_MS = 5000 // 최대 촬영 길이 5초
// fps는 프레임 2개 이상이어야 잴 수 있다. 그보다 적으면 fps가 0이 돼서 서버가 400을 돌려주므로 빈 촬영으로 본다
const MIN_FRAMES = 2
const VIS_MIN = 0.5 // 이 값 이상이면 몸 점이 보인 것으로 셈 (요약 표시용)
// 촬영 시작을 누르고 손을 올리기까지 0.6~1.6초 걸려서(docs/webcam-test.md) 카운트다운 뒤에 촬영한다
const COUNTDOWN_S = 3

// 화면에 그릴 몸 연결선: 어깨-팔꿈치-손목, 양 어깨
const BODY_LINES = [
  [11, 12],
  [11, 13],
  [13, 15],
  [12, 14],
  [14, 16],
]
const BODY_INDEXES = [0, 11, 12, 13, 14, 15, 16]

export default function CaptureView({ wordId, disabled = false, onCaptured, onRecordingChange, onRecordingStart }) {
  const videoRef = useRef(null)
  const canvasRef = useRef(null)
  const landmarkersRef = useRef(null)
  const recRef = useRef({ active: false, startAt: 0, lastT: -Infinity, frames: [], timer: 0, wordId: '' })
  // 웹캠 루프(아래 effect) 안에서 최신 콜백을 부르기 위해 ref에 담아 둔다
  const onCapturedRef = useRef(onCaptured)
  const onRecordingChangeRef = useRef(onRecordingChange)
  const onRecordingStartRef = useRef(onRecordingStart)
  const countdownTimerRef = useRef(0)

  const [status, setStatus] = useState('loading') // loading | ready | error
  const [errorMessage, setErrorMessage] = useState('')
  const [notice, setNotice] = useState('') // 촬영 관련 안내 (오류 화면과 별개)
  const [recording, setRecording] = useState(false)
  const [countdown, setCountdown] = useState(0) // 남은 초. 0이면 카운트다운 아님
  const [framing, setFraming] = useState('') // 촬영 전 자리 안내
  const [hasRecorded, setHasRecorded] = useState(false) // 한 번이라도 촬영했는지 (환경 문구는 첫 촬영 전에만)
  const [request, setRequest] = useState(null) // 마지막 촬영 { wordId, capture }

  useEffect(() => {
    onCapturedRef.current = onCaptured
    onRecordingChangeRef.current = onRecordingChange
    onRecordingStartRef.current = onRecordingStart
  })

  // 카운트다운도 촬영 중으로 본다 (그동안 단어를 못 바꾸게)
  const busy = recording || countdown > 0
  useEffect(() => {
    onRecordingChangeRef.current?.(busy)
  }, [busy])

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

    function stopStream() {
      stream?.getTracks().forEach((track) => track.stop())
      stream = null
    }

    function finishRecording() {
      const rec = recRef.current
      if (!rec.active) return
      rec.active = false
      clearTimeout(rec.timer)
      setRecording(false)
      const video = videoRef.current
      const frames = rec.frames
      // 프레임이 2개 미만이면 저장할 요청을 만들지 않는다.
      // 2개 이상이면 적어도 그대로 둔다 (서버가 TOO_FEW_FRAMES 보류로 처리)
      if (frames.length < MIN_FRAMES) {
        setNotice('촬영된 프레임이 너무 적어요. 다시 촬영해 주세요.')
        return
      }
      const fps = measureFps(frames)
      const capture = toCapture({ fps, width: video.videoWidth, height: video.videoHeight, frames })
      // 촬영을 시작할 때의 단어로 보낸다 (촬영 중에 단어를 바꿔도 섞이지 않게)
      const captured = { wordId: rec.wordId, capture }
      setRequest(captured)
      onCapturedRef.current?.(captured)
    }

    function failDetection(err) {
      console.error('키포인트 검출 오류', err?.name ?? err)
      const rec = recRef.current
      rec.active = false
      clearTimeout(rec.timer)
      setRecording(false)
      clearInterval(countdownTimerRef.current)
      setCountdown(0)
      stopStream()
      landmarkersRef.current?.hand.close()
      landmarkersRef.current?.pose.close()
      landmarkersRef.current = null
      setStatus('error')
      setErrorMessage('키포인트 검출 중 오류가 났어요. 페이지를 새로고침해 주세요.')
    }

    function loop() {
      const video = videoRef.current
      const lm = landmarkersRef.current
      if (video && lm && video.readyState >= 2 && video.currentTime !== lastVideoTime) {
        lastVideoTime = video.currentTime
        const now = performance.now()
        let handResult, poseResult
        try {
          handResult = lm.hand.detectForVideo(video, now)
          poseResult = lm.pose.detectForVideo(video, now)
        } catch (err) {
          // 검출이 실패하면 루프를 멈추고 오류 화면으로 (그대로 두면 새로고침 전까지 촬영이 안 됨)
          failDetection(err)
          return
        }
        drawResults(handResult, poseResult)

        const rec = recRef.current
        // 촬영 중이 아닐 때만 자리 안내를 갱신한다 (같은 문장이면 React가 다시 그리지 않음)
        if (!rec.active) setFraming(framingHint(poseResult?.landmarks?.[0], video.videoWidth / video.videoHeight))
        if (rec.active) {
          const t = now - rec.startAt
          // 최대 길이를 넘은 프레임은 넣지 않고 바로 끝낸다
          if (t > MAX_MS) finishRecording()
          else if (t - rec.lastT >= 1000 / TARGET_FPS - 1) {
            rec.frames.push(toFrame(t, handResult, poseResult))
            rec.lastT = t
          }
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
        if (cancelled) {
          stopStream()
          return
        }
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
        stopStream() // 카메라를 받은 뒤 실패해도 카메라를 끈다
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
      clearInterval(countdownTimerRef.current)
      clearTimeout(recRef.current.timer)
      recRef.current.active = false
      stopStream()
      landmarkersRef.current?.hand.close()
      landmarkersRef.current?.pose.close()
      landmarkersRef.current = null
    }
  }, [])

  // 카운트다운 중에는 이전 결과와 촬영 요약을 그대로 둔다 (취소하면 그대로 남게)
  function startCountdown() {
    let left = COUNTDOWN_S
    setCountdown(left)
    countdownTimerRef.current = setInterval(() => {
      left -= 1
      if (left > 0) {
        setCountdown(left)
        return
      }
      clearInterval(countdownTimerRef.current)
      setCountdown(0)
      startRecording()
    }, 1000)
  }

  function cancelCountdown() {
    clearInterval(countdownTimerRef.current)
    setCountdown(0)
  }

  function startRecording() {
    // 실제 촬영이 시작될 때 이전 촬영과 결과를 지운다
    setRequest(null)
    setNotice('')
    setHasRecorded(true)
    onRecordingStartRef.current?.()
    // 영상 프레임이 멈춰도 최대 길이에서 끝나도록 타이머를 따로 둔다
    const timer = setTimeout(() => recRef.current.finish?.(), MAX_MS)
    recRef.current = {
      ...recRef.current,
      active: true,
      startAt: performance.now(),
      lastT: -Infinity,
      frames: [],
      timer,
      wordId,
    }
    setRecording(true)
  }

  function stopRecording() {
    if (recRef.current.active) recRef.current.finish()
  }

  function downloadJson() {
    const body = toJudgeRequest({ wordId: request.wordId, sessionId: crypto.randomUUID(), capture: request.capture })
    const blob = new Blob([JSON.stringify(body)], { type: 'application/json' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = `${request.wordId}_${new Date().toISOString().replace(/[:.]/g, '-')}.json`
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
        {countdown > 0 && (
          <p className="countdown" aria-live="assertive">
            {countdown}
          </p>
        )}
        {/* 자리 안내는 화면 읽기 프로그램도 읽을 수 있게 항상 두고 내용만 바꾼다 */}
        {status === 'ready' && !recording && (
          <p className="framing" role="status" aria-live="polite">
            {framing}
          </p>
        )}
      </div>

      <div className="controls">
        {recording ? (
          <button onClick={stopRecording}>촬영 종료</button>
        ) : countdown > 0 ? (
          <button className="secondary" onClick={cancelCountdown}>
            취소
          </button>
        ) : (
          <button onClick={startCountdown} disabled={status !== 'ready' || disabled || !wordId}>
            촬영 시작
          </button>
        )}
        <button className="secondary" onClick={downloadJson} disabled={!request || busy}>
          키포인트 JSON 저장
        </button>
      </div>

      {notice && <p className="notice">{notice}</p>}

      {!hasRecorded && (
        <p className="tips">
          어깨와 팔꿈치가 다 나오게 앉고, 손을 올렸을 때 손끝까지 화면 안에 들어오게 해 주세요. 한 손 단어는 오른손으로
          해 주세요. 창문을 등지지 말고 밝은 곳에서 촬영해 주세요. 촬영 시작을 누르면 {COUNTDOWN_S}초 뒤에 촬영이
          시작돼요.
        </p>
      )}

      {summary && (
        <details className="summary-box">
          <summary>
            촬영 정보: 프레임 {summary.frames}개, 손 검출 {summary.handRatio}%
          </summary>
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
        </details>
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
    seconds: frames.length ? ((frames[frames.length - 1].t - frames[0].t) / 1000).toFixed(1) : '0',
    fps,
    width,
    height,
    handRatio: Math.round((handFrames / n) * 100),
    shoulderRatio: Math.round((shoulderFrames / n) * 100),
  }
}
