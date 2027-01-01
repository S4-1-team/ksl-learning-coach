// 흐름: 단어 고르기 → 촬영 → 판정 요청 → 결과 화면 (이슈 #20) → 기록 저장·다음 단어 추천 (이슈 #32)
import { useEffect, useRef, useState } from 'react'

import CaptureView from './components/CaptureView.jsx'
import HistoryPanel from './components/HistoryPanel.jsx'
import ResultView from './components/ResultView.jsx'
import WordPicker from './components/WordPicker.jsx'
import { fetchWords, postJudge } from './lib/api.js'
import { browserStorage, createGuestStore, storageKey, toAttempt } from './lib/guestRecords.js'
import { toJudgeRequest } from './lib/keypoints.js'
import { errorText } from './lib/messages.js'
import { masteredIds, pickNext, policyForAttempt, policyFromUrl } from './lib/nextWord.js'

const USE_MOCK = import.meta.env.MODE === 'mock'

export default function App() {
  const [sessionId] = useState(() => crypto.randomUUID()) // 페이지를 연 동안 한 연습 세션
  const [words, setWords] = useState(null)
  const [wordsError, setWordsError] = useState('')
  const [wordsReload, setWordsReload] = useState(0)
  const [wordId, setWordId] = useState('')
  const [recording, setRecording] = useState(false)
  // idle | judging | done | error. done에는 result·elapsedMs, error에는 error·captured
  const [judge, setJudge] = useState({ status: 'idle' })
  const captureRef = useRef(null)
  // 게스트 기록 (localStorage). 가짜 응답 모드는 다른 칸에 저장
  const [policy] = useState(() => policyFromUrl(window.location.search))
  const [store] = useState(() => createGuestStore(browserStorage(), storageKey(import.meta.env.MODE)))
  const [attempts, setAttempts] = useState(() => store.list())

  useEffect(() => {
    let cancelled = false
    fetchWords()
      .then((list) => {
        if (cancelled) return
        setWords(list)
        setWordsError('')
        setWordId((current) => (list.some((w) => w.id === current) ? current : (list[0]?.id ?? '')))
      })
      .catch((err) => {
        if (!cancelled) setWordsError(errorText(err))
      })
    return () => {
      cancelled = true
    }
  }, [wordsReload])

  function reloadWords() {
    setWords(null)
    setWordsError('')
    setWordsReload((n) => n + 1)
  }

  async function sendJudge(captured) {
    const startedAt = performance.now()
    setJudge({ status: 'judging' })
    try {
      const result = await postJudge(toJudgeRequest({ wordId: captured.wordId, sessionId, capture: captured.capture }))
      // 추천한 단어를 찍었을 때만 정책을 남긴다 (직접 고른 단어는 null)
      const attemptPolicy = policyForAttempt(policy, words, store.list(), captured.wordId)
      setAttempts(store.add(toAttempt({ result, sessionId, policy: attemptPolicy })))
      setJudge({ status: 'done', result, elapsedMs: performance.now() - startedAt })
    } catch (err) {
      setJudge({ status: 'error', error: err, captured })
    }
  }

  // 카운트다운·촬영 중에는 단어를 잠근다
  function handleRecordingChange(isBusy) {
    setRecording(isBusy)
  }

  // 실제 촬영이 시작되면 이전 결과를 지운다 (카운트다운을 취소하면 결과가 남음)
  function handleRecordingStart() {
    setJudge({ status: 'idle' })
  }

  function retry() {
    setJudge({ status: 'idle' })
    captureRef.current?.scrollIntoView({ behavior: 'smooth', block: 'nearest' })
  }

  function changeWord(id) {
    setWordId(id)
    setJudge({ status: 'idle' })
  }

  const index = words?.findIndex((w) => w.id === wordId) ?? -1
  const currentWord = index >= 0 ? words[index] : null
  // 다음 단어: 기록으로 추천 (P1~P3). 모든 단어를 습득했으면 목록 순서로
  const pick = pickNext(policy, words, attempts)
  const allMastered = Boolean(words?.length) && pick === null
  const orderNext = words && words.length > 1 && index >= 0 ? words[(index + 1) % words.length] : null
  const nextWord = pick ? words.find((w) => w.id === pick.wordId) : orderNext
  const mastered = masteredIds(words, attempts)

  return (
    <main className="app">
      <h1>한국수어 학습 코치</h1>
      <p className="hint">
        단어를 고르고 촬영하면 손 모양(수형)과 손 위치(수위)를 판정해요. 한 손 단어는 오른손으로 해 주세요. 영상은
        저장하거나 보내지 않아요.
        {USE_MOCK && <strong className="mock-tag"> 가짜 응답 모드</strong>}
      </p>
      {/* MediaPipe Tasks는 성능·사용 통계를 구글로 보낸다 (패키지 README Privacy Notice). 사용자에게 알려야 함 */}
      <p className="privacy-note">
        손 인식에는 구글 MediaPipe를 써요. MediaPipe는 성능·사용 통계를 구글로 보내지만, 영상과 손 좌표는 보내지
        않아요.{' '}
        <a href="https://policies.google.com/privacy" target="_blank" rel="noreferrer">
          구글 개인정보처리방침
        </a>
      </p>

      <div className="word-row">
        <WordPicker
          words={words}
          error={wordsError}
          value={wordId}
          mastered={mastered}
          onChange={changeWord}
          onReload={reloadWords}
          disabled={recording || judge.status === 'judging'}
        />
        {currentWord && <p className="current-word">{currentWord.gloss}</p>}
      </div>

      <div ref={captureRef}>
        <CaptureView
          wordId={wordId}
          disabled={judge.status === 'judging'}
          onCaptured={sendJudge}
          onRecordingChange={handleRecordingChange}
          onRecordingStart={handleRecordingStart}
        />
      </div>

      {judge.status === 'judging' && <p className="judging">판정 중…</p>}

      {judge.status === 'error' && (
        <div className="notice-box">
          <p>{errorText(judge.error)}</p>
          <p className="muted">오류 코드: {judge.error?.code ?? '알 수 없음'}</p>
          <div className="controls">
            {/* 카운트다운·촬영 중에 보내면 이전 요청이 새 촬영 결과와 섞이므로 잠근다 */}
            <button onClick={() => sendJudge(judge.captured)} disabled={recording}>
              다시 보내기
            </button>
            <button className="secondary" onClick={() => setJudge({ status: 'idle' })} disabled={recording}>
              닫기
            </button>
          </div>
        </div>
      )}

      {judge.status === 'done' && (
        <ResultView
          result={judge.result}
          elapsedMs={judge.elapsedMs}
          nextWord={nextWord}
          nextAgain={pick?.again ?? false}
          allMastered={allMastered}
          disabled={recording}
          onRetry={retry}
          onNext={() => changeWord(nextWord.id)}
        />
      )}

      <HistoryPanel
        attempts={attempts}
        words={words}
        masteredCount={mastered.size}
        persistent={store.persistent}
        disabled={recording || judge.status === 'judging'}
        onClear={() => setAttempts(store.clear())}
      />
    </main>
  )
}
