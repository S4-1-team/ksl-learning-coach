// 판정 결과 화면 (명세 5.3). 수형·수위를 따로 맞음/틀림/보류로 보여 주고, 코드는 messages.js가 문장으로 바꾼다
import { useEffect, useRef } from 'react'

import { describeResult } from '../lib/messages.js'

// disabled: 카운트다운·촬영 중에는 버튼을 잠근다 (다른 단어로 판정되거나 결과가 섞이지 않게)
// 같은 단어를 다시 권할 때 문구. 습득 전 단어가 하나만 남으면 맞아도 같은 단어가 추천된다 (#51 리뷰)
const AGAIN_TEXT = {
  correct: '한 번 더 연습해서 익혀 봐요.',
  wrong: '틀린 부분을 한 번 더 연습해 봐요.',
  hold: '같은 단어를 한 번 더 촬영해 봐요.',
}

// nextWord: 기록으로 추천한 다음 단어. nextAgain이면 방금 단어를 한 번 더 (P2)
export default function ResultView({
  result,
  elapsedMs,
  nextWord,
  nextAgain = false,
  allMastered = false,
  disabled = false,
  onRetry,
  onNext,
}) {
  const d = describeResult(result)
  const sectionRef = useRef(null)

  // 결과가 화면 아래에 가려 있으면 보이는 곳까지 내려 준다
  useEffect(() => {
    sectionRef.current?.scrollIntoView({ behavior: 'smooth', block: 'nearest' })
  }, [result])

  return (
    <section ref={sectionRef} className={`result result-${d.overall}`} aria-live="polite">
      <h2>{d.title}</h2>
      {d.holdText && <p className="result-hold-text">{d.holdText}</p>}

      <div className="result-items">
        <ResultItem name="수형 (손 모양)" item={d.shape} />
        <ResultItem name="수위 (손 위치)" item={d.position} />
      </div>

      <p className="result-meta">
        결과까지 {(elapsedMs / 1000).toFixed(1)}초 · 서버 처리 {result.latency_ms}ms · 판정 모듈 {result.module}
      </p>

      {allMastered && <p className="result-mastered">모든 단어를 습득했어요! 이제는 목록 순서대로 복습해요.</p>}

      <div className="controls">
        <button onClick={onRetry} disabled={disabled}>
          다시 촬영
        </button>
        {nextWord && !nextAgain && (
          <button className="secondary" onClick={onNext} disabled={disabled}>
            다음 단어: {nextWord.gloss}
          </button>
        )}
        {nextAgain && <span className="muted">{AGAIN_TEXT[result.overall] ?? AGAIN_TEXT.wrong}</span>}
      </div>
    </section>
  )
}

function ResultItem({ name, item }) {
  return (
    <div className={`result-item verdict-${item.verdict}`}>
      <div className="result-item-head">
        <span>{name}</span>
        <span className="verdict">{item.label}</span>
      </div>
      {item.arrow && (
        <div className="arrow" aria-hidden="true">
          {item.arrow}
        </div>
      )}
      <p>{item.text}</p>
    </div>
  )
}
