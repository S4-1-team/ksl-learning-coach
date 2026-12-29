// 판정 결과 화면 (명세 5.3). 수형·수위를 따로 맞음/틀림/보류로 보여 주고, 코드는 messages.js가 문장으로 바꾼다
import { useEffect, useRef } from 'react'

import { describeResult } from '../lib/messages.js'

export default function ResultView({ result, elapsedMs, nextWord, onRetry, onNext }) {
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

      <div className="controls">
        <button onClick={onRetry}>다시 촬영</button>
        {nextWord && (
          <button className="secondary" onClick={onNext}>
            다음 단어: {nextWord.gloss}
          </button>
        )}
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
      {item.score != null && <p className="score">유사도 {Math.round(item.score * 100)}%</p>}
    </div>
  )
}
