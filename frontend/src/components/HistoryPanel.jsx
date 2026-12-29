// 게스트 기록 보기·지우기 (이슈 #32). 기록은 이 브라우저에만 있고 서버로 보내지 않는다
import { useState } from 'react'

import { VERDICT_LABEL } from '../lib/messages.js'

const RECENT = 10

const timeText = (iso) =>
  new Date(iso).toLocaleString('ko-KR', { month: 'numeric', day: 'numeric', hour: '2-digit', minute: '2-digit' })

export default function HistoryPanel({ attempts, words, masteredCount, persistent, disabled, onClear }) {
  const [confirming, setConfirming] = useState(false)
  if (attempts.length === 0) return null

  const gloss = (id) => words?.find((w) => w.id === id)?.gloss ?? id
  const recent = attempts.slice(-RECENT).reverse()

  return (
    <details className="history">
      <summary>
        내 기록 {attempts.length}회 · 습득 {masteredCount}/{words?.length ?? 0}단어
      </summary>

      <table>
        <thead>
          <tr>
            <th>시각</th>
            <th>단어</th>
            <th>수형</th>
            <th>수위</th>
            <th>종합</th>
          </tr>
        </thead>
        <tbody>
          {recent.map((a) => (
            <tr key={a.attempt_uuid}>
              <td>{timeText(a.created_at)}</td>
              <td>{gloss(a.word_id)}</td>
              <td className={`verdict-${a.shape_verdict}`}>{VERDICT_LABEL[a.shape_verdict]}</td>
              <td className={`verdict-${a.position_verdict}`}>{VERDICT_LABEL[a.position_verdict]}</td>
              <td className={`verdict-${a.overall}`}>{VERDICT_LABEL[a.overall]}</td>
            </tr>
          ))}
        </tbody>
      </table>
      {attempts.length > RECENT && <p className="muted">최근 {RECENT}회만 보여요.</p>}

      <p className="muted">
        {persistent
          ? '기록은 이 브라우저에만 저장되고 서버로 보내지 않아요. 판정 결과만 남고 영상·좌표는 저장하지 않아요.'
          : '이 브라우저에는 기록을 저장할 수 없어서, 창을 닫으면 사라져요.'}
      </p>

      <div className="controls">
        {confirming ? (
          <>
            <span>기록을 모두 지울까요?</span>
            <button
              onClick={() => {
                onClear()
                setConfirming(false)
              }}
            >
              지우기
            </button>
            <button className="secondary" onClick={() => setConfirming(false)}>
              취소
            </button>
          </>
        ) : (
          <button className="secondary" onClick={() => setConfirming(true)} disabled={disabled}>
            기록 지우기
          </button>
        )}
      </div>
    </details>
  )
}
