// 연습할 단어 고르기 (GET /api/v1/words, 명세 5.2). 목록은 서버가 order 순서로 준다
// mastered: 습득한 단어 id (최근 5회 중 4회 이상 맞음, 수형·수위 둘 다)
export default function WordPicker({ words, error, value, mastered, onChange, onReload, disabled }) {
  if (error) {
    return (
      <div className="word-picker notice-box">
        <p>단어 목록을 불러오지 못했어요. {error}</p>
        <button onClick={onReload}>다시 불러오기</button>
      </div>
    )
  }
  if (!words) return <p className="word-picker muted">단어 목록을 불러오는 중…</p>
  if (words.length === 0) return <p className="word-picker muted">학습할 단어가 없어요.</p>

  return (
    <label className="word-picker">
      연습할 단어
      <select value={value} onChange={(e) => onChange(e.target.value)} disabled={disabled}>
        {words.map((word) => (
          <option key={word.id} value={word.id}>
            {word.order}. {word.gloss}
            {mastered?.has(word.id) ? ' (습득)' : ''}
          </option>
        ))}
      </select>
    </label>
  )
}
