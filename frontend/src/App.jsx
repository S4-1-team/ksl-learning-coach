import CaptureView from './components/CaptureView.jsx'

export default function App() {
  return (
    <main className="app">
      <h1>한국수어 학습 코치</h1>
      <p className="hint">웹캠 키포인트 추출 확인용 화면 (영상은 저장·전송하지 않음)</p>
      <CaptureView />
    </main>
  )
}
