# frontend

React + Vite 웹앱입니다.

- 웹캠 입력, MediaPipe Hand/Pose Landmarker로 키포인트 추출
- 판정 요청 전송과 결과 표시(맞음 / 틀림 / 보류, 수위 방향 안내)
- 게스트 기록은 브라우저(localStorage)에 저장
- 웹캠 루프는 state 대신 ref로 처리
