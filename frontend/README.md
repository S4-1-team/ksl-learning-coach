# frontend

React + Vite 웹앱입니다.

- 웹캠 입력, MediaPipe Hand/Pose Landmarker로 키포인트 추출
- 판정 요청 전송과 결과 표시(맞음 / 틀림 / 보류, 수위 방향 안내)
- 게스트 기록은 브라우저(localStorage)에 저장
- 웹캠 루프는 state 대신 ref로 처리

## 폴더

| 경로 | 내용 |
| --- | --- |
| `src/App.jsx` | 전체 흐름: 단어 고르기 → 촬영 → 판정 요청 → 결과 |
| `src/components/CaptureView.jsx` | 웹캠 촬영 화면 (키포인트 추출, 촬영, JSON 저장) |
| `src/components/WordPicker.jsx` | 단어 목록에서 연습할 단어 고르기 |
| `src/components/ResultView.jsx` | 판정 결과 (수형·수위 맞음/틀림/보류, 방향 화살표) |
| `src/components/HistoryPanel.jsx` | 내 기록(최근 10회, 습득 수), 기록 지우기 |
| `src/lib/keypoints.js` | MediaPipe 결과 → API 명세 형식 변환 |
| `src/lib/landmarkers.js` | Hand / Pose Landmarker 준비 |
| `src/lib/allOrClose.js` | 모델 둘 중 하나가 실패하면 바로 오류, 만들어진 쪽은 닫기 |
| `src/lib/api.js` | 서버 API 호출 (단어 목록, 판정 요청, 오류 처리, 응답 10초 제한) |
| `src/lib/mockApi.js` | 서버 없이 쓰는 가짜 응답 |
| `src/lib/messages.js` | 서버가 준 코드 → 화면 문장 |
| `src/lib/guestRecords.js` | 게스트 기록을 localStorage에 저장 (명세 6절 형식, 판정 결과만) |
| `src/lib/nextWord.js` | 기록으로 다음 단어 추천 (P1~P3, 기본 P3, 주소에 `?policy=P1`로 바꿔 보기) |
| `src/lib/framing.js` | 촬영 전 자리 안내 (어깨 너비 기준) |
| `src/policy/` | 추천 정책 P1~P3 (게스트 추천은 브라우저에서 실행) |

## 처음 한 번만: 설치

Node.js **24.21.0**이 필요합니다. (`node -v`로 확인, 버전은 `.nvmrc`에 적혀 있음)

명령어는 **`frontend` 폴더**에서 실행합니다. (맥, 윈도우 같음)

```bash
cd frontend
npm install
```

## 실행

서버 없이 화면만 볼 때 (가짜 판정 응답):

```bash
npm run dev:mock
```

- 촬영할 때마다 맞음, 틀림(수형, 수위 방향 4가지), 보류 5종이 차례로 나옵니다.

서버와 같이 볼 때:

1. 프로젝트 맨 위 폴더에서 서버를 켭니다. (`server/README.md`)
2. 다른 터미널의 `frontend` 폴더에서 `npm run dev`
3. `/api` 요청은 Vite가 서버(`127.0.0.1:8000`)로 넘겨 줍니다. (`vite.config.js`)

공통:

- 브라우저에서 http://localhost:5173 을 열고 카메라 권한을 허용합니다.
- 처음 열 때 MediaPipe 모델을 인터넷에서 받아서 몇 초 걸립니다.
- 끄기: `Ctrl + C`

## 테스트

```bash
npm test
```

## 키포인트 형식

`docs/api-spec.md` 4절을 따릅니다.

- `body`: 몸 7점을 이름 키로, 값은 `[x, y, z, visibility]`. 사람을 못 찾으면 키 7개 모두 `null`
- `hands`: 찾은 손만 `{ points: 21점 [x, y, z], score }` 목록. 좌우 라벨은 보내지 않음 (서버가 정함)
- 화면은 거울처럼 보여 주지만, 좌표는 반전 전 원본
- 좌표는 소수점 4자리, `t`는 촬영 시작 후 밀리초

## 주의

- 웹캠 영상은 서버로 보내지도, 저장하지도 않습니다. 키포인트만 다룹니다.
- 촬영 화면의 "키포인트 JSON 저장"으로 받은 파일은 저장소에 올리지 않습니다.
- MediaPipe WASM과 모델은 지금은 CDN에서 받습니다. (저장소에 둘지는 미정)
- `data/` 이름의 폴더는 `.gitignore`에 막혀 있으니 소스 폴더 이름으로 쓰지 않습니다.
