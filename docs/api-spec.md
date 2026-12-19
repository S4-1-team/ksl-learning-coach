# API 명세 (초안 v0)

> **상태: 초안.** 회의에서 팀과 맞추기 위한 제안이다. `결정 필요`로 표시한 항목은 확정 전이다.
> 작성: 최재혁(서버 담당) · 최초 작성 2026-12-19
> 변경 규칙: API가 바뀌면 코드보다 이 문서를 먼저 고치는 PR을 올린다. (README 협업 규칙과 같은 방식)

## 1. 이 문서의 역할

프런트(최민기), 서버(최재혁), 판정 모듈 A·B(이승혜·이서현), 추천 정책(이승혜)이 **서로 주고받는 데이터의 형식**을 미리 정해 두는 약속이다.
형식이 정해져 있으면 각자 자기 부분을 동시에 만들 수 있고, 합칠 때 형식이 달라서 다시 고치는 일이 줄어든다.

## 2. 전체 흐름

```
[브라우저]  웹캠 → MediaPipe로 키포인트 추출 (영상은 서버로 보내지 않음)
    │  POST /api/v1/judge   (word_id + 키포인트 프레임들)
    ▼
[FastAPI 서버]  전처리 → 판정 모듈(A 또는 B) → 수형·수위별 맞음/틀림/보류
    │  회원이면 attempts 테이블(SQLite)에 결과 저장, 게스트는 저장 안 함
    ▼
[브라우저]  결과 화면 표시 → 오답 이력으로 다음 단어 요청
    │  POST /api/v1/recommendations/next
    ▼
[서버]  정책 P1·P2·P3 중 하나로 다음 word_id 선택
```

## 3. 공통 규칙

- 기본 경로: `/api/v1`
- 형식: JSON, UTF-8
- 시간: ISO 8601 UTC 문자열 (예: `2026-12-19T10:30:00Z`)
- 인증: 게스트는 헤더 없음, 회원은 `Authorization: Bearer <token>` (`결정 필요`: 회원 인증 범위, 7절)
- 개인정보: **영상·이미지는 보내지 않는다.** 서버가 받는 것은 키포인트 좌표와 단어 ID, 세션 ID뿐이다.
- 오류 응답 형식 (모든 엔드포인트 공통):

```json
{ "error": { "code": "INVALID_FRAMES", "message": "프레임이 너무 적습니다 (최소 10개)" } }
```

| HTTP | code 예시 | 뜻 |
| --- | --- | --- |
| 400 | `INVALID_FRAMES`, `INVALID_WORD_ID` | 요청 형식이 틀림 |
| 401 | `UNAUTHORIZED` | 회원 전용 API인데 토큰 없음·만료 |
| 404 | `WORD_NOT_FOUND` | 없는 단어 |
| 422 | `UNPROCESSABLE_KEYPOINTS` | 형식은 맞지만 판정할 수 없는 입력 |
| 500 | `INTERNAL_ERROR` | 서버 오류 |

## 4. 키포인트 형식 (프런트 → 서버)

MediaPipe가 뽑은 좌표를 **가공하지 않은 원본 그대로** 보낸다. 정규화(수형은 손목 기준, 수위는 어깨 너비 기준)는 서버 전처리에서 한다. (계획서의 전처리 담당 구조와 맞춤)

- 손: Hand Landmarker 21점 × 최대 2손. `[x, y, z]`
- 상체: Pose Landmarker 33점 중 **0~16번**(얼굴 일부, 어깨, 팔꿈치, 손목) 17점. `[x, y, z, visibility]`
- 좌표계: MediaPipe 정규화 좌표 (x, y는 0~1, 이미지 왼쪽 위가 원점)
- 소수점은 4자리까지 (전송 크기 절약)
- 검출 안 된 손·몸은 `null`

```json
{
  "t": 0,
  "hands": {
    "left":  null,
    "right": [[0.5123, 0.6431, -0.0102], "... 총 21개 ..."]
  },
  "pose": [[0.5001, 0.3012, -0.4410, 0.99], "... 총 17개 ..."]
}
```

`t`는 촬영 시작 후 경과 시간(밀리초)이다.

`결정 필요`
- 촬영 프레임레이트와 길이 (제안: 15~30fps, 최대 5초 → 최대 150프레임)
- 화면 거울 모드: 미리보기를 거울로 보여 주더라도 **전송은 거울 처리 전 원본 좌표**로 하고, `mirrored` 필드로 표시하는 것을 제안. 안 맞추면 왼손·오른손이 뒤바뀐다.
- 좌표 종류: 이미지 정규화 좌표만 쓸지, 월드 좌표(미터)도 보낼지

## 5. 엔드포인트

### 5.1 `GET /health`

서버 상태 확인. 응답: `{ "status": "ok" }`

### 5.2 `GET /api/v1/words`

학습 가능한 단어 목록.

```json
{
  "words": [
    { "word_id": 1234, "gloss": "안녕하세요", "order": 1 }
  ]
}
```

`결정 필요`
- MVP 단어 수 (계획서에 숫자가 없음. 제안: 20~50개)
- 학습자에게 보여 줄 **시범 동작을 무엇으로 줄지**. AI Hub 영상은 재배포·공개 제한이 있을 수 있어, 영상 대신 키포인트로 그린 스켈레톤 애니메이션을 쓸지 확인 필요.

### 5.3 `POST /api/v1/judge` — 수형·수위 판정

요청:

```json
{
  "word_id": 1234,
  "session_id": "b1c8f2e0-...",
  "capture": {
    "fps": 30,
    "mirrored": false,
    "frames": [ { "t": 0, "hands": { "left": null, "right": [] }, "pose": [] } ]
  }
}
```

응답 (200):

```json
{
  "word_id": 1234,
  "module": "A",
  "overall": "wrong",
  "shape":    { "verdict": "wrong",   "score": 0.42, "hint_code": "SHAPE_FINGERS_MISMATCH", "hint": "검지를 펴 보세요" },
  "position": { "verdict": "correct", "score": 0.88, "direction": null, "offset": null },
  "hold_reason": null,
  "attempt_id": 987,
  "latency_ms": 640
}
```

필드 정의:

| 필드 | 값 | 설명 |
| --- | --- | --- |
| `module` | `"A"` \| `"B"` | 판정에 쓴 모듈. A는 DTW+임계값, B는 1D-CNN |
| `verdict` | `"correct"` \| `"wrong"` \| `"hold"` | 맞음 / 틀림 / 보류 |
| `overall` | 같은 3종 | 둘 다 correct면 correct, 하나라도 wrong이면 wrong, 그 외 hold (제안) |
| `score` | 0~1 | 시범과 얼마나 비슷한지. **클수록 비슷함**으로 통일 (A의 DTW 거리는 변환해서 맞춤) |
| `direction` | `"up"` `"down"` `"left"` `"right"` `"up_left"` ... \| `null` | 수위가 틀릴 때, 시범 위치로 가려면 손을 움직일 방향 |
| `offset` | 숫자 \| `null` | 위치 차이 크기. 어깨 너비를 1로 한 값 |
| `hold_reason` | 아래 표 \| `null` | 보류일 때 이유 |
| `attempt_id` | 정수 \| `null` | 회원이면 저장된 기록 ID, 게스트는 `null` |
| `latency_ms` | 정수 | 서버 처리 시간 (목표: 촬영 종료 후 결과까지 평균 2초 이내) |

보류 이유(`hold_reason`):

| 값 | 뜻 | 화면 안내 |
| --- | --- | --- |
| `HAND_NOT_DETECTED` | 손이 충분히 검출되지 않음 | 손이 화면에 나오게 다시 촬영 |
| `OUT_OF_FRAME` | 손·몸이 화면 밖 | 카메라와의 거리 조정 |
| `TOO_FEW_FRAMES` | 프레임 수 부족 | 동작을 끝까지 다시 촬영 |
| `LOW_CONFIDENCE` | 판정 점수가 애매한 구간 | 다시 촬영 |

`결정 필요`
- 수형 `hint_code`를 어느 정도까지 세분화할지 (손가락별? 큰 분류만?). 판정 모듈이 줄 수 있는 범위에 맞춰야 한다. → 이승혜·이서현 확인
- 수형 판정 입력에 양손이 모두 필요한 단어 처리 방식
- 보류 기준(임계값)은 기준선 A 결과를 본 뒤 확정 (계획서와 동일)

### 5.4 `POST /api/v1/recommendations/next` — 다음 연습 단어

게스트의 기록은 브라우저에만 있으므로, **게스트는 history를 요청에 실어 보낸다.** 회원은 생략하면 서버가 DB의 기록을 쓴다.

요청:

```json
{
  "policy": "P3",
  "history": [
    { "word_id": 1234, "overall": "wrong", "shape": "wrong", "position": "correct" }
  ],
  "exclude": []
}
```

응답:

```json
{ "word_id": 77, "policy": "P3", "reason": "WEAK_ELEMENT_SHAPE", "target_element": "shape" }
```

| policy | 동작 |
| --- | --- |
| `P1` | 고정 순서로 다음 단어 |
| `P2` | 틀린 단어를 같은 단어로 재시도 |
| `P3` | 오류가 많은 요소(수형/수위)에 맞는 단어 선택 |

정책 입출력은 `shared/`의 JSON 테스트 파일(입력 history → 기대 word_id)로도 고정한다. JS와 Python이 같은 케이스를 통과해야 한다. (README의 shared 규칙)

### 5.5 `GET /api/v1/me/attempts` — 내 기록 (회원 전용)

쿼리: `?limit=50&offset=0` · 응답: attempts 항목 배열 (6절의 컬럼과 동일)

## 6. 기록 스키마 (SQLite)

회원 기록은 서버 DB에, 게스트 기록은 브라우저(IndexedDB 또는 localStorage)에 **같은 필드**로 저장한다. 그래야 추천 정책 코드가 한 벌로 동작한다.

`attempts`

| 컬럼 | 타입 | 설명 |
| --- | --- | --- |
| `id` | INTEGER PK | 기록 ID |
| `user_id` | INTEGER | 회원 ID (게스트는 서버에 저장하지 않음) |
| `session_id` | TEXT | 연습 세션 |
| `word_id` | INTEGER | 단어 |
| `created_at` | TEXT | 시도 시각 (UTC) |
| `module` | TEXT | `A` / `B` |
| `shape_verdict` | TEXT | `correct` / `wrong` / `hold` |
| `position_verdict` | TEXT | 위와 같음 |
| `position_direction` | TEXT | 수위가 틀렸을 때 방향, 아니면 NULL |
| `overall` | TEXT | 종합 판정 |
| `hold_reason` | TEXT | 보류 이유, 아니면 NULL |
| `policy` | TEXT | 이 시도를 고르게 한 정책 (`P1`~`P3`) |

`users` (최소): `id`, `email` 또는 `username`, `password_hash`, `created_at`

**키포인트와 영상은 저장하지 않는다.** 판정 결과만 저장한다. (계획서의 "판정에 필요한 정보만" 원칙) `결정 필요`: 평가용 실촬영 데이터는 이 API와 별도 경로로 수집.

## 7. 회의에서 정할 것 (요약)

1. 프레임레이트·길이, 거울 모드 처리, 좌표 종류 (4절) → 최민기·최재혁
2. MVP 단어 수와 시범 제공 방식 (5.2) → 전원
3. 수형 `hint_code` 범위, 양손 단어 처리, `score` 방향 통일 (5.3) → 이승혜·이서현
4. 게스트 history를 요청에 싣는 방식 (5.4) → 이승혜·최재혁
5. 회원 인증 범위: 이메일 회원가입까지 할지, 단순 닉네임 방식으로 갈지 → 전원
6. 키포인트 비저장 원칙 확정 (6절) → 전원

## 8. 변경 이력

| 날짜 | 내용 |
| --- | --- |
| 2026-12-19 | 초안 v0 작성 |
