# server

FastAPI 판정·기록 서버입니다.

- 판정 요청(단어 ID, 이름 키 키포인트, visibility)을 받아 수형·수위 결과 코드를 돌려줌
- 회원 시도 기록은 SQLite에 저장 (DB 파일은 저장소에 올리지 않음)
- 웹캠 원본 영상은 받지 않음

## 폴더

| 경로 | 내용 |
| --- | --- |
| `app/main.py` | 서버 시작점, `GET /health`, `GET /api/v1/words` |
| `app/words.json` | 단어 목록 (50개) |
| `app/references/` | 단어별 시범 파일. 만드는 방법은 `ml/judge/reference.py` 맨 위 |
| `tools/check_no_video.py` | 웹캠 영상이 밖으로 나가지 않는지 확인하는 스크립트 |
| `tests/` | 테스트 |
| `requirements.txt` | 라이브러리 목록 |

## 처음 한 번만: 설치

Python 3.12가 필요합니다. 명령어는 모두 **프로젝트 맨 위 폴더**(`ksl-learning-coach`)에서 실행합니다.

맥:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r server/requirements.txt
```

윈도우 (PowerShell):

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r server/requirements.txt
```

윈도우에서 막히면:

- `py -3.12`가 안 되면 Python 3.12를 설치합니다. `winget install Python.Python.3.12`
- `Activate.ps1`이 막히면 같은 창에서 먼저 실행합니다. (그 창에만 적용) `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`

## 실행

터미널을 새로 열면 가상환경부터 켭니다. (맥 `source .venv/bin/activate`, 윈도우 `.venv\Scripts\Activate.ps1`)

```bash
python -m uvicorn server.app.main:app --reload --reload-dir server
```

- 상태 확인: http://127.0.0.1:8000/health 에서 `{"status":"ok"}`가 보이면 정상
- API 문서(자동 생성): http://127.0.0.1:8000/docs
- 끄기: `Ctrl + C`

## 테스트

```bash
python -m pytest server
```

## 영상 미전송 확인

웹캠 영상이 밖으로 나가지 않는지, Chrome의 접속 기록(HAR 파일)으로 확인합니다.

1. 서버와 프런트를 켭니다. (가짜 응답을 쓰는 `npm run dev:mock`은 판정 요청을 보내지 않아서 안 됩니다)
2. Chrome 새 탭에서 개발자 도구(`F12`, 맥은 `Cmd + Option + I`)의 **Network** 탭을 먼저 엽니다. 필터는 **All**로 둡니다.
3. 연습 화면에 접속해 촬영하고 판정 결과까지 봅니다.
4. **새로고침하지 말고** Network 탭의 내려받기 아이콘(Export HAR)으로 저장합니다. 새로고침하면 보낸 내용이 HAR에서 빠질 수 있습니다.
5. 저장한 파일을 검사합니다.

```bash
python server/tools/check_no_video.py <HAR 파일>
```

마지막 줄에 `통과` 또는 `실패`와 이유가 나옵니다. HAR 파일에는 좌표가 들어 있으니 다른 사람에게 보내지 말고, 확인이 끝나면 지웁니다. (`*.har`는 저장소에 올라가지 않습니다)
