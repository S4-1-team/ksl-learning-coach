"""FastAPI 서버 시작점.

실행 (프로젝트 맨 위 폴더에서): python -m uvicorn server.app.main:app --reload --reload-dir server
"""
import json
import logging
import time
import traceback
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException

from .judging import ReferenceNotFound, has_reference, judge_capture
from .schemas import JudgeRequest

logger = logging.getLogger(__name__)

app = FastAPI(title="한국수어 학습 코치 API", version="0.1.0")

# 이 파일(main.py)과 같은 폴더에 있는 words.json
WORDS_FILE = Path(__file__).parent / "words.json"


# ---------- 오류 처리: 모든 오류를 {"error": {"code", "message"}} 모양으로 (docs/api-spec.md 3절) ----------


class ApiError(Exception):
    """우리가 일부러 내는 오류. raise ApiError(404, "WORD_NOT_FOUND", "...")처럼 쓴다."""

    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status, self.code, self.message = status, code, message


def error_response(status: int, code: str, message: str, headers=None) -> JSONResponse:
    return JSONResponse({"error": {"code": code, "message": message}}, status_code=status, headers=headers)


def log_error(exc: Exception) -> None:
    """오류 종류와 코드 위치만 남긴다. 오류 문장에는 좌표 값이 섞일 수 있어서 남기지 않는다."""
    where = " > ".join(f"{Path(f.filename).name}:{f.lineno}" for f in traceback.extract_tb(exc.__traceback__)[-3:])
    logger.error("예상 못 한 오류: %s (%s)", type(exc).__name__, where)


@app.exception_handler(ApiError)
def handle_api_error(request: Request, exc: ApiError) -> JSONResponse:
    return error_response(exc.status, exc.code, exc.message)


@app.exception_handler(RequestValidationError)
def handle_validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
    """요청이 schemas.py의 형식과 다를 때. 입력값은 빼고 틀린 위치만 알려 준다."""
    # loc 예: ("body", "capture", "frames", 0, "hands"). 맨 앞의 "body"는 요청 본문이라는 뜻이다
    locations = [error["loc"][1:] for error in exc.errors()]
    for field, code in (("word_id", "INVALID_WORD_ID"), ("capture", "INVALID_FRAMES")):
        for loc in locations:
            if loc and loc[0] == field:
                return error_response(400, code, f"{'.'.join(map(str, loc))} 형식이 올바르지 않습니다")
    return error_response(400, "INVALID_REQUEST", "요청 형식이 올바르지 않습니다")


@app.exception_handler(HTTPException)
def handle_http_error(request: Request, exc: HTTPException) -> JSONResponse:
    """없는 주소(404)처럼 FastAPI가 스스로 내는 오류도 같은 모양으로 바꾼다."""
    code, message = {
        404: ("NOT_FOUND", "없는 주소입니다"),
        405: ("METHOD_NOT_ALLOWED", "이 주소에서 쓸 수 없는 요청 방식입니다"),
    }.get(exc.status_code, ("INVALID_REQUEST", "요청을 처리할 수 없습니다"))
    return error_response(exc.status_code, code, message, exc.headers)


@app.exception_handler(Exception)
def handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
    """위에서 잡지 못한 나머지 전부."""
    return error_response(500, "INTERNAL_ERROR", "서버에서 오류가 발생했습니다")


# ---------- API ----------


def load_words() -> list[dict]:
    return json.loads(WORDS_FILE.read_text(encoding="utf-8"))


@app.get("/health")
def health() -> dict[str, str]:
    """서버가 켜져 있는지 확인한다. (docs/api-spec.md 5.1)"""
    return {"status": "ok"}


@app.get("/api/v1/words")
def get_words() -> dict[str, list[dict]]:
    """학습할 수 있는 단어 목록을 order 순서대로 돌려준다. (docs/api-spec.md 5.2)

    시범이 없는 단어는 뺀다. 넣으면 판정할 수 없는 단어가 계속 추천되어 다음 단어로 넘어가지 못한다.
    """
    words = [word for word in load_words() if has_reference(word["id"])]
    return {"words": sorted(words, key=lambda word: word["order"])}


@app.post("/api/v1/judge")
def post_judge(request: JudgeRequest) -> dict:
    """촬영한 좌표를 시범과 비교해 수형·수위를 판정한다. (docs/api-spec.md 5.3)"""
    start = time.perf_counter()

    if all(word["id"] != request.word_id for word in load_words()):
        raise ApiError(404, "WORD_NOT_FOUND", "없는 단어입니다")

    try:
        result = judge_capture(request.word_id, request.capture)
    except ReferenceNotFound:
        raise ApiError(404, "REFERENCE_NOT_FOUND", "시범이 아직 없는 단어입니다") from None
    except Exception as exc:
        # 그대로 두면 uvicorn이 오류 문장까지 로그에 찍으므로, 여기서 잡아 안전한 내용만 남긴다
        log_error(exc)
        raise ApiError(500, "INTERNAL_ERROR", "서버에서 오류가 발생했습니다") from None

    latency_ms = round((time.perf_counter() - start) * 1000)
    return {"word_id": request.word_id, **result, "latency_ms": latency_ms}
