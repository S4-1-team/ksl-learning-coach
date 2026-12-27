"""FastAPI 서버 시작점.

실행 (프로젝트 맨 위 폴더에서): python -m uvicorn server.app.main:app --reload --reload-dir server
"""
from fastapi import FastAPI

app = FastAPI(title="한국수어 학습 코치 API", version="0.1.0")


@app.get("/health")
def health() -> dict[str, str]:
    """서버가 켜져 있는지 확인한다. (docs/api-spec.md 5.1)"""
    return {"status": "ok"}
