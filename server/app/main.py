"""FastAPI 서버 시작점.

실행 (프로젝트 맨 위 폴더에서): python -m uvicorn server.app.main:app --reload --reload-dir server
"""
import json
from pathlib import Path

from fastapi import FastAPI

app = FastAPI(title="한국수어 학습 코치 API", version="0.1.0")

# 이 파일(main.py)과 같은 폴더에 있는 words.json
WORDS_FILE = Path(__file__).parent / "words.json"


@app.get("/health")
def health() -> dict[str, str]:
    """서버가 켜져 있는지 확인한다. (docs/api-spec.md 5.1)"""
    return {"status": "ok"}


@app.get("/api/v1/words")
def get_words() -> dict[str, list[dict]]:
    """학습할 단어 목록을 order 순서대로 돌려준다. (docs/api-spec.md 5.2)"""
    words = json.loads(WORDS_FILE.read_text(encoding="utf-8"))
    return {"words": sorted(words, key=lambda word: word["order"])}