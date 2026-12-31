"""회원의 시도 기록(attempts)을 SQLite에 저장하고 읽는다. (docs/api-spec.md 6절)

판정 결과만 저장한다. 키포인트와 영상은 저장하지 않는다.
"""
import sqlite3
from contextlib import closing
from pathlib import Path

CREATE_ATTEMPTS = """
CREATE TABLE IF NOT EXISTS attempts (
    id                 INTEGER PRIMARY KEY,
    attempt_uuid       TEXT    NOT NULL UNIQUE,
    schema_version     INTEGER NOT NULL,
    user_id            INTEGER NOT NULL,
    session_id         TEXT    NOT NULL,
    word_id            TEXT    NOT NULL,
    created_at         TEXT    NOT NULL,
    module             TEXT    NOT NULL,
    shape_verdict      TEXT    NOT NULL,
    position_verdict   TEXT    NOT NULL,
    position_direction TEXT,
    overall            TEXT    NOT NULL,
    hold_reason        TEXT,
    policy             TEXT
)
"""

# 저장할 때 받는 컬럼. id는 SQLite가 정하므로 뺀다
INSERT_COLUMNS = (
    "attempt_uuid", "schema_version", "user_id", "session_id", "word_id", "created_at", "module",
    "shape_verdict", "position_verdict", "position_direction", "overall", "hold_reason", "policy",
)

INSERT_ATTEMPT = """
INSERT INTO attempts (
    attempt_uuid, schema_version, user_id, session_id, word_id, created_at, module,
    shape_verdict, position_verdict, position_direction, overall, hold_reason, policy
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
"""

# 안쪽에서 최근 기록부터 고르고, 바깥쪽에서 오래된 순으로 다시 정렬한다
# created_at은 초 단위라 같을 수 있다. 그때는 저장한 순서(id)로 정렬한다
SELECT_ATTEMPTS = """
SELECT * FROM (
    SELECT * FROM attempts WHERE user_id = ? ORDER BY created_at DESC, id DESC LIMIT ? OFFSET ?
) ORDER BY created_at, id
"""


def create_tables(db_path: str | Path) -> None:
    """attempts 표를 만든다. 이미 있으면 그대로 둔다."""
    with closing(sqlite3.connect(db_path)) as conn, conn:
        conn.execute(CREATE_ATTEMPTS)


def save_attempt(db_path: str | Path, attempt: dict) -> int:
    """기록 1개를 저장하고 새 기록의 id를 돌려준다.

    attempt에는 INSERT_COLUMNS의 값이 모두 있어야 한다. (없으면 KeyError, 값이 없는 컬럼은 None으로 넣는다)
    그 밖의 값은 저장하지 않는다. 이미 저장한 attempt_uuid면 sqlite3.IntegrityError가 난다.
    """
    values = [attempt[column] for column in INSERT_COLUMNS]
    # closing은 연결을 닫고, 뒤의 conn은 성공하면 커밋, 오류가 나면 되돌린다
    with closing(sqlite3.connect(db_path)) as conn, conn:
        return conn.execute(INSERT_ATTEMPT, values).lastrowid


def list_attempts(db_path: str | Path, user_id: int, limit: int = 50, offset: int = 0) -> list[dict]:
    """회원 1명의 기록을 최근 것부터 offset개 건너뛰고 최대 limit개 골라, created_at이 오래된 순으로 돌려준다."""
    with closing(sqlite3.connect(db_path)) as conn:
        conn.row_factory = sqlite3.Row
        return [dict(row) for row in conn.execute(SELECT_ATTEMPTS, (user_id, limit, offset))]
