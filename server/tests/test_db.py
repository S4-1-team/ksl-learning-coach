"""attempts 표 저장·조회 테스트. DB 파일은 pytest의 임시 폴더(tmp_path)에 만든다."""
import sqlite3
from contextlib import closing

import pytest

from server.app.db import create_tables, list_attempts, save_attempt

# docs/api-spec.md 6절의 컬럼: 이름 → 타입
SPEC_COLUMNS = {
    "id": "INTEGER",
    "attempt_uuid": "TEXT",
    "schema_version": "INTEGER",
    "user_id": "INTEGER",
    "session_id": "TEXT",
    "word_id": "TEXT",
    "created_at": "TEXT",
    "module": "TEXT",
    "shape_verdict": "TEXT",
    "position_verdict": "TEXT",
    "position_direction": "TEXT",
    "overall": "TEXT",
    "hold_reason": "TEXT",
    "policy": "TEXT",
}
NULLABLE = {"position_direction", "hold_reason", "policy"}


@pytest.fixture
def db_path(tmp_path):
    path = tmp_path / "test.db"
    create_tables(path)
    return path


def make_attempt(uuid="uuid-1", **changes):
    """올바른 기록 하나를 만든다. 각 테스트는 이것을 조금씩 바꿔서 쓴다."""
    return {
        "attempt_uuid": uuid,
        "schema_version": 1,
        "user_id": 1,
        "session_id": "test-session",
        "word_id": "w01",
        "created_at": "2026-12-31T01:00:00Z",
        "module": "A",
        "shape_verdict": "correct",
        "position_verdict": "wrong",
        "position_direction": "up",
        "overall": "wrong",
        "hold_reason": None,
        "policy": "P1",
        **changes,
    }


def uuids(attempts):
    return [attempt["attempt_uuid"] for attempt in attempts]


def test_columns_match_spec(db_path):
    with closing(sqlite3.connect(db_path)) as conn:
        columns = conn.execute("PRAGMA table_info(attempts)").fetchall()
    assert {name: type_ for _, name, type_, *_ in columns} == SPEC_COLUMNS


def test_create_tables_twice_keeps_data(db_path):
    save_attempt(db_path, make_attempt())
    create_tables(db_path)
    assert len(list_attempts(db_path, user_id=1)) == 1


def test_save_and_list(db_path):
    attempt = make_attempt()
    attempt_id = save_attempt(db_path, attempt)
    assert list_attempts(db_path, user_id=1) == [{"id": attempt_id, **attempt}]


def test_duplicate_uuid_is_rejected(db_path):
    save_attempt(db_path, make_attempt(word_id="w01"))
    with pytest.raises(sqlite3.IntegrityError):
        save_attempt(db_path, make_attempt(word_id="w02"))
    assert [attempt["word_id"] for attempt in list_attempts(db_path, user_id=1)] == ["w01"]


def test_nullable_columns_accept_none(db_path):
    save_attempt(db_path, make_attempt(**dict.fromkeys(NULLABLE)))
    saved = list_attempts(db_path, user_id=1)[0]
    assert all(saved[column] is None for column in NULLABLE)


@pytest.mark.parametrize("column", sorted(set(SPEC_COLUMNS) - NULLABLE - {"id"}))
def test_other_columns_reject_none(db_path, column):
    with pytest.raises(sqlite3.IntegrityError):
        save_attempt(db_path, make_attempt(**{column: None}))


def test_list_is_sorted_by_created_at(db_path):
    save_attempt(db_path, make_attempt("new", created_at="2026-12-31T03:00:00Z"))
    save_attempt(db_path, make_attempt("old", created_at="2026-12-31T01:00:00Z"))
    save_attempt(db_path, make_attempt("middle-1", created_at="2026-12-31T02:00:00Z"))
    save_attempt(db_path, make_attempt("middle-2", created_at="2026-12-31T02:00:00Z"))
    # 시각이 같으면 저장한 순서
    assert uuids(list_attempts(db_path, user_id=1)) == ["old", "middle-1", "middle-2", "new"]


def test_limit_and_offset(db_path):
    for i in range(5):
        save_attempt(db_path, make_attempt(f"uuid-{i}", created_at=f"2026-12-31T01:00:0{i}Z"))
    assert uuids(list_attempts(db_path, user_id=1, limit=2)) == ["uuid-3", "uuid-4"]
    assert uuids(list_attempts(db_path, user_id=1, limit=2, offset=2)) == ["uuid-1", "uuid-2"]
    assert uuids(list_attempts(db_path, user_id=1, limit=2, offset=4)) == ["uuid-0"]
    assert list_attempts(db_path, user_id=1, offset=5) == []


def test_default_limit_includes_latest(db_path):
    for i in range(51):
        save_attempt(db_path, make_attempt(f"uuid-{i}", created_at=f"2026-12-31T01:00:{i:02d}Z"))
    # 가장 오래된 uuid-0만 빠지고, 가장 최근인 uuid-50은 맨 뒤에 있다
    assert uuids(list_attempts(db_path, user_id=1)) == [f"uuid-{i}" for i in range(1, 51)]


def test_list_only_returns_that_user(db_path):
    save_attempt(db_path, make_attempt("mine", user_id=1))
    save_attempt(db_path, make_attempt("other", user_id=2))
    assert uuids(list_attempts(db_path, user_id=1)) == ["mine"]
    assert list_attempts(db_path, user_id=3) == []


def test_sql_in_value_is_saved_as_text(db_path):
    text = "x'); DROP TABLE attempts; --"
    save_attempt(db_path, make_attempt(session_id=text))
    assert list_attempts(db_path, user_id=1)[0]["session_id"] == text


def test_capture_is_not_saved(db_path):
    save_attempt(db_path, make_attempt(capture={"frames": []}))
    assert set(list_attempts(db_path, user_id=1)[0]) == set(SPEC_COLUMNS)
