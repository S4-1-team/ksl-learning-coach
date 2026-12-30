"""POST /api/v1/judge 테스트. 좌표는 ml/tests/synth.py로 만든 가짜 동작이다."""
import json
import shutil

import pytest
from fastapi.testclient import TestClient

from ml.tests.synth import H, W, make_sign
from server.app import judging, main

client = TestClient(main.app)

APP_DIR = judging.REFERENCE_DIR.parent
REAL_REFERENCES = sorted(judging.REFERENCE_DIR.glob("*.json"))

BODY_KEYS = ["nose", "l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_wrist", "r_wrist"]


@pytest.fixture(autouse=True)
def references(monkeypatch, tmp_path):
    """시범 폴더를 테스트용으로 바꾼다. w01의 시범만 있고, make_request()의 기본 동작과 같다."""
    shutil.copy(APP_DIR / "sample_reference.json", tmp_path / "w01.json")
    monkeypatch.setattr(judging, "REFERENCE_DIR", tmp_path)
    judging.load_reference.cache_clear()
    yield tmp_path
    judging.load_reference.cache_clear()


def make_request(n=30, **sign_options):
    """올바른 요청 하나를 만든다. 각 테스트는 이것을 조금씩 바꿔서 쓴다."""
    frames = make_sign(n, **sign_options)
    for i, frame in enumerate(frames):
        frame["t"] = i * 33
    return {
        "word_id": "w01",
        "session_id": "test-session",
        "capture": {"fps": 30, "width": W, "height": H, "frames": frames},
    }


def post(body):
    return client.post("/api/v1/judge", json=body)


def judge_ok(body):
    response = post(body)
    assert response.status_code == 200
    return response.json()


def assert_error(response, status, code):
    assert response.status_code == status
    body = response.json()
    assert set(body) == {"error"}
    assert set(body["error"]) == {"code", "message"}
    assert body["error"]["code"] == code


# ---------- 판정 결과 ----------


def test_same_sign_is_correct():
    result = judge_ok(make_request())
    # 키를 통째로 비교해서 distance 같은 내부 값이 섞이지 않았는지도 확인한다
    assert set(result) == {
        "word_id", "module", "overall", "shape", "position", "hold_reason", "attempt_id", "latency_ms",
    }
    assert set(result["shape"]) == {"verdict", "score", "hint_code"}
    assert set(result["position"]) == {"verdict", "score", "direction"}
    assert result["word_id"] == "w01"
    assert result["module"] == "A"
    assert result["overall"] == "correct"
    assert result["shape"]["verdict"] == "correct"
    assert result["shape"]["hint_code"] is None
    assert result["position"]["verdict"] == "correct"
    assert result["position"]["direction"] is None
    assert result["hold_reason"] is None
    assert result["attempt_id"] is None
    assert type(result["latency_ms"]) is int and result["latency_ms"] >= 0


def test_low_hand_is_position_wrong_up():
    # y는 아래로 갈수록 커진다. 기본 동작보다 0.2 아래에서 하면 "위로"가 나와야 한다
    result = judge_ok(make_request(path=lambda t: (0.45 - 0.05 * t, 0.45 - 0.1 * t + 0.2)))
    assert result["position"]["verdict"] == "wrong"
    assert result["position"]["direction"] == "up"
    assert result["shape"]["verdict"] == "correct"
    assert result["overall"] == "wrong"


def test_bent_fingers_are_shape_wrong():
    result = judge_ok(make_request(bend=0.8))
    assert result["shape"]["verdict"] == "wrong"
    assert result["shape"]["hint_code"] is None
    assert result["position"]["verdict"] == "correct"
    assert result["overall"] == "wrong"


def assert_hold(result, reason):
    assert result["overall"] == "hold"
    assert result["shape"] == {"verdict": "hold", "score": None, "hint_code": None}
    assert result["position"] == {"verdict": "hold", "score": None, "direction": None}
    assert result["hold_reason"] == reason


def test_no_body_is_hold():
    body = make_request()
    for frame in body["capture"]["frames"]:
        frame["body"] = dict.fromkeys(BODY_KEYS)  # 키 7개는 두고 값만 전부 null
    assert_hold(judge_ok(body), "BODY_NOT_VISIBLE")


def test_no_hands_is_hold():
    body = make_request()
    for frame in body["capture"]["frames"]:
        frame["hands"] = []
    assert_hold(judge_ok(body), "HAND_NOT_VISIBLE")


def test_five_frames_is_hold_not_error():
    assert_hold(judge_ok(make_request(n=5)), "TOO_FEW_FRAMES")


@pytest.mark.parametrize("shape, position, expected", [
    ("correct", "correct", "correct"),
    ("wrong", "correct", "wrong"),
    ("hold", "wrong", "wrong"),
    ("correct", "hold", "hold"),
    ("hold", "hold", "hold"),
])
def test_overall_verdict(shape, position, expected):
    from server.app.judging import overall_verdict

    assert overall_verdict(shape, position) == expected


# ---------- 단어별 시범 ----------


def test_each_word_uses_its_own_reference(references):
    # w02의 시범은 손이 0.2 아래에 있다. 같은 촬영이라도 단어에 따라 결과가 달라야 한다
    low = make_request(path=lambda t: (0.45 - 0.05 * t, 0.45 - 0.1 * t + 0.2))
    (references / "w02.json").write_text(json.dumps(low["capture"]), encoding="utf-8")
    body = make_request()
    assert judge_ok(body)["overall"] == "correct"
    body["word_id"] = "w02"
    result = judge_ok(body)
    assert (result["word_id"], result["overall"]) == ("w02", "wrong")
    assert result["position"]["direction"] == "down"


def test_word_without_reference(references):
    body = make_request()
    body["word_id"] = "w02"
    assert_error(post(body), 404, "REFERENCE_NOT_FOUND")
    # 시범을 넣으면 서버를 다시 켜지 않아도 판정된다
    shutil.copy(references / "w01.json", references / "w02.json")
    assert judge_ok(body)["overall"] == "correct"


@pytest.mark.parametrize("path", REAL_REFERENCES, ids=lambda p: p.stem)
def test_real_reference_judges_itself_correct(monkeypatch, path):
    """저장소의 시범 파일을 그대로 보내면 모두 맞음이어야 한다."""
    monkeypatch.setattr(judging, "REFERENCE_DIR", APP_DIR / "references")
    reference = json.loads(path.read_text(encoding="utf-8"))
    assert reference["word_id"] == path.stem
    capture = {key: reference[key] for key in ("fps", "width", "height", "frames")}
    result = judge_ok({"word_id": path.stem, "session_id": "test-session", "capture": capture})
    assert result["overall"] == "correct"


# ---------- 오류 ----------


@pytest.mark.parametrize("word_id", ["", 1, None])
def test_invalid_word_id(word_id):
    body = make_request()
    body["word_id"] = word_id
    assert_error(post(body), 400, "INVALID_WORD_ID")


def test_missing_word_id():
    body = make_request()
    del body["word_id"]
    assert_error(post(body), 400, "INVALID_WORD_ID")


# 올바른 capture를 한 군데씩 망가뜨리는 함수들
BREAK_CAPTURE = {
    "no frames": lambda c: c.update(frames=[]),
    "301 frames": lambda c: c.update(frames=c["frames"][:1] * 301),
    "no width": lambda c: c.pop("width"),
    "zero height": lambda c: c.update(height=0),
    "empty body": lambda c: c["frames"][0].update(body={}),
    "body key missing": lambda c: c["frames"][0]["body"].pop("nose"),
    "body point has 3 numbers": lambda c: c["frames"][0]["body"].update(nose=[0.5, 0.4, 0.9]),
    "3 hands": lambda c: c["frames"][0].update(hands=c["frames"][0]["hands"] * 3),
    "20 points": lambda c: c["frames"][0]["hands"][0]["points"].pop(),
    "22 points": lambda c: c["frames"][0]["hands"][0]["points"].append([0.5, 0.5, 0.0]),
    "hand point has 2 numbers": lambda c: c["frames"][0]["hands"][0]["points"][0].pop(),
    "number as string": lambda c: c["frames"][0]["body"].update(nose=["0.5", 0.4, 0.0, 0.9]),
}


@pytest.mark.parametrize("break_capture", BREAK_CAPTURE.values(), ids=BREAK_CAPTURE.keys())
def test_invalid_frames(break_capture):
    body = make_request()
    break_capture(body["capture"])
    assert_error(post(body), 400, "INVALID_FRAMES")


def test_300_frames_is_allowed():
    judge_ok(make_request(n=300))


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("place", ["body", "hand"])
def test_nan_and_infinity(place, value):
    body = make_request()
    frame = body["capture"]["frames"][0]
    point = frame["body"]["nose"] if place == "body" else frame["hands"][0]["points"][0]
    point[0] = value
    # 테스트 클라이언트의 json=은 NaN을 거절하므로 글자로 바꿔서 직접 보낸다
    response = client.post(
        "/api/v1/judge", content=json.dumps(body), headers={"Content-Type": "application/json"},
    )
    assert_error(response, 400, "INVALID_FRAMES")


def request_with_coordinate(place, value):
    """첫 프레임의 몸 또는 손 좌표 하나만 value로 바꾼 요청."""
    body = make_request()
    frame = body["capture"]["frames"][0]
    point = frame["body"]["nose"] if place == "body" else frame["hands"][0]["points"][0]
    point[0] = value
    return body


@pytest.mark.parametrize("value", [1e200, -1e200, 10.1, -10.1])
@pytest.mark.parametrize("place", ["body", "hand"])
def test_too_large_coordinate(place, value):
    assert_error(post(request_with_coordinate(place, value)), 400, "INVALID_FRAMES")


@pytest.mark.parametrize("value", [1.5, -0.5, 10, -10])
@pytest.mark.parametrize("place", ["body", "hand"])
def test_coordinate_slightly_outside_screen_is_allowed(place, value):
    judge_ok(request_with_coordinate(place, value))


def request_with_hand_score(value):
    """첫 프레임의 손 score만 value로 바꾼 요청."""
    body = make_request()
    body["capture"]["frames"][0]["hands"][0]["score"] = value
    return body


@pytest.mark.parametrize("value", [0, 1])
def test_hand_score_boundary_is_allowed(value):
    judge_ok(request_with_hand_score(value))


@pytest.mark.parametrize("value", [-0.1, 1.1])
def test_hand_score_out_of_range(value):
    assert_error(post(request_with_hand_score(value)), 400, "INVALID_FRAMES")


def request_with_visibility(value):
    """첫 프레임의 코 visibility만 value로 바꾼 요청."""
    body = make_request()
    body["capture"]["frames"][0]["body"]["nose"][3] = value
    return body


@pytest.mark.parametrize("value", [0, 1])
def test_visibility_boundary_is_allowed(value):
    judge_ok(request_with_visibility(value))


@pytest.mark.parametrize("value", [-0.1, 1.1])
def test_visibility_out_of_range(value):
    assert_error(post(request_with_visibility(value)), 400, "INVALID_FRAMES")


def test_missing_session_id():
    body = make_request()
    del body["session_id"]
    assert_error(post(body), 400, "INVALID_REQUEST")


@pytest.mark.parametrize("content", [b"{not json", b"[]", b"", b"\xff\xfe"])
def test_broken_json(content):
    response = client.post("/api/v1/judge", content=content, headers={"Content-Type": "application/json"})
    assert_error(response, 400, "INVALID_REQUEST")


def test_unknown_word():
    body = make_request()
    body["word_id"] = "w999"
    assert_error(post(body), 404, "WORD_NOT_FOUND")


def test_unknown_url_and_method_use_same_error_shape():
    assert_error(client.get("/api/v1/nothing"), 404, "NOT_FOUND")
    assert_error(client.get("/api/v1/judge"), 405, "METHOD_NOT_ALLOWED")


def test_unexpected_error_hides_coordinates(monkeypatch, caplog):
    def broken(word_id, capture):
        raise RuntimeError("좌표 0.123456")

    monkeypatch.setattr(main, "judge_capture", broken)
    response = post(make_request())
    assert_error(response, 500, "INTERNAL_ERROR")
    assert "0.123456" not in response.text
    assert "RuntimeError" in caplog.text  # 원인을 찾을 단서는 로그에 남아야 한다
    assert "0.123456" not in caplog.text


def test_unexpected_error_outside_judging(monkeypatch, tmp_path):
    monkeypatch.setattr(main, "WORDS_FILE", tmp_path / "missing.json")
    # 기본 테스트 클라이언트는 서버 오류를 테스트로 다시 던지므로, 응답을 보려고 그 기능을 끈다
    quiet_client = TestClient(main.app, raise_server_exceptions=False)
    assert_error(quiet_client.post("/api/v1/judge", json=make_request()), 500, "INTERNAL_ERROR")


def test_validation_message_hides_coordinates():
    body = make_request()
    body["capture"]["frames"][0]["body"]["nose"] = [0.123456, 0.4]
    response = post(body)
    assert_error(response, 400, "INVALID_FRAMES")
    assert "0.123456" not in response.text
