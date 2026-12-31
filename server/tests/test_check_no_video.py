"""영상 미전송 확인 스크립트 테스트. HAR과 프런트 폴더는 모두 임시 폴더에 만든 가짜다."""
import json

import pytest

from server.tools import check_no_video

JUDGE_URL = "http://localhost:5173/api/v1/judge"
SECRET = "secret-value"


@pytest.fixture(autouse=True)
def frontend(monkeypatch, tmp_path):
    """문제없는 가짜 frontend/src. 금지한 이름은 테스트 파일에만 있다."""
    folder = tmp_path / "src"
    (folder / "lib").mkdir(parents=True)
    (folder / "App.jsx").write_text("export default function App() {}", encoding="utf-8")
    (folder / "lib" / "a.test.js").write_text("canvas.toBlob()", encoding="utf-8")
    monkeypatch.setattr(check_no_video, "FRONTEND_SRC", folder)
    return folder


def make_body():
    """올바른 판정 요청 본문."""
    body = dict.fromkeys(["nose", "l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_wrist"])
    body["r_wrist"] = [0.4321, 0.8, -0.2, 0.9]
    hand = {"points": [[0.4321, 0.8, -0.01]] * 21, "score": 0.97}
    frames = [{"t": 0, "hands": [hand], "body": body}, {"t": 33, "hands": [], "body": body}]
    return {
        "word_id": "w01",
        "session_id": "test-session",
        "capture": {"fps": 30, "width": 1280, "height": 720, "frames": frames},
    }


def make_entry(url=JUDGE_URL, method="POST", body=None, mime="application/json", **extra):
    """요청 하나. body가 None이면 본문이 없다."""
    headers = [{"name": "Cookie", "value": SECRET}, {"name": "Authorization", "value": SECRET}]
    request = {"method": method, "url": url, "headers": headers, "bodySize": 0}
    if body is not None:
        text = body if isinstance(body, str) else json.dumps(body)
        request["postData"] = {"mimeType": mime, "text": text}
        request["bodySize"] = len(text)
        headers.append({"name": "Content-Type", "value": mime})
    return {"request": request, **extra}


def make_websocket(data, opcode=1, kind="send"):
    messages = [{"type": kind, "time": 1, "opcode": opcode, "data": data}]
    return make_entry("ws://localhost:5173/", "GET", _webSocketMessages=messages)


def good_entries():
    return [
        make_entry("http://localhost:5173/", "GET"),
        make_entry(f"https://cdn.jsdelivr.net/a.wasm?v={'1' * 498}", "GET"),  # ? 뒤가 딱 500자
        make_websocket("a" * 1000),
        make_websocket("a" * 5000, opcode=2, kind="receive"),  # 받은 것은 검사하지 않는다
        make_entry(body=make_body()),
        make_entry("http://127.0.0.1:8000/api/v1/judge", body=make_body()),
    ]


@pytest.fixture
def run(tmp_path, capsys):
    """가짜 HAR을 저장하고 검사한다. (종료 코드, 출력된 줄들)을 돌려준다."""

    def _run(entries):
        path = tmp_path / "test.har"
        path.write_text(json.dumps({"log": {"entries": entries}}), encoding="utf-8")
        code = check_no_video.main([str(path)])
        return code, capsys.readouterr().out.splitlines()

    return _run


def assert_failed(result, reason):
    code, lines = result
    assert code == 1
    assert lines[-1].startswith("실패: ")
    assert reason in lines[-1]
    # 다른 이유로 실패한 것을 맞다고 하지 않도록, 이유가 하나뿐인지도 본다
    assert " / " not in lines[-1]


def test_pass(run):
    code, lines = run(good_entries())
    output = "\n".join(lines)
    size = len(json.dumps(make_body()))
    assert code == 0
    assert lines[-1].startswith("통과")
    assert "  http://localhost:5173: 2개" in lines
    assert "  http://127.0.0.1:8000: 1개" in lines
    assert f"보낸 본문: 2개, 합계 {size * 2:,}바이트" in lines
    # 좌표 값, 헤더·쿠키, 주소의 ? 뒤는 출력하지 않는다
    for hidden in ("0.4321", SECRET, "Cookie", "111"):
        assert hidden not in output


@pytest.mark.parametrize(
    "url, method, reason",
    [
        ("http://localhost:5173/api/v1/upload", "POST", "POST /api/v1/judge가 아닌 요청"),
        (JUDGE_URL, "PUT", "POST /api/v1/judge가 아닌 요청"),
        ("https://example.com/api/v1/judge", "POST", "localhost나 127.0.0.1이 아닌 곳"),
        ("http://localhost.example.com/api/v1/judge", "POST", "localhost나 127.0.0.1이 아닌 곳"),
    ],
)
def test_wrong_destination(run, url, method, reason):
    assert_failed(run(good_entries() + [make_entry(url, method, make_body())]), reason)


@pytest.mark.parametrize(
    "mime",
    ["image/jpeg", "video/webm", "audio/webm", "multipart/form-data; boundary=x", "application/octet-stream"],
)
def test_media_body(run, mime):
    # 내용이 JSON처럼 생겼어도 형식만으로 실패해야 한다
    assert_failed(run(good_entries() + [make_entry(body=make_body(), mime=mime)]), "영상·이미지·파일 형식")


def test_not_json_type(run):
    assert_failed(run(good_entries() + [make_entry(body=make_body(), mime="text/plain")]), "JSON이 아님")


def test_broken_json(run):
    assert_failed(run(good_entries() + [make_entry(body="{not json")]), "JSON으로 읽을 수 없음")


def test_json_not_object(run):
    assert_failed(run(good_entries() + [make_entry(body=[0, 255, 128])]), "모양이 아님")


def test_unknown_key(run):
    body = make_body()
    body["capture"]["frames"][1]["thumbnail"] = 1
    assert_failed(run(good_entries() + [make_entry(body=body)]), "명세에 없는 키가 있음: 'thumbnail'")


def test_known_key_in_wrong_place(run):
    body = make_body()
    body["points"] = []
    assert_failed(run(good_entries() + [make_entry(body=body)]), "명세에 없는 키가 있음: 'points'")


def set_hand_points(body, points):
    body["capture"]["frames"][0]["hands"][0]["points"] = points


def set_body_point(body, point):
    # make_body()는 두 프레임이 같은 body를 쓰므로, 첫 프레임만 새로 만들어 바꾼다
    frame = body["capture"]["frames"][0]
    frame["body"] = {**frame["body"], "nose": point}


def set_frames(body, frames):
    body["capture"]["frames"] = frames


def set_hands(body, hands):
    body["capture"]["frames"][0]["hands"] = hands


POINT = [0.4321, 0.8, -0.01]
HAND = {"points": [POINT] * 21, "score": 0.97}
FRAME = {"t": 0, "hands": [], "body": dict.fromkeys(check_no_video.BODY_POINTS)}


def test_list_limits_pass(run):
    """딱 한계까지는 통과한다: 프레임 300개, 손 2개."""
    body = make_body()
    set_frames(body, [{**FRAME, "hands": [HAND, HAND]}] * 300)
    assert run([make_entry(body=body)])[0] == 0


@pytest.mark.parametrize(
    "change, value, reason",
    [
        pytest.param(set_hand_points, [0.4321] * 200_000, "points가 점 21개", id="points-200000-numbers"),
        pytest.param(set_hand_points, [POINT] * 20, "points가 점 21개", id="points-20"),
        pytest.param(set_hand_points, [POINT] * 22, "points가 점 21개", id="points-22"),
        pytest.param(set_hand_points, 0.4321, "points가 점 21개", id="points-not-list"),
        pytest.param(set_hand_points, [0.4321] * 21, "숫자 3개가 아닌 점", id="point-not-list"),
        pytest.param(set_hand_points, [POINT] * 20 + [[0.4321] * 2], "숫자 3개가 아닌 점", id="point-2"),
        pytest.param(set_hand_points, [POINT] * 20 + [[0.4321] * 200_000], "숫자 3개가 아닌 점", id="point-200000"),
        pytest.param(set_hand_points, [POINT] * 20 + [[0.4321, 0.8, "a"]], "숫자 3개가 아닌 점", id="point-string"),
        pytest.param(set_hand_points, [POINT] * 20 + [[0.4321, 0.8, [1]]], "숫자 3개가 아닌 점", id="point-nested"),
        pytest.param(set_frames, [FRAME] * 301, "frames가 300개 이하", id="frames-301"),
        pytest.param(set_frames, FRAME, "frames가 300개 이하", id="frames-not-list"),
        pytest.param(set_frames, [[0.4321] * 1000], "frames 안에 목록", id="frames-nested"),
        pytest.param(set_hands, [HAND] * 3, "hands가 2개 이하", id="hands-3"),
        pytest.param(set_hands, [[0.4321] * 1000], "hands 안에 목록", id="hands-nested"),
        pytest.param(set_body_point, [0.4321] * 3, "nose가 null이나 숫자 4개", id="body-3"),
        pytest.param(set_body_point, [0.4321] * 5, "nose가 null이나 숫자 4개", id="body-5"),
        pytest.param(set_body_point, [0.4321, 0.8, 0.1, True], "nose가 null이나 숫자 4개", id="body-bool"),
        pytest.param(set_body_point, 0.4321, "nose가 null이나 숫자 4개", id="body-not-list"),
    ],
)
def test_list_rules(run, change, value, reason):
    body = make_body()
    change(body, value)
    result = run(good_entries() + [make_entry(body=body)])
    assert_failed(result, reason)
    assert "0.4321" not in "\n".join(result[1])  # 좌표 값은 출력하지 않는다


@pytest.mark.parametrize("key", ["word_id", "session_id", "capture", "fps", "width", "height", "t", "body", "score"])
def test_list_in_other_place(run, key):
    body = make_body()
    capture = body["capture"]
    frame = capture["frames"][0]
    for place in (body, capture, frame, frame["hands"][0]):
        if key in place:
            place[key] = [0.4321] * 1000
    result = run(good_entries() + [make_entry(body=body)])
    assert_failed(result, f"본문의 {key}에 목록이 있음")
    assert "0.4321" not in "\n".join(result[1])


def test_long_string(run):
    body = make_body()
    body["session_id"] = "a" * 100
    assert run(good_entries() + [make_entry(body=body)])[0] == 0
    body["session_id"] = "a" * 101
    assert_failed(run(good_entries() + [make_entry(body=body)]), "100자가 넘는 문자열")


@pytest.mark.parametrize("headers", [[{"name": "Content-Length", "value": "50000"}], []])
def test_body_content_missing(run, headers):
    entry = make_entry()
    entry["request"]["headers"] = headers
    assert_failed(run(good_entries() + [entry]), "확인할 수 없음")


def test_long_query(run):
    entry = make_entry("http://localhost:5173/api/v1/words?d=" + "a" * 499, "GET")
    assert_failed(run(good_entries() + [entry]), "500자를 넘음")


def test_websocket_long_message(run):
    assert_failed(run(good_entries() + [make_websocket("a" * 1001)]), "1000자가 넘는 메시지")


def test_websocket_binary(run):
    assert_failed(run(good_entries() + [make_websocket("AAAA", opcode=2)]), "글자가 아닌 데이터")


def test_no_judge_request(run):
    assert_failed(run([make_entry("http://localhost:5173/", "GET")]), "판정 요청이 하나도 없음")


@pytest.mark.parametrize(
    "name", ["RTCPeerConnection", "MediaRecorder", "captureStream", "toDataURL", "toBlob"]
)
def test_forbidden_frontend_code(run, frontend, name):
    (frontend / "lib" / "bad.js").write_text(f"// 첫 줄\nx.{name}()", encoding="utf-8")
    assert_failed(run(good_entries()), f"{name}이(가) 있음 (frontend/src/lib/bad.js:2)")


@pytest.mark.parametrize("content", ["not json", "[]", '{"log": {}}'])
def test_not_har(tmp_path, capsys, content):
    path = tmp_path / "bad.har"
    path.write_text(content, encoding="utf-8")
    assert check_no_video.main([str(path)]) == 1
    assert capsys.readouterr().out.startswith("실패: HAR 파일을 읽을 수 없음")
