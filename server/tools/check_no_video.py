"""웹캠 영상이 밖으로 나가지 않는지 확인한다. (docs/feature-spec.md의 D7)

Chrome 개발자 도구에서 저장한 HAR 파일(접속 기록)을 읽어, 좌표 JSON 말고 다른 것을 보냈는지 검사한다.
HAR 저장 방법은 server/README.md에 있다.

실행 (프로젝트 맨 위 폴더에서): python server/tools/check_no_video.py <HAR 파일>
종료 코드: 통과 0, 실패 1

HAR에는 개인 정보가 있을 수 있어서 좌표 값, 헤더, 쿠키, 주소의 ? 뒤는 출력하지 않는다.
"""
import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit

FRONTEND_SRC = Path(__file__).resolve().parents[2] / "frontend" / "src"

JUDGE_PATH = "/api/v1/judge"
LOCAL_HOSTS = {"localhost", "127.0.0.1"}
MEDIA_TYPES = ("image", "video", "audio", "multipart", "octet-stream")
MAX_STRING = 100
MAX_QUERY = 500
MAX_WS_MESSAGE = 1000

# 판정 요청에 있어도 되는 키 (docs/api-spec.md 4절, 5.3절의 요청). None은 안에 다른 키가 없다는 뜻이다
BODY_POINTS = ("nose", "l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_wrist", "r_wrist")
REQUEST_KEYS = {
    "word_id": None,
    "session_id": None,
    "capture": {
        "fps": None,
        "width": None,
        "height": None,
        "frames": {
            "t": None,
            "hands": {"points": None, "score": None},
            "body": dict.fromkeys(BODY_POINTS),
        },
    },
}

# 목록의 개수 (docs/api-spec.md 4절)
MAX_ITEMS = {"frames": 300, "hands": 2}
HAND_POINTS = 21

# HAR에 남지 않는 방법(WebRTC)이나, 화면을 영상·이미지로 바꾸는 기능
FORBIDDEN_CODE = re.compile(r"\b(RTCPeerConnection|MediaRecorder|captureStream|toDataURL|toBlob)\b")
CODE_SUFFIXES = {".js", ".jsx", ".mjs", ".cjs", ".ts", ".tsx", ".mts", ".cts"}


def shorten(text: str, limit: int = 60) -> str:
    """주소나 키 이름에 데이터가 섞여 있어도 길게 출력되지 않게 자른다."""
    return text if len(text) <= limit else text[:limit] + "..."


def load_entries(path: Path) -> list[dict]:
    """HAR의 요청 목록을 꺼낸다. HAR 형식이 아니면 ValueError."""
    har = json.loads(path.read_text(encoding="utf-8-sig"))
    try:
        entries = har["log"]["entries"]
        for entry in entries:
            urlsplit(entry["request"]["url"]).port  # 주소가 잘못됐으면 여기서 ValueError
            entry["request"]["method"].upper()
    except (KeyError, TypeError, AttributeError):
        raise ValueError("HAR 형식이 아님") from None
    return entries


def origin(url: str) -> str:
    """접속한 곳. 예: http://localhost:5173"""
    parts = urlsplit(url)
    port = f":{parts.port}" if parts.port else ""
    return f"{parts.scheme}://{parts.hostname or ''}{port}"


def get_header(request: dict, name: str) -> str:
    for header in request.get("headers") or []:
        if header.get("name", "").lower() == name:
            return header.get("value", "")
    return ""


def read_body(request: dict) -> tuple[bool, str, int | None]:
    """(본문이 있는지, 내용, 바이트 크기). 본문은 있는데 내용이 HAR에 없으면 내용은 ""이다."""
    post_data = request.get("postData")
    text = (post_data or {}).get("text") or ""
    if text:
        return True, text, len(text.encode("utf-8", "surrogatepass"))

    length_text = get_header(request, "content-length")
    length = int(length_text) if length_text.isdecimal() else None
    if length == 0:
        return False, "", 0
    # Chrome은 내용을 못 읽으면 bodySize도 0으로 적으므로, 헤더와 요청 방식까지 보고 판단한다
    has_body = bool(
        length
        or (request.get("bodySize") or 0) > 0
        or post_data
        or get_header(request, "transfer-encoding")
        or request["method"].upper() in {"POST", "PUT", "PATCH"}
    )
    return has_body, "", length


def is_numbers(value, count: int) -> bool:
    """숫자가 정확히 count개인 목록인지. (파이썬에서는 True도 int라서 type으로 비교한다)"""
    return isinstance(value, list) and len(value) == count and all(type(v) in (int, float) for v in value)


def check_list(key: str, value) -> list[str]:
    """명세에 있는 키의 값이 목록 규칙에 맞는지 본다. 이유에 값은 넣지 않는다."""
    if key in MAX_ITEMS:
        if not isinstance(value, list) or len(value) > MAX_ITEMS[key]:
            return [f"본문의 {key}가 {MAX_ITEMS[key]}개 이하의 목록이 아님"]
        if any(isinstance(item, list) for item in value):
            return [f"본문의 {key} 안에 목록이 바로 들어 있음"]
    elif key == "points":
        if not isinstance(value, list) or len(value) != HAND_POINTS:
            return [f"본문의 points가 점 {HAND_POINTS}개의 목록이 아님"]
        if not all(is_numbers(point, 3) for point in value):
            return ["본문의 points에 숫자 3개가 아닌 점이 있음"]
    elif key in BODY_POINTS:
        if value is not None and not is_numbers(value, 4):
            return [f"본문의 {key}가 null이나 숫자 4개가 아님"]
    elif isinstance(value, list):
        return [f"본문의 {key}에 목록이 있음"]
    return []


def check_json(data) -> list[str]:
    """명세에 없는 키, 명세와 다른 목록, 긴 문자열을 찾는다. 목록([ ])은 그 안의 값을 하나씩 본다."""
    if not isinstance(data, dict):
        return ["본문이 명세의 { } 모양이 아님"]
    problems = []
    todo = [(data, REQUEST_KEYS)]  # (값, 그 자리에 있어도 되는 키)
    while todo:
        value, allowed = todo.pop()
        if isinstance(value, dict):
            for key, child in value.items():
                if key not in (allowed or {}):
                    problems.append(f"본문에 명세에 없는 키가 있음: {shorten(key, 30)!r}")
                else:
                    problems += check_list(key, child)
                todo.append((child, (allowed or {}).get(key)))
        elif isinstance(value, list):
            todo.extend((child, allowed) for child in value)
        elif isinstance(value, str) and len(value) > MAX_STRING:
            problems.append(f"본문에 {MAX_STRING}자가 넘는 문자열이 있음")
    return problems


def check_body(request: dict, text: str) -> list[str]:
    """본문의 형식과 내용을 검사한다."""
    declared = [(request.get("postData") or {}).get("mimeType") or "", get_header(request, "content-type")]
    types = [value.split(";")[0].strip().lower() for value in declared if value]
    for media_type in types:
        if any(word in media_type for word in MEDIA_TYPES):
            return [f"본문이 영상·이미지·파일 형식임: {shorten(media_type)}"]
    if not text:
        return ["본문이 있는데 HAR에 내용이 없어서 확인할 수 없음"]
    if not types or any(t != "application/json" for t in types):
        return ["본문 형식이 JSON이 아님"]
    try:
        data = json.loads(text)
    except (ValueError, RecursionError):
        return ["본문을 JSON으로 읽을 수 없음"]
    return check_json(data)


def check_websocket(entry: dict) -> list[str]:
    """WebSocket으로 보낸 메시지를 검사한다. 받은 메시지는 보지 않는다."""
    problems = []
    for message in entry.get("_webSocketMessages") or []:
        if message.get("type") != "send":
            continue
        data = message.get("data")
        if message.get("opcode") != 1 or not isinstance(data, str):  # 1 = 글자
            problems.append("WebSocket으로 글자가 아닌 데이터를 보냄")
        elif len(data) > MAX_WS_MESSAGE:
            problems.append(f"WebSocket으로 {MAX_WS_MESSAGE}자가 넘는 메시지를 보냄")
    return problems


def check_entries(entries: list[dict]) -> tuple[Counter, list[int | None], list[str]]:
    """(접속한 곳별 요청 수, 보낸 본문의 크기들, 실패 이유들)"""
    origins, sizes, problems = Counter(), [], []
    judge_count = 0
    for entry in entries:
        request = entry["request"]
        url, method = request["url"], request["method"].upper()
        parts = urlsplit(url)
        origins[origin(url)] += 1
        found = check_websocket(entry)

        if len(url.partition("?")[2]) > MAX_QUERY:
            found.append(f"주소의 ? 뒤가 {MAX_QUERY}자를 넘음")

        has_body, text, size = read_body(request)
        if has_body:
            sizes.append(size)
            is_judge = method == "POST" and parts.path == JUDGE_PATH
            if not is_judge:
                found.append(f"POST {JUDGE_PATH}가 아닌 요청이 본문을 보냄")
            if parts.hostname not in LOCAL_HOSTS:
                found.append("localhost나 127.0.0.1이 아닌 곳에 본문을 보냄")
            elif is_judge:
                judge_count += 1
            found += check_body(request, text)

        where = f"{method} {origin(url)}{shorten(parts.path)}"
        problems += [f"{problem} ({where})" for problem in found]
    if judge_count == 0:
        problems.append("판정 요청이 하나도 없음 (촬영을 한 뒤 저장한 HAR이 필요함)")
    return origins, sizes, problems


def check_frontend(folder: Path) -> list[str]:
    """프런트 코드에 금지한 기능이 있는지 찾는다. 테스트 파일(*.test.*)은 뺀다."""
    files = [
        path
        for path in sorted(folder.rglob("*"))
        if path.is_file() and path.suffix in CODE_SUFFIXES and ".test." not in path.name
    ]
    if not files:
        return ["frontend/src에서 검사할 코드를 찾지 못함"]
    problems = []
    for path in files:
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            for name in FORBIDDEN_CODE.findall(line):
                problems.append(f"코드에 {name}이(가) 있음 (frontend/src/{path.relative_to(folder).as_posix()}:{number})")
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="HAR 파일을 읽어 웹캠 영상이 밖으로 나가지 않았는지 확인한다.")
    parser.add_argument("har", type=Path, help="Chrome 개발자 도구에서 저장한 HAR 파일")
    args = parser.parse_args(argv)

    try:
        entries = load_entries(args.har)
    except (OSError, ValueError, RecursionError):
        print("실패: HAR 파일을 읽을 수 없음 (파일 경로와 형식을 확인하세요)")
        return 1

    origins, sizes, problems = check_entries(entries)
    problems += check_frontend(FRONTEND_SRC)

    print("접속한 곳별 요청 수")
    for name, count in origins.most_common():
        print(f"  {name}: {count}개")
    print(f"보낸 본문: {len(sizes)}개, 합계 {sum(size or 0 for size in sizes):,}바이트")
    for number, size in enumerate(sizes, start=1):
        print(f"  {number}번째: {'크기 모름' if size is None else f'{size:,}바이트'}")

    if problems:
        # 같은 이유가 여러 번 나오면 한 번만 쓰고 횟수를 붙인다
        reasons = [text if n == 1 else f"{text} x{n}" for text, n in Counter(problems).items()]
        print("실패: " + " / ".join(reasons))
        return 1
    print("통과: 좌표 JSON 말고 밖으로 보낸 것을 찾지 못함")
    return 0


if __name__ == "__main__":
    sys.exit(main())
