"""앱에서 저장한 촬영 JSON → 단어별 시범 파일. 시범으로 쓸 수 있는지 검사하고, 통과한 것만 저장한다.

- 입력: 촬영 화면의 "키포인트 JSON 저장"으로 받은 파일 (판정 요청과 같은 모양, docs/api-spec.md 5.3)
- 출력: server/app/references/<단어 ID>.json. sample_reference.json에 word_id와 fps를 더한 모양
- 동작 앞뒤에 손이 없는 프레임은 잘라낸다. session_id는 저장하지 않는다
- 팀이 직접 찍은 것만 쓴다. AI Hub 데이터로 만든 좌표는 저장소에 올릴 수 없다

실행 (프로젝트 맨 위 폴더에서):
    python ml/judge/reference.py --check ~/Downloads/w01_*.json    # 검사만
    python ml/judge/reference.py ~/Downloads/<고른 파일>.json       # 검사하고 저장
한 단어를 여러 번 찍었으면 --check로 보고 하나만 골라 저장한다
"""
import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np

if __package__ in (None, ""):  # python ml/judge/reference.py 로 실행할 때
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from judge.baseline_a import active_hands, judge  # noqa: E402
from judge.preprocess import BODY_VIS_MIN, hand_visible, preprocess_sequence  # noqa: E402

NOTE = "팀 직접 촬영. AI Hub 데이터가 아니다"
HAND_NAMES = ("왼손", "오른손")
# 판정 코드의 최소 조건보다 넉넉하게 잡은 값. 아슬아슬한 시범은 다시 찍는 편이 낫다
HAND_RATIO_MIN = 0.8  # 판정하는 손이 보이는 프레임 비율
SHOULDER_RATIO_MIN = 0.9  # 양 어깨가 보이는 프레임 비율
FRAMES_MIN = 20
OUTSIDE_RATIO_MAX = 0.1  # 손 점이 화면 밖으로 나간 프레임이 이보다 많으면 알림


def to_reference(request):
    """앱이 저장한 판정 요청 → 시범 파일 내용."""
    capture = request["capture"]
    frames = capture["frames"]
    seen = [i for i, f in enumerate(frames) if f["hands"]]
    frames = frames[seen[0]:seen[-1] + 1] if seen else []
    start = frames[0]["t"] if frames else 0
    return {
        "word_id": request["word_id"],
        "note": NOTE,
        "width": capture["width"],
        "height": capture["height"],
        "fps": capture["fps"],
        "frames": [{"t": f["t"] - start, "hands": f["hands"], "body": f["body"]} for f in frames],
    }


def check(ref):
    """시범 파일 내용 → (다시 찍어야 하는 이유, 눈으로 볼 것, 요약). 이유가 없으면 시범으로 쓸 수 있다."""
    frames = ref["frames"]
    if not frames:
        return ["손이 한 번도 보이지 않음"], [], "프레임 0개"
    raw = preprocess_sequence(frames, ref["width"], ref["height"])
    ratios = [float(hand_visible(raw["mask_raw"], k).mean()) for k in range(2)]
    shoulders = float(np.mean([all((f["body"][k] or [0])[-1] >= BODY_VIS_MIN for k in ("l_shoulder", "r_shoulder"))
                               for f in frames]))
    hands = active_hands(raw)
    summary = (f"프레임 {len(frames)}개, 왼손 {ratios[0]:.0%}, 오른손 {ratios[1]:.0%}, 양 어깨 {shoulders:.0%}, "
               f"판정하는 손: {', '.join(HAND_NAMES[k] for k in hands) or '없음'}")

    problems, notes = [], []
    if len(frames) < FRAMES_MIN:
        problems.append(f"손이 보인 구간이 프레임 {len(frames)}개로 짧음 ({FRAMES_MIN}개 이상)")
    if shoulders < SHOULDER_RATIO_MIN:
        problems.append(f"양 어깨가 {shoulders:.0%}만 보임 ({SHOULDER_RATIO_MIN:.0%} 이상)")
    for k in hands:
        if ratios[k] < HAND_RATIO_MIN:
            problems.append(f"{HAND_NAMES[k]}이 {ratios[k]:.0%}만 보임 ({HAND_RATIO_MIN:.0%} 이상)")
    if hands == [0]:
        problems.append("왼손으로 한 동작. 한 손 동작은 오른손으로 찍기")
    try:  # 같은 동작을 넣었을 때도 보류되면 시범으로 쓸 수 없다
        reason = judge(raw, raw)["hold_reason"]
        if reason:
            problems.append(f"이 시범을 그대로 따라 해도 보류됨 ({reason})")
    except ValueError as exc:
        problems.append(str(exc))

    if hands == [0, 1]:
        notes.append("두 손을 모두 판정함. 한 손 동작이면 쉬는 손을 화면 밖에 두고 다시 찍기")
    outside = float(np.mean([any(not (0 <= v <= 1) for h in f["hands"] for p in h["points"] for v in p[:2])
                             for f in frames]))
    if outside > OUTSIDE_RATIO_MAX:
        notes.append(f"프레임 {outside:.0%}에서 손 일부가 화면 밖으로 나감")
    return problems, notes, summary


def load_word_names(path):
    return {w["id"]: w["gloss"] for w in json.loads(Path(path).read_text(encoding="utf-8"))}


def find_files(args):
    """명령에 적은 경로 → (파일 목록, 찾지 못한 것). 윈도우 PowerShell은 *와 ~를 풀어 주지 않아서 여기서 푼다."""
    files, missing = [], []
    for arg in args:
        path = Path(arg).expanduser()
        found = [path] if path.is_file() else [p for p in map(Path, sorted(glob.glob(str(path)))) if p.is_file()]
        files += found
        if not found:
            missing.append(arg)
    return list(dict.fromkeys(files)), missing


def main(argv=None):
    ap = argparse.ArgumentParser(description="앱에서 저장한 촬영 JSON → 단어별 시범 파일")
    ap.add_argument("files", nargs="+", help="앱에서 저장한 JSON (여러 개 가능)")
    ap.add_argument("--out", default="server/app/references")
    ap.add_argument("--words", default="server/app/words.json")
    ap.add_argument("--check", action="store_true", help="검사만 하고 저장하지 않음")
    a = ap.parse_args(argv)

    files, missing = find_files(a.files)
    for arg in missing:
        print(f"[오류] {arg}: 파일을 찾을 수 없음")
    names, passed, failed = load_word_names(a.words), {}, len(missing)
    for path in files:
        try:
            ref = to_reference(json.loads(path.read_text(encoding="utf-8")))
            problems, notes, summary = check(ref)
        except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
            print(f"[오류] {path.name}: 앱에서 저장한 촬영 JSON이 아님 ({type(exc).__name__})")
            failed += 1
            continue
        word = ref["word_id"]
        if word not in names:
            problems.insert(0, f"단어 목록에 없는 ID: {word}")
        print(f"[{'다시 찍기' if problems else '통과'}] {path.name} {word} {names.get(word, '')}: {summary}")
        for text in problems:
            print(f"    - {text}")
        for text in notes:
            print(f"    - (확인) {text}")
        if problems:
            failed += 1
        else:
            passed.setdefault(word, []).append((path, ref))

    if not a.check:
        many = {w: [p.name for p, _ in v] for w, v in passed.items() if len(v) > 1}
        if many:
            ap.error("한 단어에 파일이 여러 개라 저장하지 않음. 하나만 고르기: "
                     + "; ".join(f"{w} ({', '.join(files)})" for w, files in many.items()))
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        for word, [(_, ref)] in sorted(passed.items()):
            text = json.dumps(ref, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
            (out / f"{word}.json").write_text(text + "\n", encoding="utf-8")
        print(f"\n시범 {len(passed)}개 저장: {a.out}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
