"""AI Hub '수어 영상' 키포인트 → 전처리 입력 프레임.

AI Hub 키포인트는 OpenPose 형식(몸 25점, 손 21점, 픽셀 좌표 x·y·신뢰도)이라
웹앱 형식(docs/api-spec.md 4절)과 다르다. 여기서 웹앱과 같은 모양으로 바꾼 뒤 같은 전처리를 쓴다.

- 몸: 25점 중 7점만 이름 키로. OpenPose의 R/L은 수어 하는 사람 기준이라 그대로 r_/l_에 넣는다
- 손: 라벨 없이 목록으로. 좌우는 웹앱과 똑같이 전처리가 몸 손목을 보고 정한다
- 내린 손은 뺀다: AI Hub 영상은 전신에 가까워 안 쓰는 손도 늘 보인다. 그대로 두면 한 손 단어도
  시범에서 두 손이 보이는 것이 되어, 한 손만 찍힌 사용자가 HAND_NOT_VISIBLE로 보류된다
- 좌표가 이미 픽셀이므로 전처리에는 width=1, height=1을 넘긴다 (to_raw)

데이터는 받은 사람 컴퓨터에서만 다룬다. 저장소·공유 드라이브·AI 서비스에 올리지 않는다.

실행 (프로젝트 맨 위 폴더에서):
    python ml/judge/aihub.py --keypoints 01_real_word_keypoint.zip --labels 01_real_word_morpheme.zip --map word_map.csv
저장 위치의 기본값은 저장소 안 data/processed다. OneDrive·iCloud처럼 자동으로 올라가는 폴더에서 작업하면 --out으로
다른 폴더를 정한다
word_map.csv는 word_id,aihub_id 두 열 (예: w01,WORD0001). 결과는 data/processed/ (docs/data-format.md)
한 촬영자만 다른 동작을 한 영상은 aihub_exclude.csv에 적어 두면 빼고 변환한다
"""
import argparse
import csv
import json
import re
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np

if __package__ in (None, ""):  # python ml/judge/aihub.py 로 실행할 때
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from judge.preprocess import preprocess_sequence, resample_sequence  # noqa: E402

EXCLUDE_FILE = Path(__file__).with_name("aihub_exclude.csv")  # 쓰지 않을 영상: word_id,signer_id,reason
FPS = 30
ANGLE = "F"  # 5각도 중 정면만 쓴다 (웹캠과 같은 방향)

# OpenPose BODY_25 번호
POSE_INDEX = {
    "nose": 0, "r_shoulder": 2, "r_elbow": 3, "r_wrist": 4, "l_shoulder": 5, "l_elbow": 6, "l_wrist": 7,
}

# 잠정값 (OpenPose 신뢰도는 MediaPipe visibility와 기준이 달라서 여기서 따로 거른다)
POSE_CONF_MIN = 0.2  # 이보다 낮은 몸 점은 못 찾은 것으로 본다
HAND_CONF_MIN = 0.2  # 손 21점 평균이 이보다 낮으면 못 찾은 손
REST_BELOW = 1.1  # 손목이 어깨 중점보다 이만큼(어깨 너비 배수) 아래면 내린 손

_NAME = re.compile(r"(WORD\d+)_REAL(\d+)_([A-Z])", re.I)


def _triples(person, key):
    v = np.asarray(person.get(key) or [], dtype=np.float64)
    return v[: len(v) // 3 * 3].reshape(-1, 3)


def _person(data):
    people = data.get("people") if isinstance(data, dict) else None
    if isinstance(people, list):
        people = people[0] if people else None
    return people if isinstance(people, dict) else {}


def convert_frame(data, drop_rest=True):
    """OpenPose JSON 한 장 → {"body": {...7점...}, "hands": [...]} (픽셀 좌표)."""
    person = _person(data)
    pose = _triples(person, "pose_keypoints_2d")
    body = {}
    for key, i in POSE_INDEX.items():
        ok = i < len(pose) and pose[i, 2] >= POSE_CONF_MIN
        # 신뢰도 기준은 위에서 이미 봤으므로 visibility는 1로 둔다
        body[key] = [float(pose[i, 0]), float(pose[i, 1]), 0.0, 1.0] if ok else None

    ls, rs = body["l_shoulder"], body["r_shoulder"]
    limit = None
    if drop_rest and ls and rs:
        width = float(np.hypot(ls[0] - rs[0], ls[1] - rs[1]))
        limit = (ls[1] + rs[1]) / 2 + REST_BELOW * width

    hands = []
    for key in ("hand_right_keypoints_2d", "hand_left_keypoints_2d"):
        h = _triples(person, key)
        # 못 찾은 점은 (0, 0, 0)이라 하나라도 있으면 손 모양이 틀어진다
        if len(h) != 21 or (h[:, 2] <= 0).any() or h[:, 2].mean() < HAND_CONF_MIN:
            continue
        if limit is not None and h[0, 1] > limit:
            continue
        hands.append({"points": [[float(x), float(y), 0.0] for x, y, _ in h], "score": float(h[:, 2].mean())})
    return {"body": body, "hands": hands}


def to_raw(frames):
    """변환한 프레임 → 재표본화 전 특징. 좌표가 이미 픽셀이라 크기는 1로 넘긴다."""
    return preprocess_sequence(frames, 1, 1)


def load_spans(label_zip):
    """라벨 zip → {(aihub_id, 촬영자): (시작 초, 끝 초)}. 정면 영상만."""
    spans = {}
    with zipfile.ZipFile(label_zip) as z:
        for name in z.namelist():
            m = _NAME.search(name.rsplit("/", 1)[-1])
            if not m or m.group(3).upper() != ANGLE or not name.lower().endswith(".json"):
                continue
            segs = json.loads(z.read(name).decode("utf-8-sig")).get("data") or []
            if segs:
                spans[m.group(1).upper(), m.group(2)] = (min(s["start"] for s in segs), max(s["end"] for s in segs))
    return spans


class KeypointZip:
    """키포인트 zip을 풀지 않고 필요한 영상만 읽는다."""

    def __init__(self, path, aihub_ids=None):
        self.zip = zipfile.ZipFile(path)
        want = {i.upper() for i in aihub_ids} if aihub_ids is not None else None
        self.files = defaultdict(list)
        for name in self.zip.namelist():
            m = _NAME.search(name)
            if not m or m.group(3).upper() != ANGLE or not name.lower().endswith(".json"):
                continue
            if want is None or m.group(1).upper() in want:
                self.files[m.group(1).upper(), m.group(2)].append(name)
        for names in self.files.values():
            names.sort()

    def close(self):
        self.zip.close()

    def signers(self, aihub_id):
        return sorted(s for w, s in self.files if w == aihub_id.upper())

    def frames(self, aihub_id, signer, span=None, drop_rest=True):
        """영상 하나 → 변환한 프레임 목록. span(초)을 주면 동작 구간만."""
        names = self.files.get((aihub_id.upper(), signer), [])
        if span is not None:
            names = names[max(0, int(span[0] * FPS)): int(span[1] * FPS) + 1]
        return [convert_frame(json.loads(self.zip.read(n).decode("utf-8-sig")), drop_rest) for n in names]


def save_npz(path, raw):
    """docs/data-format.md 저장 형식 (실수는 float32)."""
    out = {**resample_sequence(raw), **raw}
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **{k: v.astype(np.float32) if v.dtype.kind == "f" else v for k, v in out.items()})


def convert(keypoint_zips, label_zip, word_map, out_dir, exclude=()):
    """word_map {word_id: aihub_id}의 영상을 npz로 저장하고 index.csv를 갱신한다.

    반환: (저장한 영상 수, 빠진 것). 빠진 것은 zip에 없으면 "w01", 촬영자 한 명의 라벨에
    동작 구간이 없거나 프레임이 없어 건너뛰었으면 "w01/s02".
    exclude의 (word_id, signer_id)는 저장하지 않고, 전에 저장한 것이 있으면 지운다.
    """
    out_dir = Path(out_dir)
    spans = load_spans(label_zip) if label_zip else {}
    index = out_dir / "index.csv"
    cols = ["word_id", "signer_id", "take", "n_frames", "split"]
    rows, extra = {}, []
    if index.exists():  # 촬영자 zip을 하나씩 받아 차례로 돌려도 앞 결과가 남는다
        with open(index, newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            extra = [c for c in reader.fieldnames or [] if c not in cols]  # 사람이 더한 열도 지우지 않는다
            rows = {(r["word_id"], r["signer_id"], r["take"]): r for r in reader}
    done, missing, skipped = 0, set(word_map), []
    for path in keypoint_zips:
        kz = KeypointZip(path, word_map.values())
        try:
            for word_id, aihub_id in word_map.items():
                for signer in kz.signers(aihub_id):
                    missing.discard(word_id)
                    signer_id = f"s{int(signer):02d}"
                    npz = out_dir / word_id / f"{signer_id}_1.npz"
                    if (word_id, signer_id) in exclude:
                        rows.pop((word_id, signer_id, "1"), None)
                        npz.unlink(missing_ok=True)
                        continue
                    span = spans.get((aihub_id.upper(), signer))
                    if label_zip and span is None:  # 구간을 모르면 준비·마무리 동작까지 섞이므로 쓰지 않는다
                        skipped.append(f"{word_id}/{signer_id}")
                        continue
                    frames = kz.frames(aihub_id, signer, span)
                    if not frames:
                        skipped.append(f"{word_id}/{signer_id}")
                        continue
                    save_npz(npz, to_raw(frames))
                    old = rows.get((word_id, signer_id, "1"), {})
                    rows[word_id, signer_id, "1"] = {
                        **{c: old.get(c, "") for c in extra},
                        "word_id": word_id, "signer_id": signer_id, "take": "1",
                        "n_frames": len(frames), "split": old.get("split", ""),  # 분할은 평가 담당이 채운다
                    }
                    done += 1
        finally:
            kz.close()
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = index.with_suffix(".tmp")  # 쓰다가 멈춰도 원래 index.csv가 남도록 다 쓴 뒤에 바꾼다
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, cols + extra, restval="", extrasaction="ignore")
        w.writeheader()
        w.writerows(rows[k] for k in sorted(rows))
    tmp.replace(index)
    return done, sorted(missing) + skipped


def load_word_map(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return {r["word_id"].strip(): r["aihub_id"].strip().upper() for r in csv.DictReader(f) if r["word_id"].strip()}


def load_exclude(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return {(r["word_id"].strip(), r["signer_id"].strip()) for r in csv.DictReader(f) if r["word_id"].strip()}


def main(argv=None):
    ap = argparse.ArgumentParser(description="AI Hub 키포인트 zip → 전처리 결과(npz)")
    ap.add_argument("--keypoints", nargs="+", required=True, help="NN_real_word_keypoint.zip (여러 개 가능)")
    ap.add_argument("--labels", help="01_real_word_morpheme.zip (있으면 동작 구간만 자른다)")
    ap.add_argument("--map", required=True, help="word_id,aihub_id 열이 있는 CSV")
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--exclude", default=EXCLUDE_FILE, help="쓰지 않을 영상 목록 CSV (기본: aihub_exclude.csv)")
    a = ap.parse_args(argv)
    exclude = load_exclude(a.exclude)
    done, missing = convert(a.keypoints, a.labels, load_word_map(a.map), a.out, exclude)
    print(f"영상 {done}개 저장: {a.out}")
    if exclude:
        print("다른 동작이라 쓰지 않는 영상:", ", ".join("/".join(e) for e in sorted(exclude)))
    if missing:
        print("빠진 것 (단어만 = zip에 없음, 단어/촬영자 = 동작 구간 없음):", ", ".join(missing))


if __name__ == "__main__":
    main()
