"""모델 B(1D-CNN) 학습 데이터: 같은 단어의 (사용자 동작, 시범 동작) 쌍.

- 입력: judge/aihub.py가 만든 data/processed (index.csv + npz, 형식은 docs/data-format.md).
  split은 미리 채워 둔다 (eval/split.py). 빈 행이 하나라도 있으면 ValueError
- 사용자 동작: 영상마다 synthesis.generate()로 normal, shape, position, both를 만든다 (원본은 그대로 쓰지 않음)
- 시범 동작: 같은 단어를 한 다른 촬영자의 원본. 어느 split의 표본이든 시범은 train 촬영자에서만 고른다
- 표본의 split은 사용자 촬영자의 split을 따른다
- 사용자와 시범을 따로 32프레임으로 재표본화해 둘 다 돌려준다. 입력 방식(쌍 그대로 / DTW 정렬 후 차이)은
  여기서 정하지 않는다

같은 영상에서 나온 네 종류는 같은 시범과 짝짓는다. 시범이 종류마다 다르면 모델이 시범의 차이를
오류로 외울 수 있기 때문이다. 난수는 표본마다 (시드, 단어, 촬영자, take, 반복, 종류)로 따로 만들어서
단어나 촬영자를 더해도 이미 있던 표본의 합성 결과는 바뀌지 않는다 (시범은 train 촬영자가 바뀌면 달라질 수 있음).

결과도 AI Hub 데이터에서 나온 것이라 저장소·공유 드라이브·AI 서비스에 올리지 않는다.

개수 확인 (프로젝트 맨 위 폴더에서, 좌표는 출력하지 않음):
    python ml/model_b/dataset.py --data data/processed --seed 0
"""
import argparse
import csv
import sys
import zlib
from collections import Counter
from pathlib import Path

import numpy as np

if __package__ in (None, ""):  # python ml/model_b/dataset.py 로 실행할 때
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.split import SPLITS  # noqa: E402
from judge.preprocess import resample_sequence  # noqa: E402
from synthesis.generate import KINDS, generate  # noqa: E402

INDEX_COLUMNS = ("word_id", "signer_id", "take", "split")


def load_index(data_dir):
    """index.csv를 읽고 split을 확인한다. (단어, 촬영자, take) 순서로 정렬한 행 목록을 돌려준다."""
    with open(Path(data_dir) / "index.csv", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        lost = [c for c in INDEX_COLUMNS if c not in (reader.fieldnames or [])]
        if lost:
            raise ValueError(f"index.csv에 없는 열: {', '.join(lost)}")
        rows = [{c: (r[c] or "").strip() for c in INDEX_COLUMNS} for r in reader]
    empty = sum(not r["split"] for r in rows)
    if empty:
        raise ValueError(f"index.csv에 split이 비어 있는 행이 {empty}개 있음 (eval/split.py로 먼저 채운다)")
    signer_split = {}
    for r in rows:
        if r["split"] not in SPLITS:
            raise ValueError(f"알 수 없는 split: {r['split']!r}")
        if signer_split.setdefault(r["signer_id"], r["split"]) != r["split"]:
            raise ValueError(f"{r['signer_id']} 촬영자가 여러 split에 들어 있음")
    return sorted(rows, key=_key)


def _key(row):
    return row["word_id"], row["signer_id"], row["take"]


def _load_raw(data_dir, row):
    """npz에서 재표본화 전 특징(*_raw)만 읽는다."""
    with np.load(Path(data_dir) / row["word_id"] / f"{row['signer_id']}_{row['take']}.npz") as d:
        return {k: d[k] for k in d.files if k.endswith("_raw")}


def _rng(seed, *parts):
    """시드와 표본 이름으로 정해지는 난수 생성기 (hash()는 실행할 때마다 달라서 쓰지 않는다)."""
    return np.random.default_rng([seed, zlib.crc32("/".join(map(str, parts)).encode("utf-8"))])


def _model_input(raw):
    """32프레임으로 재표본화. 실수는 float32 (npz 저장 형식과 같게)."""
    return {k: v.astype(np.float32) if v.dtype.kind == "f" else v for k, v in resample_sequence(raw).items()}


def build_dataset(data_dir, seed=0, repeats=1):
    """data_dir의 모든 영상으로 표본을 만든다. 영상 하나당 최대 repeats × 4종류.

    반환: (samples, report)
    samples: 표본 dict 목록
      user, ref: resample_sequence()의 결과 (hand_shape, hand_angle, position, position_valid, mask)
      shape_label, position_label: "correct" / "wrong"
      split, word_id, kind, user_signer, user_take, ref_signer, ref_take
    report:
      skipped: Counter {(word_id, kind): generate()가 ValueError를 내서 빠진 표본 수}
      no_ref: Counter {(word_id, split): 시범으로 쓸 다른 train 촬영자가 없어 빠진 영상 수}
    """
    if repeats < 1:
        raise ValueError("repeats는 1 이상이어야 함")
    rows = load_index(data_dir)
    raws = {_key(r): _load_raw(data_dir, r) for r in rows}
    refs = {k: _model_input(raws[k]) for k in (_key(r) for r in rows if r["split"] == "train")}

    samples, skipped, no_ref = [], Counter(), Counter()
    for row in rows:
        key = _key(row)
        word, signer, take = key
        choices = [k for k in refs if k[0] == word and k[1] != signer]
        if not choices:
            no_ref[word, row["split"]] += 1
            continue
        for i in range(repeats):
            ref_key = choices[_rng(seed, *key, i, "ref").integers(len(choices))]
            for kind in KINDS:
                try:
                    out, meta = generate(raws[key], _rng(seed, *key, i, kind), kind)
                except ValueError:
                    skipped[word, kind] += 1
                    continue
                samples.append({
                    "user": _model_input(out),
                    "ref": {k: v.copy() for k, v in refs[ref_key].items()},  # 표본끼리 배열을 나눠 쓰지 않게
                    "shape_label": meta["shape_label"], "position_label": meta["position_label"],
                    "split": row["split"], "word_id": word, "kind": kind,
                    "user_signer": signer, "user_take": take,
                    "ref_signer": ref_key[1], "ref_take": ref_key[2],
                })
    return samples, {"skipped": skipped, "no_ref": no_ref}


def format_report(samples, report):
    """표본 수와 빠진 수 요약 (개수만, 좌표 없음)."""
    made = Counter((s["split"], s["kind"]) for s in samples)
    lines = [f"표본 {len(samples)}개"]
    for split in SPLITS:
        lines.append(f"  {split}: " + ", ".join(f"{k} {made[split, k]}" for k in KINDS))
    skipped = report["skipped"]
    lines.append(f"합성하지 못해 빠진 표본 {sum(skipped.values())}개")
    for word in sorted({w for w, _ in skipped}):
        lines.append(f"  {word}: " + ", ".join(f"{k} {skipped[word, k]}" for k in KINDS if skipped[word, k]))
    if report["no_ref"]:
        lines.append(f"시범으로 쓸 다른 train 촬영자가 없어 빠진 영상 {sum(report['no_ref'].values())}개")
        lines += [f"  {word} ({split}): {n}" for (word, split), n in sorted(report["no_ref"].items())]
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description="모델 B 학습 표본을 만들어 보고 개수를 출력 (저장하지 않음)")
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--repeats", type=int, default=1, help="영상·종류마다 만들 표본 수")
    a = ap.parse_args(argv)
    print(format_report(*build_dataset(a.data, a.seed, a.repeats)))


if __name__ == "__main__":
    main()
