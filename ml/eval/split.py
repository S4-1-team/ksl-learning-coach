"""팀이 정한 촬영자 목록으로 index.csv의 split을 채운다.

python ml/eval/split.py --index 경로 --train s01,s02 --val s03 --test s04
"""
import argparse
import csv
import tempfile
from pathlib import Path

SPLITS = ("train", "val", "test")


def assign_split(rows, train, val, test):
    """모든 촬영자가 한 분할에만 속하는지 확인하고 새 행 목록을 반환한다."""
    assignment = {}
    for split, signers in zip(SPLITS, (train, val, test)):
        if not signers:
            raise ValueError(f"{split} 분할이 비어 있습니다")
        for signer in signers:
            if not signer:
                raise ValueError(f"{split}에 빈 촬영자 ID가 있습니다")
            if signer in assignment and assignment[signer] != split:
                raise ValueError(f"{signer} 촬영자가 {assignment[signer]}, {split}에 겹칩니다")
            assignment[signer] = split

    present = {row["signer_id"] for row in rows}
    missing = present - assignment.keys()
    extra = assignment.keys() - present
    if missing:
        raise ValueError(f"분할 목록에 없는 촬영자: {sorted(missing)}")
    if extra:
        raise ValueError(f"행에 없는 촬영자: {sorted(extra)}")
    return [dict(row, split=assignment[row["signer_id"]]) for row in rows]


def missing_word_splits(rows):
    """분할을 채운 행에서 표본이 빠진 단어만 {word_id: [분할 이름, ...]}으로 반환한다."""
    present = {}
    for row in rows:
        present.setdefault(row["word_id"], set()).add(row["split"])
    return {
        word: [split for split in SPLITS if split not in found]
        for word, found in present.items() if not found.issuperset(SPLITS)
    }


def _write_index(index, columns, rows):
    # Windows에서도 교체 전에 임시 파일을 닫고, 쓰기나 교체 실패 시 정리한다.
    tmp = tempfile.NamedTemporaryFile(
        mode="w", dir=index.parent, encoding="utf-8", newline="", delete=False
    )
    path = Path(tmp.name)
    try:
        with tmp:
            writer = csv.DictWriter(tmp, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
        path.replace(index)
    finally:
        path.unlink(missing_ok=True)


def _signers(value):
    return [signer.strip() for signer in value.split(",") if signer.strip()]


def main(argv=None):
    parser = argparse.ArgumentParser(description="촬영자별로 index.csv의 split 채우기")
    parser.add_argument("--index", type=Path, required=True)
    for split in SPLITS:
        parser.add_argument(f"--{split}", type=_signers, required=True)
    args = parser.parse_args(argv)

    with args.index.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f, strict=True)
        columns = reader.fieldnames or []
        if not {"word_id", "signer_id", "split"}.issubset(columns) or len(set(columns)) != len(columns):
            parser.error("index.csv의 필수 열이 없거나 열 이름이 중복됩니다")
        rows = list(reader)
    if any(None in row or None in row.values() for row in rows):
        parser.error("index.csv의 열 개수가 맞지 않습니다")
    try:
        assigned = assign_split(rows, args.train, args.val, args.test)
    except ValueError as exc:
        parser.error(str(exc))

    _write_index(args.index, columns, assigned)
    for word, missing in missing_word_splits(assigned).items():
        print(f"{word} 표본 없음: {', '.join(missing)}")


if __name__ == "__main__":
    main()
