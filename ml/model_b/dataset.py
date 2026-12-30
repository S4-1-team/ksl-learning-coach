"""모델 B(1D-CNN) 학습 데이터: 같은 단어의 (사용자 동작, 시범 동작) 쌍.

- 입력: judge/aihub.py가 만든 data/processed (index.csv + npz, 형식은 docs/data-format.md).
  split은 미리 채워 둔다 (eval/split.py). 빈 행이 하나라도 있으면 ValueError
- 사용자 동작: 영상마다 synthesis.generate()로 normal, shape, position, both를 만든다 (원본은 그대로 쓰지 않음)
- 시범 동작: 같은 단어를 한 다른 촬영자의 원본. 어느 split의 표본이든 시범은 train 촬영자에서만 고른다.
  판정할 손이 없거나 그 손의 수위 프레임이 MIN_FRAMES보다 적은 영상은 시범으로 쓰지 않고,
  판정할 손(active_hands)이 사용자 영상과 같은 시범만 짝짓는다. 또 재표본화한 뒤 그 손마다 손이 둘 다
  보이는 프레임과 수위가 둘 다 유효한 프레임이 각각 MIN_RESAMPLED_POSITION 이상이어야 한다
  (겹치는 구간이 없으면 비교할 수 없음). 종류마다 조건이 다르면 종류로 시범을 맞힐 수 있어서 네 종류에 똑같이 쓴다
- 수위 오류(position, both): 촬영자마다 손 위치가 달라서, 옮긴 손이 오히려 시범에 가까워질 수 있다.
  그러면 라벨이 틀리므로 원본보다 시범에서 멀어질 때까지 다시 뽑는다 (MAX_DRAWS번까지).
  기준선 A의 임계값으로 거르면 A에 유리한 데이터가 되므로 쓰지 않는다
- 수형 오류(shape, both): 시범에 손이 안 보이는 구간에만 변형이 있으면 비교로 알 수 없다. 손이 둘 다 보이는
  프레임에서 잰 손가락 끝 이동이 MIN_TIP_SHIFT 이상일 때까지 같은 방법으로 다시 뽑는다.
  또 촬영자마다 손 모양이 달라서, 바꾼 손가락이 오히려 시범과 비슷해질 수 있다 (시범만 새끼손가락을 접었는데
  사용자의 새끼손가락을 접은 경우 등). 그래서 바꾼 손가락의 손목~손끝 거리가 시범과 벌어진 정도도
  원본보다 커야 한다. 여기에도 기준선 A의 임계값은 쓰지 않는다
- 표본의 split은 사용자 촬영자의 split을 따른다
- 사용자와 시범을 따로 32프레임으로 재표본화해 둘 다 돌려준다. 입력 방식(쌍 그대로 / DTW 정렬 후 차이)은
  여기서 정하지 않는다
- 실제 영상 쌍 (real_pairs=True일 때만, 기본은 꺼짐): 합성 표본 뒤에 train 촬영자끼리의 원본 쌍을 더한다.
  조건(시범, 판정할 손, 겹치는 프레임)은 합성 표본과 같다. 같은 단어는 두 요소 모두 correct, 다른 단어는 태그가
  확실히 다른 요소만 wrong이고 나머지 요소는 정답을 몰라 라벨 키가 없다 (학습할 때 손실에서 빠짐).
  사용자 영상마다 요소별 correct와 wrong 수를 똑같이 맞춘다. 맞출 수 없는 영상은 실제 쌍을 만들지 않는다.
  그래서 실제 쌍에서는 사용자 영상만 보고 정답을 맞힐 수 없다. 합성 표본은 켜든 끄든 같다

같은 영상에서 나온 네 종류는 같은 시범과 짝짓는다. 시범이 종류마다 다르면 모델이 시범의 차이를
오류로 외울 수 있기 때문이다. 난수는 표본마다 (시드, 단어, 촬영자, take, 반복, 종류)로 따로 만들어서
다른 단어를 더하거나 행 순서를 바꿔도 이미 있던 표본은 바뀌지 않는다. 단, 같은 단어의 train 영상이 바뀌면
고르는 시범이 달라질 수 있고, 시범을 보고 다시 뽑기 때문에 합성 결과도 달라질 수 있다.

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
from judge import fit  # noqa: E402
from judge.baseline_a import MIN_FRAMES, active_hands  # noqa: E402
from judge.preprocess import FINGER_CHAINS, hand_visible, position_valid, resample_sequence  # noqa: E402
from synthesis.generate import (HAND_NAMES, KINDS, MIN_RESAMPLED_POSITION, MIN_TIP_SHIFT, PALM_POINTS,  # noqa: E402
                                _check_finite, generate, tip_shift)

MAX_DRAWS = 20  # 수형·수위 오류가 시범과 비교해 드러날 때까지 뽑는 횟수 상한
INDEX_COLUMNS = ("word_id", "signer_id", "take", "split")
REAL_KINDS = ("real_same", "real_other")  # 합성하지 않은 쌍: 같은 단어, 다른 단어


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
    repeated = sorted("/".join(k) for k, n in Counter(map(_key, rows)).items() if n > 1)
    if repeated:
        raise ValueError(f"index.csv에 중복된 행이 있음 (단어/촬영자/take): {', '.join(repeated)}")
    return sorted(rows, key=_key)


def _key(row):
    return row["word_id"], row["signer_id"], row["take"]


def _load_raw(data_dir, row):
    """npz에서 재표본화 전 특징(*_raw)만 읽는다. 보이는 손의 좌표·각도나 유효한 수위에 NaN·inf가 있으면 ValueError."""
    path = Path(data_dir) / row["word_id"] / f"{row['signer_id']}_{row['take']}.npz"
    with np.load(path) as d:
        raw = {k: d[k] for k in d.files if k.endswith("_raw")}
    try:
        _check_finite(raw)
    except ValueError as e:
        raise ValueError(f"{path}: {e}") from e
    return raw


def _rng(seed, *parts):
    """시드와 표본 이름으로 정해지는 난수 생성기 (hash()는 실행할 때마다 달라서 쓰지 않는다)."""
    return np.random.default_rng([seed, zlib.crc32("/".join(map(str, parts)).encode("utf-8"))])


def _model_input(raw):
    """32프레임으로 재표본화. 실수는 float32 (npz 저장 형식과 같게)."""
    return {k: v.astype(np.float32) if v.dtype.kind == "f" else v for k, v in resample_sequence(raw).items()}


def _usable_ref(raw):
    """시범으로 쓸 수 있는지: 판정할 손이 있고, 그 손마다 수위 프레임이 MIN_FRAMES 이상."""
    hands = active_hands(raw)
    return bool(hands) and all(position_valid(raw, k).sum() >= MIN_FRAMES for k in hands)


def _enough_overlap(user, ref, hands):
    """재표본화한 두 동작에서 판정할 손마다 비교할 수 있는 프레임이 충분한지."""
    return all(
        both.sum() >= MIN_RESAMPLED_POSITION
        for k in hands
        for both in (hand_visible(user["mask"], k) & hand_visible(ref["mask"], k),
                     user["position_valid"][:, k] & ref["position_valid"][:, k])
    )


def _undo_rotation(before, after):
    """after에서 공통 회전을 되돌린다. 합성이 손바닥 점에는 회전만 주므로 그 점들로 회전을 구한다."""
    a, b = (p[..., 0] + 1j * p[..., 1] for p in (before.astype(np.float64), after.astype(np.float64)))
    z = np.sum(a[:, PALM_POINTS] * np.conj(b[:, PALM_POINTS]))
    if abs(z) == 0:
        return after
    b = b * (z / abs(z))
    return np.stack([b.real, b.imag], axis=-1)


def visible_tip_shift(original, user, ref, k, finger):
    """사용자와 시범의 k번 손이 둘 다 보이는 프레임에서 원본 대비 손가락 끝 이동 평균 (손 크기 배수, 공통 회전 제외)."""
    ok = hand_visible(user["mask"], k) & hand_visible(ref["mask"], k)
    if not ok.any():
        return 0.0
    before, after = original["hand_shape"][ok, k], user["hand_shape"][ok, k]
    return tip_shift(before, _undo_rotation(before, after), finger)


def reach_distance(user, ref, k, finger):
    """두 동작의 k번 손에서 손가락 하나의 손목~손끝 거리 차이 평균 (손 크기 배수). 둘 다 보이는 프레임이 없으면 NaN."""
    ok = hand_visible(user["mask"], k) & hand_visible(ref["mask"], k)
    if not ok.any():
        return float("nan")
    wrist, tip = FINGER_CHAINS[finger][0], FINGER_CHAINS[finger][-1]
    u, r = (np.linalg.norm(s["hand_shape"][ok, k, tip] - s["hand_shape"][ok, k, wrist], axis=1) for s in (user, ref))
    return float(np.abs(u - r).mean())


def position_distance(user, ref, k):
    """재표본화한 두 동작의 k번 손 수위 거리 평균 (어깨 너비 배수). 둘 다 position_valid인 프레임이 없으면 NaN."""
    ok = user["position_valid"][:, k] & ref["position_valid"][:, k]
    if not ok.any():
        return float("nan")
    return float(np.linalg.norm(user["position"][ok, k] - ref["position"][ok, k], axis=1).mean())


def _synthesize(raw, original, ref, kind, rng):
    """합성 표본 하나 → (사용자 입력, 합성 raw, meta, None). 오류가 끝까지 드러나지 않으면 (None, None, None, 이유).

    이유는 "shape_hidden"(수형이 겹치는 구간에 안 보임), "shape_not_farther"(수형이 시범에서 안 멀어짐),
    "not_farther"(수위가 시범에서 안 멀어짐). 여러 이유가 나왔으면 가장 자주 막은 것 (같으면 이 순서로 앞의 것).
    original: raw를 재표본화한 것. generate()의 ValueError는 그대로 올린다.
    """
    failed = {"shape_hidden": 0, "shape_not_farther": 0, "not_farther": 0}
    for _ in range(MAX_DRAWS):
        out, meta = generate(raw, rng, kind)
        user = _model_input(out)
        k = HAND_NAMES.index(meta["hand"]) if meta["hand"] is not None else None
        reasons = []
        # 거리가 NaN(비교할 프레임 없음)이면 멀어지지 않은 것으로 본다
        if meta["shape_label"] == "wrong":
            f = meta["finger"]
            if visible_tip_shift(original, user, ref, k, f) < MIN_TIP_SHIFT:
                reasons.append("shape_hidden")
            if not reach_distance(user, ref, k, f) > reach_distance(original, ref, k, f):
                reasons.append("shape_not_farther")
        if meta["position_label"] == "wrong":
            if not position_distance(user, ref, k) > position_distance(original, ref, k):
                reasons.append("not_farther")
        if not reasons:
            return user, out, meta, None
        for reason in reasons:
            failed[reason] += 1
    return None, None, None, max(failed, key=failed.get)


def real_labels(tags, user_word, ref_word):
    """합성하지 않은 쌍의 요소별 정답. 정답을 모르는 요소(태그가 같거나 비어 있음)는 넣지 않는다."""
    if user_word == ref_word:
        return dict.fromkeys(fit.ELEMENTS, "correct")
    if user_word not in tags or ref_word not in tags:
        return {}
    return {e: "wrong" for e in fit.ELEMENTS if fit.differs(tags, user_word, ref_word, e)}


def _pick_real(word, same, others, tags, rng):
    """사용자 영상 하나의 실제 쌍 시범 [(시범 키, 정답)]. 요소별 correct와 wrong 수가 같다. 맞출 수 없으면 빈 목록.

    same, others: 조건에 맞는 같은 단어, 다른 단어 시범의 키.
    """
    groups = {("shape", "position"): [], ("shape",): [], ("position",): []}
    for k in others:
        wrong = tuple(real_labels(tags, word, k[0]))
        if wrong:
            groups[wrong].append(k)
    both, shape, position = groups.values()
    n = min(len(same), len(both) + len(shape), len(both) + len(position))
    # 두 요소가 모두 다른 쌍을 n_both개 쓰면 한 요소만 다른 쌍은 요소마다 n - n_both개가 필요하다
    n_both = int(rng.integers(max(0, n - len(shape), n - len(position)), min(n, len(both)) + 1))
    picked = []
    for keys, count in ((same, n), (both, n_both), (shape, n - n_both), (position, n - n_both)):
        picked += [keys[i] for i in sorted(rng.choice(len(keys), count, replace=False))] if count else []
    return [(k, real_labels(tags, word, k[0])) for k in picked]


def build_dataset(data_dir, seed=0, repeats=1, splits=SPLITS, *, include_raw=False, real_pairs=False, tags=None,
                  rows=None, synthetic=True):
    """data_dir의 영상으로 표본을 만든다. 영상 하나당 최대 repeats × 4종류.

    splits: 표본을 만들 split. 나머지 split의 영상은 읽지 않는다 (시범으로 쓰는 train은 늘 읽음).
    무엇을 고르든 남은 split의 표본은 전부 만들었을 때와 같다.
    include_raw: True면 최종 채택된 합성 동작(user_raw)과 같은 시범(ref_raw)의 재표본화 전 특징도 반환한다.
    real_pairs: True면 train 촬영자끼리의 원본 쌍을 합성 표본 뒤에 더한다 (splits에 train이 있을 때).
      kind는 REAL_KINDS, word_id는 시범의 단어이고 user_word가 더 있다. 정답을 모르는 요소는 라벨 키가 없다.
    tags: {단어: shape_group과 position_zone이 있는 dict}. real_pairs에 필요하다.
    rows: load_index()와 같은 모양의 행 목록. 주면 index.csv 대신 이 행과 split만 쓴다 (교차검증용).
    synthetic: False면 합성 표본을 만들지 않는다. 실제 쌍 개수만 빨리 확인할 때 쓴다.

    반환: (samples, report)
    samples: 표본 dict 목록
      user, ref: resample_sequence()의 결과 (hand_shape, hand_angle, position, position_valid, mask)
      hands: 판정할 손 (0 = 왼손, 1 = 오른손). 재표본화 전 원본의 active_hands()이고 시범도 같다
      shape_label, position_label: "correct" / "wrong"
      split, word_id, kind, user_signer, user_take, ref_signer, ref_take
    report:
      skipped: Counter {(word_id, kind): generate()가 ValueError를 내서 빠진 표본 수}
      shape_hidden: Counter {(word_id, kind): 시범과 함께 보이는 구간에 수형 오류가 드러나지 않아 빠진 표본 수}
      shape_not_farther: Counter {(word_id, kind): 수형 오류가 원본보다 시범에서 멀어지지 않아 빠진 표본 수}
      not_farther: Counter {(word_id, kind): 수위 오류가 원본보다 시범에서 멀어지지 않아 빠진 표본 수}
      no_ref: Counter {(word_id, split): 같은 단어를 한 다른 train 촬영자가 없어 빠진 사용자 영상 수}
      unfit_ref: Counter {(word_id, split): 다른 train 촬영자는 있지만 조건(쓸 수 있음, 판정할 손이 같음,
        겹치는 프레임이 충분함)에 맞는 시범이 없어 빠진 사용자 영상 수}
      real_unbalanced: real_pairs일 때만. Counter {(word_id, split): correct와 wrong 수를 맞출 수 없어 실제 쌍을
        만들지 않은 사용자 영상 수}
    """
    if repeats < 1:
        raise ValueError("repeats는 1 이상이어야 함")
    if not splits or not set(splits) <= set(SPLITS):
        raise ValueError(f"splits는 {', '.join(SPLITS)} 중에서 하나 이상이어야 함: {splits!r}")
    if real_pairs and tags is None:
        raise ValueError("실제 영상 쌍을 넣으려면 단어 태그가 필요함")
    rows = [r for r in (load_index(data_dir) if rows is None else rows) if r["split"] in splits or r["split"] == "train"]
    raws = {_key(r): _load_raw(data_dir, r) for r in rows}
    hands = {k: active_hands(raw) for k, raw in raws.items()}
    train = [_key(r) for r in rows if r["split"] == "train"]
    refs = {k: _model_input(raws[k]) for k in train if _usable_ref(raws[k])}

    samples, real = [], []
    report = {name: Counter() for name in ("skipped", "shape_hidden", "shape_not_farther", "not_farther",
                                           "no_ref", "unfit_ref")}
    if real_pairs:
        report["real_unbalanced"] = Counter()
    for row in rows:
        if row["split"] not in splits:
            continue
        key = _key(row)
        word, signer, take = key
        others = [k for k in train if k[0] == word and k[1] != signer]
        if not others:
            report["no_ref"][word, row["split"]] += 1
            continue
        original = _model_input(raws[key])
        choices = [k for k in others if k in refs and hands[k] == hands[key]
                   and _enough_overlap(original, refs[k], hands[key])]
        if not choices:
            report["unfit_ref"][word, row["split"]] += 1
            continue
        for i in range(repeats if synthetic else 0):
            ref_key = choices[_rng(seed, *key, i, "ref").integers(len(choices))]
            for kind in KINDS:
                try:
                    user, user_raw, meta, reason = _synthesize(
                        raws[key], original, refs[ref_key], kind, _rng(seed, *key, i, kind)
                    )
                except ValueError:
                    report["skipped"][word, kind] += 1
                    continue
                if reason is not None:
                    report[reason][word, kind] += 1
                    continue
                sample = {
                    "user": user,
                    "ref": {k: v.copy() for k, v in refs[ref_key].items()},  # 표본끼리 배열을 나눠 쓰지 않게
                    "hands": list(hands[key]),
                    "shape_label": meta["shape_label"], "position_label": meta["position_label"],
                    "split": row["split"], "word_id": word, "kind": kind,
                    "user_signer": signer, "user_take": take,
                    "ref_signer": ref_key[1], "ref_take": ref_key[2],
                }
                if include_raw:
                    sample["user_raw"] = user_raw
                    sample["ref_raw"] = {k: v.copy() for k, v in raws[ref_key].items()}
                samples.append(sample)
        if not real_pairs or row["split"] != "train":
            continue
        others = [k for k in refs if k[0] != word and k[1] != signer and hands[k] == hands[key]
                  and _enough_overlap(original, refs[k], hands[key])]
        picked = _pick_real(word, choices, others, tags, _rng(seed, *key, "real"))
        if not picked:
            report["real_unbalanced"][word, row["split"]] += 1
        for ref_key, labels in picked:
            sample = {
                "user": {k: v.copy() for k, v in original.items()},
                "ref": {k: v.copy() for k, v in refs[ref_key].items()},
                "hands": list(hands[key]),
                **{f"{e}_label": label for e, label in labels.items()},
                "split": row["split"], "word_id": ref_key[0], "user_word": word,
                "kind": REAL_KINDS[ref_key[0] != word],
                "user_signer": signer, "user_take": take,
                "ref_signer": ref_key[1], "ref_take": ref_key[2],
            }
            if include_raw:
                sample["user_raw"], sample["ref_raw"] = ({k: v.copy() for k, v in raws[i].items()}
                                                         for i in (key, ref_key))
            real.append(sample)
    return samples + real, report


def real_pair_counts(samples):
    """표본에 들어 있는 실제 쌍의 {"same": 같은 단어 쌍 수, "other": 다른 단어 쌍 수, "words": 사용자 영상의 단어 수}."""
    kinds = Counter(s["kind"] for s in samples)
    return {"same": kinds["real_same"], "other": kinds["real_other"],
            "words": len({s["user_word"] for s in samples if s["kind"] in REAL_KINDS})}


def format_real_pairs(counts):
    return f"같은 단어 {counts['same']}쌍, 다른 단어 {counts['other']}쌍, 실제 쌍이 들어간 단어 {counts['words']}개"


def format_report(samples, report, splits=SPLITS):
    """표본 수와 빠진 수 요약 (개수만, 좌표 없음). splits: build_dataset()에 준 것과 같게."""
    made = Counter((s["split"], s["kind"]) for s in samples)
    lines = [f"표본 {len(samples)}개"]
    for split in splits:
        lines.append(f"  {split}: " + ", ".join(f"{k} {made[split, k]}" for k in KINDS))
    if "real_unbalanced" in report:
        lines.append("실제 영상 쌍 (train): " + format_real_pairs(real_pair_counts(samples)))
        lines.append(f"correct와 wrong 수를 맞출 수 없어 실제 쌍에서 빠진 영상 {sum(report['real_unbalanced'].values())}개")
    for name, title in (("skipped", "합성하지 못해 빠진 표본"),
                        ("shape_hidden", "수형 오류가 시범과 함께 보이는 구간에 드러나지 않아 빠진 표본"),
                        ("shape_not_farther", "수형 오류가 시범에서 멀어지지 않아 빠진 표본"),
                        ("not_farther", "수위 오류가 시범에서 멀어지지 않아 빠진 표본")):
        lost = report[name]
        lines.append(f"{title} {sum(lost.values())}개")
        for word in sorted({w for w, _ in lost}):
            lines.append(f"  {word}: " + ", ".join(f"{k} {lost[word, k]}" for k in KINDS if lost[word, k]))
    for name, title in (("no_ref", "다른 train 촬영자가 없어 빠진 영상"),
                        ("unfit_ref", "다른 train 촬영자는 있지만 맞는 시범이 없어 빠진 영상")):
        lost = report[name]
        lines.append(f"{title} {sum(lost.values())}개")
        lines += [f"  {word} ({split}): {n}" for (word, split), n in sorted(lost.items())]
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
