"""기준선 A와 모델 B를 같은 합성·원본 영상 쌍으로 평가한다.

python ml/eval/compare.py --seeds 0 1 2
python ml/eval/compare.py --cv     # 촬영자 교차검증으로 A, 기존 B, 실제 쌍을 더한 B 비교 (test 촬영자는 읽지 않음)
python ml/eval/compare.py --final  # 설정을 확정한 뒤에만 test 추가
"""
import argparse
import sys
from collections import Counter
from pathlib import Path
from statistics import mean

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.metrics import compute_metrics
from judge import fit
from judge.baseline_a import active_hands
from model_b import dataset, train
from synthesis.generate import KINDS

MODES = ("diff", "user_only")
SEEDS = (0, 1, 2)

CV_FOLDS = 5
CV_WORD_SEED = 0  # 단어 묶음을 나누는 시드. --seeds와 상관없이 고정
CV_WORD_TRIES = 1000
# 이름: (입력 방식, 학습에 실제 영상 쌍을 넣는지)
CV_MODELS = {"diff": ("diff", False), "diff+real": ("diff", True), "user_only+real": ("user_only", True)}
CV_SOURCES = {"synthetic": "합성", "real": "실제"}
CV_WORDS = {"seen": "학습한 단어", "unseen": "안 쓴 단어"}


def recordings(data_dir, split):
    """분할을 확인한 뒤 지정한 촬영자의 원본만 읽는다."""
    return _load_videos(data_dir, [r for r in dataset.load_index(data_dir) if r["split"] == split])


def _load_videos(data_dir, rows):
    videos = []
    for row in rows:
        raw = dataset._load_raw(data_dir, row)
        videos.append({"word": row["word_id"], "signer": row["signer_id"], "take": row["take"],
                       "raw": raw, "hands": active_hands(raw), "input": dataset._model_input(raw)})
    return videos


def real_pairs(users, references, tags):
    """같은 단어는 두 요소 모두 정상. 다른 단어에서는 차이가 확인된 요소만 평가한다."""
    refs = [r for r in references if dataset._usable_ref(r["raw"])]
    for u in users:
        for r in refs:
            hands = u["hands"]
            if hands != r["hands"] or not dataset._enough_overlap(u["input"], r["input"], hands):
                continue
            a, b = u["word"], r["word"]
            labels = dataset.real_labels(tags, a, b)
            if not labels:
                continue
            yield {"user": u["input"], "ref": r["input"], "hands": hands,
                   "user_raw": u["raw"], "ref_raw": r["raw"],
                   "user_signer": u["signer"], "ref_signer": r["signer"],
                   "user_take": u["take"], "ref_take": r["take"],
                   "word_id": b, "user_word": a,
                   **{f"{e}_label": label for e, label in labels.items()}}


def measurable_pairs(samples):
    """거리 측정에 실패한 쌍은 두 모델의 공통 평가 목록에서 한 번만 제외한다."""
    kept, skipped = [], Counter()
    for s in samples:
        user = {"word": s.get("user_word", s["word_id"]), "signer": s["user_signer"], "raw": s["user_raw"]}
        ref = {"word": s["word_id"], "signer": s["ref_signer"], "raw": s["ref_raw"]}
        pair = fit.compare(user, ref)
        if pair["distance"] is None:
            skipped[pair["reason"]] += 1
        else:
            kept.append({**s, "distance": pair["distance"]})
    return kept, skipped


def evaluate(samples, thresholds, models, *, synthetic):
    """한 번 얻은 판정을 전체와 종류별 집계에 같이 사용한다."""
    predictions = {}
    for name, hold in (("A", False), ("A_service", True)):
        rows = [fit.verdicts(s["distance"], thresholds, hold_uncertain=hold) for s in samples]
        predictions[name] = {e: [row[e] for row in rows] for e in train.ELEMENTS}
    for mode, model in models.items():
        pred = {e: [] for e in train.ELEMENTS}
        # 실제 영상의 모든 단어 조합을 한꺼번에 텐서로 만들지 않는다.
        for start in range(0, len(samples), 256):
            batch = train.predict(model, samples[start:start + 256], mode)
            for e in train.ELEMENTS:
                pred[e].extend(batch[e])
        predictions[mode] = pred

    results = {}
    kinds = ("all", *KINDS) if synthetic else ("all",)
    for kind in kinds:
        for e in train.ELEMENTS:
            key = f"{e}_label"
            indices = [i for i, s in enumerate(samples) if key in s and (kind == "all" or s["kind"] == kind)]
            truth = [samples[i][key] for i in indices]
            for name, pred in predictions.items():
                results[kind, e, name] = compute_metrics(truth, [pred[e][i] for i in indices])
    return results


def run(data_dir, tags, seeds=SEEDS, final=False, **fit_options):
    """임계값과 원본 쌍은 시드에 무관하다. test는 모든 학습과 val 평가가 끝난 뒤에만 연다."""
    references = recordings(data_dir, "train")
    calibration = fit.same_word_pairs(references)
    thresholds = fit.fit(calibration)
    runs = [{"seed": seed, "models": {}, "training": {}} for seed in seeds]
    if not runs:
        raise ValueError("시드가 하나 이상 필요함")
    for split in (("val", "test") if final else ("val",)):
        users = recordings(data_dir, split)
        if not users:
            raise ValueError(f"{split} 영상이 없음")
        real, real_skips = measurable_pairs(real_pairs(users, references, tags))
        splits = ("train", "val") if split == "val" else ("test",)
        for run in runs:
            seed = run["seed"]
            samples, _ = dataset.build_dataset(data_dir, seed=seed, splits=splits, include_raw=True)
            target = [s for s in samples if s["split"] == split]
            if split == "val":
                training = [s for s in samples if s["split"] == "train"]
                run["stopping_count"] = len(target)  # A가 거리를 못 재는 표본도 들어간다
                for mode in MODES:
                    model, info = train.fit(training, target, mode, seed=seed, **fit_options)
                    run["models"][mode] = model
                    run["training"][mode] = info
            synthetic, synth_skips = measurable_pairs(target)
            for name, pairs, skipped in (("synthetic", synthetic, synth_skips), ("real", real, real_skips)):
                run[split, name] = {
                    "count": len(pairs), "skipped": skipped,
                    "metrics": evaluate(pairs, thresholds, run["models"], synthetic=name == "synthetic"),
                }
    return {"thresholds": thresholds, "calibration_skipped": sum(p["distance"] is None for p in calibration),
            "runs": runs}


def word_groups(words, tags):
    """단어를 CV_FOLDS묶음으로 나눈다. 묶음 크기, shape_group별 수, position_zone별 수가 고르게.

    shape_group끼리 모아 차례로 나눠 주면 묶음마다 크기와 shape_group별 수가 최대 1개 차이다. 순서를 고정 시드로
    CV_WORD_TRIES번 섞어 보고 position_zone이 가장 고른 것을 쓴다 (같으면 먼저 나온 것).
    """
    words = sorted(set(words))
    if len(words) < CV_FOLDS:
        raise ValueError(f"교차검증에는 단어가 {CV_FOLDS}개 이상 필요함")
    shape, zone = ({w: tags.get(w, {}).get(name) or "" for w in words} for name in ("shape_group", "position_zone"))
    zones = sorted(set(zone.values()))
    rng = np.random.default_rng(CV_WORD_SEED)
    best = None
    for _ in range(CV_WORD_TRIES):
        rank = dict(zip(sorted(set(shape.values())), rng.permutation(len(set(shape.values())))))
        order = sorted((words[i] for i in rng.permutation(len(words))), key=lambda w: rank[shape[w]])
        groups = [order[i::CV_FOLDS] for i in range(CV_FOLDS)]
        uneven = sum(sum(zone[w] == z for w in g) ** 2 for g in groups for z in zones)
        if best is None or uneven < best[0]:
            best = uneven, groups
    return [sorted(g) for g in best[1]]


def cv_folds(rows, tags):
    """index.csv의 행 → fold 목록. split이 test인 촬영자의 행은 여기서 버리고, 나머지의 split은 메모리에서만 바꾼다.

    촬영자를 이름순으로 놓고 i번째 fold에서 i번째가 평가용, 그다음 사람(마지막이면 첫 사람)이 멈출 시점용,
    나머지 3명이 학습용. i번째 단어 묶음이 안 쓴 단어.
    fit_rows: 학습(train)과 멈출 시점(val)용. 평가용 촬영자와 안 쓴 단어의 행이 아예 없다. A 임계값도 이 행으로 정한다
    eval_rows: 시범이 될 학습 촬영자(train)와 평가용 촬영자(test)의 모든 단어
    """
    rows = [r for r in rows if r["split"] != "test"]
    signers = sorted({r["signer_id"] for r in rows})
    if len(signers) != CV_FOLDS:
        raise ValueError(f"교차검증에는 test가 아닌 촬영자가 {CV_FOLDS}명이어야 함 (지금 {len(signers)}명)")
    folds = []
    for i, unseen in enumerate(word_groups([r["word_id"] for r in rows], tags)):
        held_out, stop = signers[i], signers[(i + 1) % CV_FOLDS]
        training = [s for s in signers if s not in (held_out, stop)]
        fit_split = {**dict.fromkeys(training, "train"), stop: "val"}
        eval_split = {**dict.fromkeys(training, "train"), held_out: "test"}
        folds.append({
            "signer": held_out, "stop": stop, "train": training, "unseen": unseen,
            "fit_rows": [{**r, "split": fit_split[r["signer_id"]]} for r in rows
                         if r["signer_id"] in fit_split and r["word_id"] not in unseen],
            "eval_rows": [{**r, "split": eval_split[r["signer_id"]]} for r in rows if r["signer_id"] in eval_split],
        })
    return folds


def _cv_metrics(samples, thresholds, models, inputs):
    """{(요소, 모델 이름): 지표}. 모든 모델이 같은 samples를 판정한다. inputs: {입력 방식: samples의 입력 텐서}."""
    rows = [fit.verdicts(s["distance"], thresholds, hold_uncertain=False) for s in samples]
    predictions = {"A": {e: [row[e] for row in rows] for e in train.ELEMENTS}}
    for name, model in models.items():
        predictions[name] = train.predict_inputs(model, inputs[CV_MODELS[name][0]])
    out = {}
    for e in train.ELEMENTS:
        known = [i for i, s in enumerate(samples) if f"{e}_label" in s]
        truth = [samples[i][f"{e}_label"] for i in known]
        for name, pred in predictions.items():
            out[e, name] = compute_metrics(truth, [pred[e][i] for i in known])
    return out


def _check_real_pairs(data_dir, folds, tags, seed):
    """실제 학습 쌍이 0개인 fold가 있으면 ValueError. 쌍이 있는지는 시드와 상관없어서 한 시드만 본다."""
    empty = []
    for number, fold in enumerate(folds, 1):
        samples, _ = dataset.build_dataset(data_dir, seed=seed, splits=("train",), rows=fold["fit_rows"],
                                           real_pairs=True, tags=tags, synthetic=False)
        if not samples:
            empty.append(f"fold {number}/{CV_FOLDS} (평가 {fold['signer']})")
    if empty:
        raise ValueError(f"실제 학습 쌍이 0개인 fold가 있음: {', '.join(empty)}. 단어 태그와 학습 촬영자의 영상을 확인")


def _trained_words(samples_by_seed):
    """모든 시드에서 합성 학습 표본이 하나라도 만들어진 단어."""
    return set.intersection(*({s["word_id"] for s in samples if s["split"] == "train" and s["kind"] in KINDS}
                              for samples in samples_by_seed.values()))


def _cv_inputs(samples):
    return {mode: train._inputs(samples, mode) for mode in {mode for mode, _ in CV_MODELS.values()}}


def run_cv(data_dir, tags, seeds=SEEDS, log=lambda text: None, **fit_options):
    """촬영자 교차검증. 임계값과 실제 쌍은 fold마다 한 번, 합성과 학습은 시드마다 한다.

    반환: fold 목록. 각 fold의 groups는 {(source, words): {"counts", "skipped", "metrics"}}이고
    metrics는 시드 순서로 [{(요소, 모델): 지표}].
    seen은 모든 시드에서 합성 학습 표본이 있는 단어, excluded는 안 쓴 단어가 아닌데 seen에서 빠진 단어로 평가하지 않는다.
    real_pairs는 시드 순서로 real_pair_counts().
    """
    if not seeds:
        raise ValueError("시드가 하나 이상 필요함")
    results = []
    folds = cv_folds(dataset.load_index(data_dir), tags)
    _check_real_pairs(data_dir, folds, tags, seeds[0])  # 오래 걸리는 학습을 시작하기 전에 모든 fold를 확인
    for number, fold in enumerate(folds, 1):
        head = f"fold {number}/{CV_FOLDS} 평가 {fold['signer']}"
        built = {seed: dataset.build_dataset(data_dir, seed=seed, splits=("train", "val"), rows=fold["fit_rows"],
                                             real_pairs=True, tags=tags)[0] for seed in seeds}
        word_sets = {"seen": _trained_words(built), "unseen": set(fold["unseen"])}
        excluded = {r["word_id"] for r in fold["fit_rows"] + fold["eval_rows"]} - set().union(*word_sets.values())
        calibration = fit.same_word_pairs(_load_videos(data_dir, fold["fit_rows"]))
        thresholds = fit.fit(calibration)
        videos = _load_videos(data_dir, fold["eval_rows"])
        users = [v for v in videos if v["signer"] == fold["signer"]]
        refs = [v for v in videos if v["signer"] in fold["train"]]
        real = {}
        for words in CV_WORDS:  # 학습한 단어와 안 쓴 단어가 섞인 쌍은 만들지 않는다
            u, r = ([v for v in side if v["word"] in word_sets[words]] for side in (users, refs))
            pairs, skipped = measurable_pairs(real_pairs(u, r, tags))
            real[words] = pairs, skipped, _cv_inputs(pairs) if pairs else None
        log(f"{head}: A 임계값과 실제 쌍 거리 계산 끝 "
            f"({', '.join(f'{CV_WORDS[w]} {len(p)}쌍' for w, (p, _, _) in real.items())})")

        groups, training_info = {}, []
        for seed in seeds:
            samples = built[seed]
            stopping = [s for s in samples if s["split"] == "val"]
            models = {}
            for name, (mode, use_real) in CV_MODELS.items():
                training = [s for s in samples if s["split"] == "train"
                            and (use_real or s["kind"] not in dataset.REAL_KINDS)]
                models[name], info = train.fit(training, stopping, mode, seed=seed, **fit_options)
                training_info.append({"seed": seed, "model": name, "count": len(training), **info})
            target, _ = dataset.build_dataset(data_dir, seed=seed, splits=("test",), rows=fold["eval_rows"],
                                              include_raw=True)
            for words in CV_WORDS:
                pairs, skipped = measurable_pairs(s for s in target if s["word_id"] in word_sets[words])
                synthetic = pairs, skipped, _cv_inputs(pairs) if pairs else None
                for source, (pairs, skipped, inputs) in (("synthetic", synthetic), ("real", real[words])):
                    group = groups.setdefault((source, words), {"counts": [], "skipped": [], "metrics": []})
                    group["counts"].append(len(pairs))
                    group["skipped"].append(sum(skipped.values()))
                    group["metrics"].append(_cv_metrics(pairs, thresholds, models if pairs else {}, inputs))
            log(f"{head}: seed={seed} 끝")
        results.append({**{k: fold[k] for k in ("signer", "stop", "train", "unseen")}, "thresholds": thresholds,
                        "seen": sorted(word_sets["seen"]), "excluded": sorted(excluded),
                        "real_pairs": [dataset.real_pair_counts(built[seed]) for seed in seeds],
                        "calibration_skipped": sum(p["distance"] is None for p in calibration),
                        "training": training_info, "groups": groups})
    return results


CV_METRICS = {
    "균형 정확도": train.balanced_accuracy,
    "검출률": lambda m: m["detection_rate"]["value"],
    "오경보율": lambda m: m["false_alarm_rate"]["value"],
}


def _mean(values):
    """정의된 값만의 평균. 하나도 없으면 None."""
    defined = [v for v in values if v is not None]
    return mean(defined) if defined else None


def cv_summary(results, source, words, element, model, metric):
    """→ (촬영자별 시드 평균 목록, 평균, 최저, 최고, 값이 있는 촬영자 수, 시드별 평균 목록).

    분모가 없어 정의되지 않은 값은 None이고 평균, 최저, 최고에서 뺀다.
    """
    table = [[CV_METRICS[metric](m[element, model]) if (element, model) in m else None
              for m in fold["groups"][source, words]["metrics"]] for fold in results]
    signers = [_mean(row) for row in table]
    defined = [v for v in signers if v is not None]
    return (signers, _mean(signers), min(defined, default=None), max(defined, default=None),
            len(defined), [_mean(column) for column in zip(*table)])


def print_cv_report(results, seeds):
    def cells(values):
        return "".join(f"{'-' if v is None else v if isinstance(v, str) else f'{v:.1%}':>10}" for v in values)

    print("촬영자 교차검증 (test 촬영자는 읽지 않음)")
    for fold in results:
        th = fold["thresholds"]
        print(f"평가 {fold['signer']}: 멈출 시점 {fold['stop']}, 학습·시범 {', '.join(fold['train'])}, "
              f"A 임계값 수형 {th['shape']:.6g} 수위 {th['position']:.6g} (거리 측정 불가 {fold['calibration_skipped']}쌍 제외)")
        print(f"  안 쓴 단어: {', '.join(fold['unseen'])}")
        print(f"  합성 학습 표본이 없는 시드가 있어 평가에서 뺀 단어: {', '.join(fold['excluded']) or '없음'}")
        for seed, counts in zip(seeds, fold["real_pairs"]):
            print(f"  seed={seed} 실제 학습 쌍: {dataset.format_real_pairs(counts)}")
        for info in fold["training"]:
            print(f"  seed={info['seed']} {info['model']} 학습 표본 {info['count']}개, {train.format_training(info)}")
    print("\n촬영자별 값은 시드 평균. -는 분모가 없어 계산하지 못한 지표.")
    print("mean, min, max는 값이 계산된 촬영자만 쓴 것이고, n은 그 촬영자 수/전체 촬영자 수.")
    print("diff: 합성만 학습, +real: 실제 영상 쌍을 더해 학습. 네 모델 모두 같은 쌍으로 평가함.")
    for words, words_name in CV_WORDS.items():
        for source, source_name in CV_SOURCES.items():
            groups = [fold["groups"][source, words] for fold in results]
            for e in train.ELEMENTS:
                print(f"\n[{words_name}, {source_name}] {train.ELEMENT_NAMES[e]}")
                print(f"  {'':<16}" + cells([*(f["signer"] for f in results), "mean", "min", "max", "n"]))
                first = [g["metrics"][0][e, "A"] for g in groups]
                print(f"  {'correct/wrong':<16}" + cells(
                    f"{m['false_alarm_rate']['denominator']}/{m['detection_rate']['denominator']}" for m in first)
                    + f"  (seed={seeds[0]} 쌍 수)")
                print(f"  {'A skipped':<16}" + cells(str(g["skipped"][0]) for g in groups)
                      + f"  (seed={seeds[0]} A가 거리를 못 재 모두에서 뺀 쌍)")
                for metric in CV_METRICS:
                    print(f"  {metric}")
                    for model in ("A", *CV_MODELS):
                        *values, count, by_seed = cv_summary(results, source, words, e, model, metric)
                        spread = ", ".join(f"{s}: {'-' if v is None else f'{v:.1%}'}" for s, v in zip(seeds, by_seed))
                        print(f"    {model:<14}" + cells([*values[0], *values[1:], f"{count}/{len(results)}"])
                              + f"  시드별 평균 {spread}")


def _ratio(r):
    value = "-" if r["value"] is None else f"{r['value']:.2%}"
    return f"{value} ({r['numerator']}/{r['denominator']})"


def _scores(m):
    det, alarm = m["detection_rate"], m["false_alarm_rate"]
    ba = train.balanced_accuracy(m)
    # 균형 정확도는 두 클래스의 정답률을 동일 비중으로 평균한다.
    tn = alarm["denominator"] - alarm["numerator"]
    balanced = "-" if ba is None else (
        f"{ba:.2%} (({tn}/{alarm['denominator']} + {det['numerator']}/{det['denominator']}) / 2)"
    )
    return f"검출률 {_ratio(det)}, 오경보율 {_ratio(alarm)}, 균형 정확도 {balanced}, 보류율 {_ratio(m['hold_rate'])}"


def _averages(metrics):
    def avg(values):
        defined = [v for v in values if v is not None]
        return f"{mean(defined):.2%} ({len(defined)}/{len(metrics)} 시드)" if defined else "-"

    return ", ".join(f"{name} {avg(values)}" for name, values in (
        ("검출률", [m["detection_rate"]["value"] for m in metrics]),
        ("오경보율", [m["false_alarm_rate"]["value"] for m in metrics]),
        ("균형 정확도", [train.balanced_accuracy(m) for m in metrics]),
        ("보류율", [m["hold_rate"]["value"] for m in metrics]),
    ))


def print_report(result):
    th = result["thresholds"]
    print(f"A train 임계값 수형 {th['shape']:.6g}, 수위 {th['position']:.6g} "
          f"(거리 측정 불가 {result['calibration_skipped']}쌍 제외)")
    print("A는 이진 판정, A_service는 애매한 경우 보류. -는 분모가 없는 지표.")
    runs = result["runs"]
    for run in runs:
        print(f"seed={run['seed']} 멈출 시점 선택에 쓴 합성 val 표본 {run['stopping_count']}개")
        for mode, info in run["training"].items():
            print(f"seed={run['seed']} {mode} {train.format_training(info)}")
    for split in ("val", "test"):
        for source in ("synthetic", "real"):
            if (split, source) not in runs[0]:
                continue
            groups = [r[split, source] for r in runs]
            print(f"\n[{split}] {source}")
            for run, group in zip(runs, groups):
                skipped = group["skipped"]
                reasons = ", ".join(f"{reason} {n}" for reason, n in sorted(skipped.items()))
                print(f"seed={run['seed']} 비교 {group['count']}쌍, A 거리 측정 불가 {sum(skipped.values())}쌍 제외"
                      + (f" ({reasons})" if reasons else ""))
            for key in groups[0]["metrics"]:
                kind, element, model = key
                print(f"  {kind} {train.ELEMENT_NAMES[element]} {model}")
                metrics = [g["metrics"][key] for g in groups]
                for run, m in zip(runs, metrics):
                    print(f"    seed={run['seed']} {_scores(m)}")
                print(f"    평균 {_averages(metrics)}")


def main(argv=None):
    ap = argparse.ArgumentParser(description="동일한 합성·실제 영상 쌍으로 A와 B 비교")
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--words", default="server/app/words.json")
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--cv", action="store_true", help="test가 아닌 촬영자 5명의 교차검증 (index.csv는 고치지 않음)")
    mode.add_argument("--final", action="store_true", help="val 평가 후 test 결과 추가")
    args = ap.parse_args(argv)
    try:
        if args.cv:
            print_cv_report(run_cv(args.data, fit.load_tags(args.words), args.seeds,
                                   log=lambda text: print(text, file=sys.stderr, flush=True)), args.seeds)
            return
        print_report(run(args.data, fit.load_tags(args.words), args.seeds, args.final))
    except ValueError as exc:
        ap.error(str(exc))


if __name__ == "__main__":
    main()
