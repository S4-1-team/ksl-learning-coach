"""기준선 A와 모델 B를 같은 합성·원본 영상 쌍으로 평가한다.

python ml/eval/compare.py --seeds 0 1 2
python ml/eval/compare.py --final  # 설정을 확정한 뒤에만 test 추가
"""
import argparse
import sys
from collections import Counter
from pathlib import Path
from statistics import mean

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.metrics import compute_metrics
from judge import fit
from judge.baseline_a import active_hands
from model_b import dataset, train
from synthesis.generate import KINDS

MODES = ("diff", "user_only")
SEEDS = (0, 1, 2)


def recordings(data_dir, split):
    """분할을 확인한 뒤 지정한 촬영자의 원본만 읽는다."""
    videos = []
    for row in dataset.load_index(data_dir):
        if row["split"] != split:
            continue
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
            if a == b:
                labels = {e: "correct" for e in train.ELEMENTS}
            else:
                labels = {e: "wrong" for e in train.ELEMENTS
                          if a in tags and b in tags and fit.differs(tags, a, b, e)}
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
    ap.add_argument("--final", action="store_true", help="val 평가 후 test 결과 추가")
    args = ap.parse_args(argv)
    try:
        print_report(run(args.data, fit.load_tags(args.words), args.seeds, args.final))
    except ValueError as exc:
        ap.error(str(exc))


if __name__ == "__main__":
    main()
