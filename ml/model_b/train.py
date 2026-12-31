"""모델 B 학습·평가.

- 학습은 train으로만, 멈출 시점과 입력 방식(pair / diff) 선택은 val로만 한다
- test는 --final을 줄 때만 읽고 합성한다. val로 고른 입력 방식 하나로만 평가한다. 결과를 보고 설정을 바꾸면 test가
  선택에 쓰인 것이므로 --final은 마지막에 한 번만 쓴다
- user_only, ref_only, mask_only는 합성 흔적 확인용이라 고르지 않는다. ref_only와 mask_only는 균형 정확도가
  0.5 근처(찍는 수준)여야 정상이고, user_only는 pair·diff와 나란히 놓고 차이를 본다 (차이가 작으면 시범과
  비교하지 않고 사용자 동작에 남은 합성 흔적으로 맞히는 것일 수 있음)
- 균형 정확도 = (맞은 동작을 맞다고 한 비율 + 틀린 동작을 틀리다고 한 비율) / 2.
  합성하지 못해 빠진 표본 때문에 라벨 수가 달라도 찍으면 0.5다

준비: pip install -r ml/requirements-train.txt
실행 (프로젝트 맨 위 폴더에서):
    python ml/model_b/train.py --data data/processed --seed 0
    python ml/model_b/train.py --inputs diff --by-word
    python ml/model_b/train.py --final --save model_b.pt
    python ml/model_b/train.py --real-pairs    # 학습에 실제 영상 쌍 추가 (val은 합성 그대로)
모델 파일(.pt)은 저장소에 올리지 않는다 (.gitignore로 막혀 있음).
"""
import argparse
import copy
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

if __package__ in (None, ""):  # python ml/model_b/train.py 로 실행할 때
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.metrics import compute_metrics, grouped_metrics  # noqa: E402
from eval.split import SPLITS  # noqa: E402
from judge.fit import load_tags  # noqa: E402
from model_b.dataset import build_dataset, format_report, real_pair_counts  # noqa: E402
from model_b.inputs import COMPARE_INPUTS, INPUTS, make_input  # noqa: E402
from model_b.model import ModelB  # noqa: E402

ELEMENTS = ("shape", "position")  # 모델 출력 순서
ELEMENT_NAMES = {"shape": "수형", "position": "수위"}

# 잠정값
# 모든 입력 방식에 똑같이 쓴다
MAX_EPOCHS = 1000
PATIENCE = 50  # val 손실이 이만큼 연속으로 나아지지 않으면 멈춤
BATCH = 32
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4


def _labels(samples, element):
    return [s[f"{element}_label"] for s in samples]


def _inputs(samples, mode):
    return torch.from_numpy(np.stack([make_input(s, mode) for s in samples]))


def _targets(samples):
    """(표본, 2): 열은 ELEMENTS 순서, 틀림이 1. 정답을 모르는 요소(라벨 키 없음)는 NaN."""
    return torch.tensor([[float(s[f"{e}_label"] == "wrong") if f"{e}_label" in s else float("nan")
                          for e in ELEMENTS] for s in samples])


def _make_loss(y):
    """학습 정답 y로 pos_weight를 정한 손실 함수. 정답을 모르는(NaN) 요소는 pos_weight와 손실에서 뺀다."""
    wrong = (y == 1).sum(dim=0)
    pos_weight = (y == 0).sum(dim=0) / wrong  # 라벨 수가 달라도 한쪽으로 쏠리지 않게
    mean_loss = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    each_loss = nn.BCEWithLogitsLoss(pos_weight=pos_weight, reduction="none")

    def loss(logits, target):
        known = ~target.isnan()
        if known.all():
            return mean_loss(logits, target)
        return (each_loss(logits, target.nan_to_num()) * known).sum() / known.sum().clamp(min=1)

    return loss


def _check_labels(samples, name):
    for e in ELEMENTS:
        if {s[f"{e}_label"] for s in samples if f"{e}_label" in s} != {"correct", "wrong"}:
            raise ValueError(f"{name} 표본에 {ELEMENT_NAMES[e]}의 correct와 wrong이 모두 있어야 함")


def fit(train, val, mode, seed=0, max_epochs=None, patience=PATIENCE):
    """train으로 학습하고 val 손실이 가장 낮은 시점의 모델을 돌려준다. → (모델, info)

    info: {"epoch": 고른 시점, "val_loss": 그때 손실, "stopped": 멈춘 에폭, "hit_max": 최대 에폭까지 갔는지}
    """
    max_epochs = max_epochs or MAX_EPOCHS
    _check_labels(train, "train")
    _check_labels(val, "val")
    torch.set_num_threads(1)  # 스레드 수에 따라 결과가 달라지지 않게 (작은 모델이라 충분히 빠름)
    torch.manual_seed(seed)
    x, y = _inputs(train, mode), _targets(train)
    vx, vy = _inputs(val, mode), _targets(val)
    loss_fn = _make_loss(y)
    model = ModelB(x.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    best = {"epoch": 0, "val_loss": float("inf")}
    state, hit_max = None, True
    for epoch in range(1, max_epochs + 1):
        model.train()
        for idx in torch.randperm(len(x)).split(BATCH):
            opt.zero_grad()
            loss_fn(model(x[idx]), y[idx]).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(vx), vy).item()
        if val_loss < best["val_loss"]:
            best = {"epoch": epoch, "val_loss": val_loss}
            state = copy.deepcopy(model.state_dict())
        elif epoch - best["epoch"] >= patience:
            hit_max = False
            break
    if state is None:
        raise RuntimeError("val 손실을 계산할 수 없음 (NaN)")
    model.load_state_dict(state)
    return model, {**best, "stopped": epoch, "hit_max": hit_max}


def predict(model, samples, mode):
    """표본마다 요소별 판정 {"shape": ["correct"/"wrong", ...], "position": [...]}. 정답 라벨은 읽지 않는다."""
    return predict_inputs(model, _inputs(samples, mode))


def predict_inputs(model, x):
    """이미 만든 입력 텐서로 predict()와 같은 판정. 같은 표본을 여러 모델로 판정할 때 입력을 한 번만 만든다."""
    model.eval()
    with torch.no_grad():
        wrong = (model(x) > 0).numpy()
    return {e: ["wrong" if w else "correct" for w in wrong[:, i]] for i, e in enumerate(ELEMENTS)}


def evaluate(model, samples, mode):
    """요소별 {"all": 전체 지표, "by_word": {단어: 지표}} (eval/metrics.py)."""
    pred = predict(model, samples, mode)
    words = [s["word_id"] for s in samples]
    return {e: {"all": compute_metrics(_labels(samples, e), pred[e]),
                "by_word": grouped_metrics(_labels(samples, e), pred[e], words)} for e in ELEMENTS}


def balanced_accuracy(metrics):
    """한 요소의 지표 → 균형 정확도. correct나 wrong 표본이 없으면 None."""
    false_alarm, detection = metrics["false_alarm_rate"]["value"], metrics["detection_rate"]["value"]
    if false_alarm is None or detection is None:
        return None
    return (1 - false_alarm + detection) / 2


def run(samples, inputs=INPUTS, seed=0, final=False, **fit_options):
    """입력 방식마다 학습하고 val로 하나를 고른다.

    반환: {"results": {입력 방식: {"model", fit()의 info, "val"}}, "chosen": 고른 방식 또는 None, "test"}
    고르는 기준은 val의 수형·수위 균형 정확도 평균, 같으면 val 손실이 작은 쪽. final이 아니면 test는 None.
    """
    candidates = [m for m in inputs if m in COMPARE_INPUTS]
    if final and not candidates:
        raise ValueError("최종 평가에는 pair나 diff가 있어야 함")
    train, val = ([s for s in samples if s["split"] == name] for name in ("train", "val"))
    results = {}
    for mode in inputs:
        model, info = fit(train, val, mode, seed, **fit_options)
        results[mode] = {"model": model, **info, "val": evaluate(model, val, mode)}

    def rank(mode):
        r = results[mode]
        return np.mean([balanced_accuracy(r["val"][e]["all"]) for e in ELEMENTS]), -r["val_loss"]

    chosen = max(candidates, key=rank) if candidates else None
    test = None
    if final:
        held_out = [s for s in samples if s["split"] == "test"]
        if not held_out:
            raise ValueError("test 표본이 없음")
        test = evaluate(results[chosen]["model"], held_out, chosen)
    return {"results": results, "chosen": chosen, "test": test}


def _ratio(r):
    return "-" if r["value"] is None else f"{r['value']:.2f} ({r['numerator']}/{r['denominator']})"


def _line(metrics):
    b = balanced_accuracy(metrics)
    return (f"균형 정확도 {'-' if b is None else f'{b:.2f}'}, 정확도 {_ratio(metrics['accuracy'])}, "
            f"오경보 {_ratio(metrics['false_alarm_rate'])}, 검출 {_ratio(metrics['detection_rate'])}")


def format_evaluation(evaluation, by_word=False):
    lines = []
    for e in ELEMENTS:
        lines.append(f"  {ELEMENT_NAMES[e]}: {_line(evaluation[e]['all'])}")
        if by_word:
            lines += [f"    {word}: {_line(m)}" for word, m in sorted(evaluation[e]["by_word"].items())]
    return "\n".join(lines)


NOTES = {"user_only": " (확인용: 아래 비교 참고)", "ref_only": " (확인용: 균형 정확도 0.5 근처가 정상)",
         "mask_only": " (확인용: 균형 정확도 0.5 근처가 정상)"}


def format_training(info):
    end = "최대 에폭까지 감, 더 배울 수 있음" if info["hit_max"] else "나아지지 않아 멈춤"
    return f"{info['stopped']}번째 에폭에서 끝남 ({end}), 고른 시점 {info['epoch']}번째, 손실 {info['val_loss']:.3f}"


def format_comparison(results):
    """val 균형 정확도를 pair·diff와 user_only로 나란히, 차이(비교 입력 - user_only)와 함께. 둘 다 없으면 None."""
    modes = [m for m in COMPARE_INPUTS if m in results]
    if not modes or "user_only" not in results:
        return None
    lines = []
    for e in ELEMENTS:
        score = {m: balanced_accuracy(results[m]["val"][e]["all"]) for m in (*modes, "user_only")}
        lines.append(f"  {ELEMENT_NAMES[e]}: " + ", ".join(f"{m} {v:.2f}" for m, v in score.items()) + " | 차이 "
                     + ", ".join(f"{m} {score[m] - score['user_only']:+.2f}" for m in modes))
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description="모델 B(1D-CNN) 학습")
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--inputs", nargs="+", choices=INPUTS, default=list(INPUTS), help="학습할 입력 방식 (기본: 모두)")
    ap.add_argument("--seed", type=int, default=0, help="표본 합성과 학습에 같이 쓰는 시드")
    ap.add_argument("--repeats", type=int, default=1, help="영상·종류마다 만들 표본 수")
    ap.add_argument("--real-pairs", action="store_true", help="train 촬영자끼리의 원본 쌍을 학습에 추가")
    ap.add_argument("--words", default="server/app/words.json", help="--real-pairs에 쓸 단어 태그")
    ap.add_argument("--by-word", action="store_true", help="단어별 지표도 출력")
    ap.add_argument("--final", action="store_true", help="val로 고른 방식을 test로 평가 (마지막에 한 번만)")
    ap.add_argument("--save", type=Path, help="고른 모델을 저장할 .pt 파일 (저장소에 올리지 않음)")
    a = ap.parse_args(argv)
    if a.save and a.save.suffix != ".pt":
        ap.error("--save는 .pt 파일이어야 함 (.gitignore로 막아 둔 확장자)")
    if (a.save or a.final) and not set(a.inputs) & set(COMPARE_INPUTS):
        ap.error("--save와 --final에는 --inputs에 pair나 diff가 있어야 함")

    splits = SPLITS if a.final else ("train", "val")
    samples, report = build_dataset(a.data, a.seed, a.repeats, splits, real_pairs=a.real_pairs,
                                    tags=load_tags(a.words) if a.real_pairs else None)
    print(format_report(samples, report, splits))
    if a.real_pairs and not real_pair_counts(samples)["same"]:
        ap.error("--real-pairs를 켰지만 학습에 넣을 실제 영상 쌍이 0개임 (단어 태그와 train 촬영자의 영상을 확인)")
    out = run(samples, a.inputs, a.seed, a.final)
    for mode, r in out["results"].items():
        print(f"\n[val] {mode}{NOTES.get(mode, '')}\n  {format_training(r)}")
        print(format_evaluation(r["val"], a.by_word))
    comparison = format_comparison(out["results"])
    if comparison:
        print(f"\n[val] user_only와 비교 (균형 정확도)\n{comparison}")
    if out["chosen"]:
        print(f"\nval로 고른 입력 방식: {out['chosen']}")
    if out["test"]:
        print(f"\n[test] {out['chosen']}")
        print(format_evaluation(out["test"], a.by_word))
    if a.save:
        a.save.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"input": out["chosen"], "seed": a.seed, "elements": ELEMENTS,
                    "state_dict": out["results"][out["chosen"]]["model"].state_dict()}, a.save)
        print(f"\n모델 저장: {a.save}")


if __name__ == "__main__":
    main()
