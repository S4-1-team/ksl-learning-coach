"""모델 B 학습 테스트 (가짜 키포인트). PyTorch가 없으면 이 파일만 건너뛴다."""
import csv
import shutil

import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="ml/requirements-train.txt를 설치해야 돌아감")

from judge.aihub import save_npz  # noqa: E402
from judge.preprocess import preprocess_sequence  # noqa: E402
from model_b import train as train_module  # noqa: E402
from model_b.dataset import build_dataset  # noqa: E402
from model_b.inputs import INPUTS, make_input  # noqa: E402
from model_b.model import ModelB  # noqa: E402
from model_b.train import (ELEMENTS, balanced_accuracy, evaluate, fit, format_comparison, format_training,  # noqa: E402
                           main, predict, run)
from synth import H, W, make_sign  # noqa: E402

SIGNERS = {"s01": "train", "s02": "train", "s03": "val", "s04": "test"}


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory):
    root = tmp_path_factory.mktemp("processed")
    rows = []
    for w, word in enumerate(("w01", "w02")):
        for i, (signer, split) in enumerate(SIGNERS.items()):
            frames = make_sign(n=30 + i, path=lambda t: (0.45 - 0.05 * t + 0.01 * i, 0.45 - 0.1 * (w + 1) * t))
            save_npz(root / word / f"{signer}_1.npz", preprocess_sequence(frames, W, H))
            rows.append([word, signer, 1, len(frames), split])
    with open(root / "index.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["word_id", "signer_id", "take", "n_frames", "split"], *rows])
    return root


@pytest.fixture(scope="module")
def samples(data_dir):
    return build_dataset(data_dir, seed=0, repeats=2)[0]


def of(samples, split):
    return [s for s in samples if s["split"] == split]


def states(out):
    return {m: r["model"].state_dict() for m, r in out["results"].items()}


def assert_same_models(a, b):
    assert a.keys() == b.keys()
    for mode in a:
        for name in a[mode]:
            assert torch.equal(a[mode][name], b[mode][name]), (mode, name)


@pytest.mark.parametrize("mode", ["pair", "diff"])
def test_can_memorize_small_data(samples, mode):
    small = list({(s["word_id"], s["user_signer"], s["kind"]): s for s in of(samples, "train")}.values())
    assert len(small) == 16
    # pair는 사용자와 시범을 비교하는 것까지 배워야 해서 diff보다 오래 걸린다
    model, _ = fit(small, small, mode, seed=0, max_epochs=1000, patience=1000)
    result = evaluate(model, small, mode)
    for e in ELEMENTS:
        assert result[e]["all"]["accuracy"]["value"] == 1.0
        assert set(result[e]["by_word"]) == {"w01", "w02"}


def test_output_columns_are_shape_then_position(samples):
    # 학습과 예측이 함께 뒤집히면 지표로는 드러나지 않으므로, 모델 출력의 열을 라벨과 직접 비교한다
    small = of(samples, "train")
    model, _ = fit(small, small, "diff", seed=0, max_epochs=300, patience=300)
    with torch.no_grad():
        logits = model(torch.from_numpy(np.stack([make_input(s, "diff") for s in small]))).numpy()
    assert ((logits[:, 0] > 0) == [s["shape_label"] == "wrong" for s in small]).all()
    assert ((logits[:, 1] > 0) == [s["position_label"] == "wrong" for s in small]).all()
    assert ELEMENTS == ("shape", "position")


@pytest.mark.parametrize("mode", INPUTS)
def test_predict_does_not_need_labels(samples, mode):
    val = of(samples, "val")
    model = ModelB(make_input(val[0], mode).shape[0])
    bare = [{k: s[k] for k in ("user", "ref", "hands")} for s in val]
    pred = predict(model, bare, mode)
    assert pred == predict(model, val, mode) and all(len(pred[e]) == len(val) for e in ELEMENTS)


def test_by_word_metrics_belong_to_the_right_word(samples, monkeypatch):
    val = of(samples, "val")

    def only_w01_wrong(model, items, mode):  # w01은 모두 틀리게, w02는 모두 맞게 판정
        flip = {"correct": "wrong", "wrong": "correct"}
        return {e: [flip[s[f"{e}_label"]] if s["word_id"] == "w01" else s[f"{e}_label"] for s in items]
                for e in ELEMENTS}

    monkeypatch.setattr(train_module, "predict", only_w01_wrong)
    for r in evaluate(None, val, "pair").values():
        assert {w: m["accuracy"]["value"] for w, m in r["by_word"].items()} == {"w01": 0.0, "w02": 1.0}
        assert r["all"]["accuracy"]["value"] == 0.5


@pytest.mark.parametrize("mode", ["ref_only", "mask_only"])
def test_controls_cannot_even_memorize(samples, mode):
    # 네 종류가 같은 시범·같은 마스크를 쓰므로, 학습한 표본에서도 정확히 찍는 수준이어야 한다
    small = of(samples, "train")
    model, _ = fit(small, small, mode, seed=0, max_epochs=60, patience=60)
    for e, r in evaluate(model, small, mode).items():
        assert balanced_accuracy(r["all"]) == pytest.approx(0.5), e


def test_same_seed_same_result(samples):
    a = run(samples, seed=3, final=True, max_epochs=5)
    torch.rand(10)  # 그 사이에 난수를 써도 영향이 없어야 한다
    b = run(samples, inputs=INPUTS[::-1], seed=3, final=True, max_epochs=5)  # 학습 순서도 상관없다
    assert_same_models(states(a), states(b))
    assert (a["chosen"], a["test"]) == (b["chosen"], b["test"])
    assert all(a["results"][m]["val"] == b["results"][m]["val"] for m in INPUTS)
    other = run(samples, inputs=("pair",), seed=4, max_epochs=5)
    assert not torch.equal(states(a)["pair"]["head.1.weight"], states(other)["pair"]["head.1.weight"])


class Sealed(dict):
    """split 말고 다른 값을 읽으면 실패하는 test 표본."""

    def __getitem__(self, key):
        assert key == "split", f"test 표본의 {key}를 읽음"
        return super().__getitem__(key)


def test_test_split_is_not_read_without_final(samples):
    sealed = [Sealed(s) if s["split"] == "test" else s for s in samples]
    out = run(sealed, seed=0, max_epochs=3)
    assert out["test"] is None and out["chosen"] in ("pair", "diff")
    with pytest.raises(AssertionError, match="test 표본의"):
        run(sealed, seed=0, final=True, max_epochs=3)


def test_test_split_does_not_change_training_or_choice(samples):
    flip = {"correct": "wrong", "wrong": "correct"}
    changed = [{**s, "user": s["ref"], "shape_label": flip[s["shape_label"]],
                "position_label": flip[s["position_label"]]} if s["split"] == "test" else s for s in samples]
    a, b = (run(x, seed=0, final=True, max_epochs=10) for x in (samples, changed))
    assert_same_models(states(a), states(b))
    assert a["chosen"] == b["chosen"]
    assert all(a["results"][m]["epoch"] == b["results"][m]["epoch"] for m in INPUTS)
    assert a["test"] != b["test"]


def test_only_train_updates_weights(samples, monkeypatch):
    seen = []
    forward = ModelB.forward

    def spy(self, x):
        if self.training:
            seen.append(x.detach().clone())
        return forward(self, x)

    monkeypatch.setattr(ModelB, "forward", spy)
    fit(of(samples, "train"), of(samples, "val"), "pair", max_epochs=1)
    want = train_module._inputs(of(samples, "train"), "pair")
    assert sorted(map(bytes, torch.cat(seen).numpy())) == sorted(map(bytes, want.numpy()))


def test_stops_at_best_val_loss(samples):
    train, val = of(samples, "train"), of(samples, "val")
    # val 라벨을 뒤집으면 배울수록 val 손실이 커져 일찍 멈춘다
    flip = {"correct": "wrong", "wrong": "correct"}
    bad = [{**s, "shape_label": flip[s["shape_label"]], "position_label": flip[s["position_label"]]} for s in val]
    model, info = fit(train, bad, "pair", max_epochs=100, patience=5)
    assert info["epoch"] < 50 and info["stopped"] == info["epoch"] + 5 and not info["hit_max"]
    assert f"{info['stopped']}번째 에폭에서 끝남 (나아지지 않아 멈춤)" in format_training(info)
    # 돌려준 모델은 멈춘 시점이 아니라 가장 좋았던 시점의 가중치여야 한다
    at_best, _ = fit(train, bad, "pair", max_epochs=info["epoch"], patience=5)
    assert_same_models({"m": model.state_dict()}, {"m": at_best.state_dict()})
    model, best = fit(train, val, "pair", max_epochs=30, patience=30)
    assert best["stopped"] == 30 and best["hit_max"] and "최대 에폭까지 감" in format_training(best)
    again, _ = fit(train, val, "pair", max_epochs=best["epoch"], patience=30)
    assert_same_models({"m": model.state_dict()}, {"m": again.state_dict()})


def test_choice_uses_val_score_then_loss(samples, monkeypatch):
    def metrics(value):
        r = {"value": value}
        return {e: {"all": {"false_alarm_rate": {"value": 1 - value}, "detection_rate": r}} for e in ELEMENTS}

    def choose(scores, losses):
        monkeypatch.setattr(train_module, "fit", lambda t, v, m, seed: (m, {"epoch": 1, "val_loss": losses[m]}))
        monkeypatch.setattr(train_module, "evaluate", lambda model, s, m: metrics(scores[m]))
        return run(samples)["chosen"]

    controls = {"user_only": 1.0, "ref_only": 1.0, "mask_only": 1.0}  # 확인용은 점수가 높아도 고르지 않는다
    assert choose({"pair": 0.7, "diff": 0.8, **controls}, dict.fromkeys(INPUTS, 1.0)) == "diff"
    assert choose({"pair": 0.8, "diff": 0.8, **controls}, {**dict.fromkeys(INPUTS, 1.0), "pair": 0.5}) == "pair"


def test_comparison_shows_scores_and_gap():
    def result(shape, position):
        return {"val": {e: {"all": {"false_alarm_rate": {"value": 1 - v}, "detection_rate": {"value": v}}}
                        for e, v in (("shape", shape), ("position", position))}}

    results = {"pair": result(0.9, 0.6), "diff": result(0.8, 0.95), "user_only": result(0.7, 0.75)}
    assert format_comparison(results).splitlines() == [
        "  수형: pair 0.90, diff 0.80, user_only 0.70 | 차이 pair +0.20, diff +0.10",
        "  수위: pair 0.60, diff 0.95, user_only 0.75 | 차이 pair -0.15, diff +0.20"]
    assert format_comparison({"pair": results["pair"]}) is None
    assert format_comparison({"user_only": results["user_only"]}) is None


def test_same_training_limits_for_every_input(samples, monkeypatch):
    assert (train_module.MAX_EPOCHS, train_module.PATIENCE) == (1000, 50)
    calls = []

    def spy(train, val, mode, seed, **options):
        calls.append((mode, options))
        return fit(train, val, mode, seed, max_epochs=1)

    monkeypatch.setattr(train_module, "fit", spy)
    run(samples)
    assert calls == [(m, {}) for m in INPUTS]  # 입력마다 따로 주는 설정이 없다


def test_missing_label_or_split_is_error(samples):
    with pytest.raises(ValueError, match="val 표본에"):
        run([s for s in samples if s["split"] != "val"])
    with pytest.raises(ValueError, match="train 표본에 수위"):
        run([s for s in samples if s["split"] != "train" or s["position_label"] == "correct"])
    with pytest.raises(ValueError, match="pair나 diff"):
        run(samples, inputs=("ref_only",), final=True)


def test_model_is_small():
    assert sum(p.numel() for p in ModelB(244).parameters()) < 60_000


def test_trains_without_test_files_unless_final(data_dir, tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(train_module, "MAX_EPOCHS", 2)
    root = tmp_path / "processed"
    shutil.copytree(data_dir, root)
    for path in root.glob("*/s04_1.npz"):
        path.unlink()
    main(["--data", str(root), "--inputs", "pair", "diff"])
    out = capsys.readouterr().out
    assert "val로 고른 입력 방식" in out and "  test: " not in out
    with pytest.raises(FileNotFoundError):
        main(["--data", str(root), "--inputs", "diff", "--final"])


def test_cli(data_dir, tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(train_module, "MAX_EPOCHS", 3)
    path = tmp_path / "model.pt"
    main(["--data", str(data_dir), "--by-word", "--save", str(path)])
    out = capsys.readouterr().out
    assert "[val] pair" in out and "[val] mask_only (확인용" in out and "    w01: " in out
    assert out.count("3번째 에폭에서 끝남 (최대 에폭까지 감") == len(INPUTS)
    assert "[val] user_only와 비교" in out
    assert "[test]" not in out
    saved = torch.load(path, weights_only=True)
    assert saved["input"] in ("pair", "diff")
    main(["--data", str(data_dir), "--inputs", "diff", "--final"])
    out = capsys.readouterr().out
    assert "[test] diff" in out and "    w01: " not in out
    for bad in (["--save", str(tmp_path / "model.bin")], ["--inputs", "user_only", "--final"]):
        with pytest.raises(SystemExit):
            main(["--data", str(data_dir), *bad])
    assert np.isfinite(saved["state_dict"]["head.1.weight"].numpy()).all()
