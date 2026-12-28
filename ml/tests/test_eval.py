import codecs
import csv
import io
import json
import tempfile
import unittest
import zipfile
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from eval.metrics import compute_metrics, grouped_metrics
from eval.split import assign_split, main, missing_word_splits
from judge.aihub import convert


class TestMetrics(unittest.TestCase):
    def test_hand_calculated_metrics(self):
        # 정답별 판정(correct, wrong, hold) 수는 정상 (2, 1, 1), 오류 (1, 3, 1).
        truth = ["correct"] * 4 + ["wrong"] * 5
        verdict = ["correct", "wrong", "correct", "hold", "wrong", "hold", "wrong", "correct", "wrong"]
        result = compute_metrics(truth, verdict)
        self.assertEqual(result, {
            "accuracy": {"value": 5 / 7, "numerator": 5, "denominator": 7},
            "false_alarm_rate": {"value": 1 / 3, "numerator": 1, "denominator": 3},
            "detection_rate": {"value": 3 / 4, "numerator": 3, "denominator": 4},
            "detection_rate_all": {"value": 3 / 5, "numerator": 3, "denominator": 5},
            "hold_rate": {"value": 2 / 9, "numerator": 2, "denominator": 9},
        })
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)

    def test_all_held(self):
        result = compute_metrics(["correct", "wrong"], ["hold", "hold"])
        for name in ("accuracy", "false_alarm_rate", "detection_rate"):
            self.assertEqual(result[name], {"value": None, "numerator": 0, "denominator": 0})
        self.assertEqual(result["detection_rate_all"], {"value": 0.0, "numerator": 0, "denominator": 1})
        self.assertEqual(result["hold_rate"], {"value": 1.0, "numerator": 2, "denominator": 2})

    def test_one_class(self):
        undefined = {"value": None, "numerator": 0, "denominator": 0}
        correct = compute_metrics(["correct"], ["correct"])
        self.assertEqual(correct["false_alarm_rate"], {"value": 0.0, "numerator": 0, "denominator": 1})
        self.assertEqual(correct["detection_rate"], undefined)
        self.assertEqual(correct["detection_rate_all"], undefined)
        wrong = compute_metrics(["wrong"], ["wrong"])
        self.assertEqual(wrong["false_alarm_rate"], undefined)
        self.assertEqual(wrong["detection_rate"], {"value": 1.0, "numerator": 1, "denominator": 1})

    def test_empty(self):
        result = compute_metrics([], [])
        self.assertEqual(len(result), 5)
        for metric in result.values():
            self.assertEqual(metric, {"value": None, "numerator": 0, "denominator": 0})
        self.assertEqual(grouped_metrics([], [], []), {})

    def test_invalid_inputs(self):
        for truth, verdict in [([], ["hold"]), (["wrong"], []), (["hold"], ["correct"]),
                               (["unknown"], ["hold"]), (["wrong"], ["unknown"])]:
            with self.subTest(truth=truth, verdict=verdict), self.assertRaises(ValueError):
                compute_metrics(truth, verdict)
        with self.assertRaises(ValueError):
            grouped_metrics(["correct"], ["hold"], [])
        with self.assertRaises(ValueError):
            grouped_metrics(["wrong"], [], ["s01"])
        with self.assertRaises(ValueError):
            grouped_metrics(["wrong"], ["unknown"], ["w01"])

    def test_group_by_signer_or_word(self):
        truth = ["correct", "wrong", "wrong"]
        verdict = ["wrong", "hold", "wrong"]
        signers = grouped_metrics(truth, verdict, ["s01", "s02", "s01"])
        words = grouped_metrics(truth, verdict, ["w02", "w01", "w01"])
        self.assertEqual(signers, {
            "s01": compute_metrics(["correct", "wrong"], ["wrong", "wrong"]),
            "s02": compute_metrics(["wrong"], ["hold"]),
        })
        self.assertEqual(words, {
            "w01": compute_metrics(["wrong", "wrong"], ["hold", "wrong"]),
            "w02": compute_metrics(["correct"], ["wrong"]),
        })
        self.assertEqual(json.loads(json.dumps(signers, allow_nan=False)), signers)


class TestSplit(unittest.TestCase):
    def setUp(self):
        self.rows = [
            {"word_id": word, "signer_id": signer, "split": ""}
            for word, signer in [("w02", "s03"), ("w01", "s02"), ("w01", "s03"),
                                 ("w01", "s01"), ("w03", "s01"), ("w03", "s02")]
        ]

    def test_assign_and_report_without_changing_rows(self):
        original = [row.copy() for row in self.rows]
        result = assign_split(self.rows, ["s01"], ["s02"], ["s03"])
        self.assertEqual(self.rows, original)
        expected = ["test", "val", "test", "train", "train", "val"]
        self.assertEqual(result, [dict(row, split=s) for row, s in zip(original, expected)])
        self.assertEqual(missing_word_splits(result), {"w02": ["train", "val"], "w03": ["test"]})

    def test_invalid_assignments(self):
        for train, val, test in [
            (["s01"], ["s01", "s02"], ["s03"]),
            (["s01"], ["s02"], ["s03", "s01"]),
            (["s01"], ["s02"], ["s03", "s02"]),
            (["s01", "s04"], ["s02"], ["s03"]),
            ([], ["s01", "s02"], ["s03"]),
            (["s01", "s02"], [], ["s03"]),
            (["s01"], ["s02", "s03"], []),
        ]:
            with self.subTest(train=train, val=val, test=test), self.assertRaises(ValueError):
                assign_split(self.rows, train, val, test)
        with self.assertRaises(ValueError):
            assign_split(self.rows + [{"signer_id": "s04"}], ["s01"], ["s02"], ["s03"])


class TestIndex(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.index = self.root / "index.csv"
        self.args = ["--index", str(self.index), "--train", "s01,s02", "--val", "s03", "--test", "s04"]

    def write_index(self):
        self.index.write_text(
            'take,split,word_id,n_frames,signer_id,note\n'
            '2,train,w02,17,s04,"가,나"\n'
            '1,,w01,12,s02,다\n'
            '1,,w02,10,s03,라\n'
            '1,,w02,18,s01,마\n', encoding="utf-8"
        )

    def read_index(self):
        with self.index.open(encoding="utf-8", newline="") as f:
            return list(csv.reader(f))

    def test_cli_preserves_columns_and_rows(self):
        self.write_index()
        expected = self.read_index()
        for row, split in zip(expected[1:], ("test", "train", "val", "train")):
            row[1] = split
        with redirect_stdout(io.StringIO()) as output:
            main(self.args)
        self.assertEqual(self.read_index(), expected)
        self.assertIn("w01", output.getvalue())
        self.assertNotIn("w02", output.getvalue())

    def test_index_with_bom(self):
        # 엑셀에서 "CSV UTF-8"로 저장하면 BOM이 붙어 첫 열 이름이 "\ufeffword_id"로 읽힌다
        self.index.write_text(
            "word_id,signer_id,take,n_frames,split\n"
            "w01,s01,1,30,\nw01,s02,1,30,\nw01,s03,1,30,\nw01,s04,1,30,\n", encoding="utf-8-sig"
        )
        self.assertTrue(self.index.read_bytes().startswith(codecs.BOM_UTF8))
        main(self.args)
        # 결과는 BOM 없이 저장된다 (judge/aihub.py의 convert가 index.csv를 utf-8로 읽음)
        self.assertFalse(self.index.read_bytes().startswith(codecs.BOM_UTF8))
        rows = self.read_index()
        self.assertEqual(rows[0], ["word_id", "signer_id", "take", "n_frames", "split"])
        self.assertEqual([(row[1], row[-1]) for row in rows[1:]],
                         [("s01", "train"), ("s02", "train"), ("s03", "val"), ("s04", "test")])

    def test_partial_write_keeps_original(self):
        self.write_index()
        original = self.index.read_bytes()

        def fail_after_one_row(writer, rows):
            writer.writerow(next(iter(rows)))
            raise OSError("simulated write failure")

        with patch.object(csv.DictWriter, "writerows", fail_after_one_row):
            with self.assertRaisesRegex(OSError, "simulated write failure"):
                main(self.args)
        self.assertEqual(self.index.read_bytes(), original)
        self.assertEqual(list(self.root.iterdir()), [self.index])

    def test_convert_split_convert(self):
        key = self.root / "fake_keypoints.zip"
        label = self.root / "fake_labels.zip"
        with zipfile.ZipFile(key, "w") as frames, zipfile.ZipFile(label, "w") as labels:
            for signer in ("01", "02", "03", "04"):
                name = f"NIA_SL_WORD0001_REAL{signer}_F"
                for i in range(3):
                    frames.writestr(f"{name}/{name}_{i:012d}_keypoints.json", json.dumps({"people": []}))
                labels.writestr(f"{name}_morpheme.json", json.dumps({"data": [{"start": 0, "end": 1}]}))

        args = ([key], label, {"w01": "WORD0001"}, self.root)
        self.assertEqual(convert(*args), (4, []))
        self.assertEqual([row[-1] for row in self.read_index()[1:]], [""] * 4)
        main(self.args)
        assigned = self.read_index()
        self.assertEqual(assigned[0], ["word_id", "signer_id", "take", "n_frames", "split"])
        self.assertEqual([(row[1], row[-1]) for row in assigned[1:]],
                         [("s01", "train"), ("s02", "train"), ("s03", "val"), ("s04", "test")])
        self.assertEqual(convert(*args), (4, []))
        self.assertEqual(self.read_index(), assigned)
