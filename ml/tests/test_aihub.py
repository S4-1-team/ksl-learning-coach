import csv
import json
import zipfile

import numpy as np
import pytest

from judge.aihub import (EXCLUDE_FILE, KeypointZip, convert, convert_frame, load_exclude, load_spans, load_word_map,
                         main, to_raw)
from judge.baseline_a import active_hands, judge
from judge.preprocess import N_HAND
from synth import make_hand

SHOULDER_Y, WIDTH = 400.0, 200.0  # 어깨 중점 (960, 400), 어깨 너비 200px
REST = {"r": (860.0, 700.0), "l": (1060.0, 700.0)}  # 어깨보다 1.5배 아래 = 내린 손


def openpose(right=REST["r"], left=REST["l"], hand_conf=0.8, shift=(0, 0), scale=1.0, bend=0.0, as_list=False):
    """가짜 OpenPose JSON 한 장. 사람 기준 오른쪽이 화면 왼쪽(반전 전 정면)."""

    def at(x, y):
        return 960 + (x - 960) * scale + shift[0], 400 + (y - 400) * scale + shift[1]

    pose = np.zeros((25, 3))
    points = {0: (960, 270), 2: (860, SHOULDER_Y), 3: (830, 540), 4: right, 5: (1060, SHOULDER_Y), 6: (1090, 540), 7: left}
    for i, p in points.items():
        pose[i] = [*at(*p), 0.7]

    def hand(wrist, b):
        pts = np.array(make_hand((0.0, 0.0), scale=60.0, bend=b))[:, :2] + wrist
        return [v for x, y in pts for v in (*at(x, y), hand_conf)]

    person = {
        "pose_keypoints_2d": pose.ravel().tolist(),
        "hand_right_keypoints_2d": hand(right, bend),
        "hand_left_keypoints_2d": hand(left, 0.0),
    }
    return {"version": 1.3, "people": [person] if as_list else person}


def sign(n=40, dy=0.0, **kw):
    """오른손을 몸 앞에서 위로 옮기는 한 손 단어."""
    return [openpose(right=(900.0, 520.0 - 100.0 * i / (n - 1) + dy), **kw) for i in range(n)]


def test_body_points_by_name_and_side():
    body = convert_frame(openpose())["body"]
    assert set(body) == {"nose", "l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_wrist", "r_wrist"}
    assert body["r_shoulder"][0] < body["l_shoulder"][0]
    assert len(body["nose"]) == 4


def test_people_can_be_dict_or_list():
    assert convert_frame(openpose()) == convert_frame(openpose(as_list=True))


@pytest.mark.parametrize("data", [{}, {"people": []}, {"people": {}}])
def test_no_person(data):
    f = convert_frame(data)
    assert f["hands"] == [] and all(v is None for v in f["body"].values())


def test_low_confidence_points_become_none():
    data = openpose()
    data["people"]["pose_keypoints_2d"][4 * 3 + 2] = 0.05  # 오른 손목
    assert convert_frame(data)["body"]["r_wrist"] is None


def test_hand_with_missing_point_is_dropped():
    data = openpose(right=(900.0, 500.0))
    assert len(convert_frame(data)["hands"]) == 1
    data["people"]["hand_right_keypoints_2d"][8 * 3: 8 * 3 + 3] = [0, 0, 0]
    assert convert_frame(data)["hands"] == []


def test_resting_hand_is_dropped_so_one_handed_sign_stays_one_handed():
    data = sign()
    kept = to_raw([convert_frame(d, drop_rest=False) for d in data])
    raw = to_raw([convert_frame(d) for d in data])
    assert active_hands(kept) == [0, 1]  # 그대로 두면 두 손 단어가 되어 버린다
    assert active_hands(raw) == [1]  # 오른손만
    assert raw["mask_raw"][:, N_HAND].all() and not raw["mask_raw"][:, 0].any()


def test_position_is_in_shoulder_widths():
    raw = to_raw([convert_frame(openpose(right=(960.0, 300.0)))])
    assert raw["position_raw"][0, 1] == pytest.approx([0.0, -0.5])


def test_signer_size_and_place_do_not_matter():
    ref = to_raw([convert_frame(d) for d in sign()])
    other = to_raw([convert_frame(d) for d in sign(n=55, shift=(120, -40), scale=1.3)])
    r = judge(other, ref)
    assert r["shape"]["verdict"] == "correct" and r["position"]["verdict"] == "correct"


def test_wrong_position_gives_direction():
    ref = to_raw([convert_frame(d) for d in sign()])
    low = to_raw([convert_frame(d) for d in sign(dy=100.0)])
    r = judge(low, ref)
    assert r["position"]["verdict"] == "wrong" and r["position"]["direction"] == "up"


@pytest.fixture
def zips(tmp_path):
    key, label = tmp_path / "01_real_word_keypoint.zip", tmp_path / "01_real_word_morpheme.zip"
    with zipfile.ZipFile(key, "w") as z, zipfile.ZipFile(label, "w") as m:
        for word in ("WORD0001", "WORD0002"):
            for signer in ("01", "02"):
                for angle in "DF":
                    v = f"NIA_SL_{word}_REAL{signer}_{angle}"
                    for i, d in enumerate([openpose()] * 15 + sign(n=30) + [openpose()] * 15):
                        z.writestr(f"{signer}/{v}/{v}_{i:012d}_keypoints.json", json.dumps(d))
                    seg = {"data": [{"start": 0.5, "end": 1.49, "attributes": [{"name": "감사"}]}]}
                    m.writestr(f"morpheme/{signer}/{v}_morpheme.json", json.dumps(seg, ensure_ascii=False))
    return key, label


def test_zip_reads_front_view_and_cuts_span(zips):
    key, label = zips
    spans = load_spans(label)
    assert spans["WORD0001", "01"] == (0.5, 1.49)
    kz = KeypointZip(key, ["WORD0001"])
    assert kz.signers("WORD0001") == ["01", "02"] and kz.signers("WORD0002") == []
    assert len(kz.frames("WORD0001", "01")) == 60  # 정면만
    cut = kz.frames("WORD0001", "01", spans["WORD0001", "01"])
    assert len(cut) == 30 and all(len(f["hands"]) == 1 for f in cut)
    kz.close()


def test_convert_saves_documented_format(zips, tmp_path):
    out = tmp_path / "processed"
    done, missing = convert([zips[0]], zips[1], {"w01": "WORD0001", "w99": "WORD0099"}, out)
    assert done == 2 and missing == ["w99"]
    with np.load(out / "w01" / "s01_1.npz") as d:
        assert d["hand_shape"].shape == (32, 2, 21, 2) and d["hand_shape"].dtype == np.float32
        assert d["position_raw"].shape == (30, 2, 2) and d["position_valid"].dtype == bool
        assert d["mask"].shape == (32, 49) and d["mask"].dtype == np.uint8
    with open(out / "index.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert [(r["word_id"], r["signer_id"], r["n_frames"]) for r in rows] == [("w01", "s01", "30"), ("w01", "s02", "30")]


def test_convert_again_keeps_rows_and_split(zips, tmp_path):
    out = tmp_path / "processed"
    convert([zips[0]], zips[1], {"w01": "WORD0001"}, out)
    text = (out / "index.csv").read_text(encoding="utf-8").replace("w01,s01,1,30,", "w01,s01,1,30,train")
    (out / "index.csv").write_text(text, encoding="utf-8")
    convert([zips[0]], zips[1], {"w01": "WORD0001", "w02": "WORD0002"}, out)
    with open(out / "index.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 4 and rows[0]["split"] == "train"


def test_convert_again_reads_index_with_bom(zips, tmp_path):
    # 엑셀에서 "CSV UTF-8"로 저장한 index.csv: BOM이 있어도 기존 행과 split이 남아야 한다
    out = tmp_path / "processed"
    convert([zips[0]], zips[1], {"w01": "WORD0001"}, out)
    text = (out / "index.csv").read_text(encoding="utf-8").replace("w01,s01,1,30,", "w01,s01,1,30,train")
    (out / "index.csv").write_text(text, encoding="utf-8-sig")
    convert([zips[0]], zips[1], {"w01": "WORD0001", "w02": "WORD0002"}, out)
    with open(out / "index.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 4 and rows[0]["word_id"] == "w01" and rows[0]["split"] == "train"


def test_cli(zips, tmp_path, capsys):
    m = tmp_path / "word_map.csv"
    m.write_text("word_id,aihub_id\nw01,word0001\n", encoding="utf-8-sig")
    assert load_word_map(m) == {"w01": "WORD0001"}
    main(["--keypoints", str(zips[0]), "--labels", str(zips[1]), "--map", str(m), "--out", str(tmp_path / "o")])
    assert "영상 2개" in capsys.readouterr().out


def test_signer_without_label_span_is_skipped(zips, tmp_path):
    label = tmp_path / "no_span.zip"
    with zipfile.ZipFile(label, "w") as m:
        for signer, segs in (("01", [{"start": 0.5, "end": 1.49}]), ("02", [])):
            m.writestr(f"NIA_SL_WORD0001_REAL{signer}_F_morpheme.json", json.dumps({"data": segs}))
    out = tmp_path / "processed"
    done, missing = convert([zips[0]], label, {"w01": "WORD0001"}, out)
    assert done == 1 and missing == ["w01/s02"]
    assert not (out / "w01" / "s02_1.npz").exists()


def test_extra_index_columns_survive(zips, tmp_path):
    out = tmp_path / "processed"
    convert([zips[0]], zips[1], {"w01": "WORD0001", "w02": "WORD0002"}, out)
    lines = (out / "index.csv").read_text(encoding="utf-8").splitlines()
    (out / "index.csv").write_text("\n".join([lines[0] + ",memo"] + [r + ",확인함" for r in lines[1:]]) + "\n", encoding="utf-8")
    convert([zips[0]], zips[1], {"w01": "WORD0001"}, out)
    with open(out / "index.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 4 and all(r["memo"] == "확인함" for r in rows)
    assert not (out / "index.tmp").exists()


def test_excluded_video_is_not_saved_and_old_one_is_removed(zips, tmp_path):
    out, words = tmp_path / "processed", {"w01": "WORD0001"}
    convert([zips[0]], zips[1], words, out)
    assert (out / "w01" / "s02_1.npz").exists()
    done, missing = convert([zips[0]], zips[1], words, out, {("w01", "s02")})
    assert done == 1 and missing == []
    assert not (out / "w01" / "s02_1.npz").exists()
    with open(out / "index.csv", encoding="utf-8") as f:
        assert [r["signer_id"] for r in csv.DictReader(f)] == ["s01"]


def test_exclude_file_is_readable():
    assert ("w07", "s03") in load_exclude(EXCLUDE_FILE)
