import json

import pytest
from fastapi.testclient import TestClient

from server.app import judging, main

client = TestClient(main.app)


@pytest.fixture(autouse=True)
def references(monkeypatch, tmp_path):
    """모든 단어에 시범이 있는 폴더로 바꾼다. (목록은 파일이 있는지만 본다)"""
    folder = tmp_path / "references"
    folder.mkdir()
    for word in main.load_words():
        (folder / f"{word['id']}.json").touch()
    monkeypatch.setattr(judging, "REFERENCE_DIR", folder)
    return folder


def test_words_status_code():
    response = client.get("/api/v1/words")
    assert response.status_code == 200


def test_words_field_names():
    body = client.get("/api/v1/words").json()
    assert set(body) == {"words"}
    assert len(body["words"]) > 0
    for word in body["words"]:
        assert set(word) == {"id", "gloss", "order", "shape_group", "position_zone"}


def test_words_sorted_by_order(tmp_path, monkeypatch):
    # 일부러 순서를 섞은 임시 파일로 바꿔서, 정렬이 정말 되는지 확인한다
    shuffled = [{"id": "w03", "order": 3}, {"id": "w01", "order": 1}, {"id": "w02", "order": 2}]
    fake_file = tmp_path / "words.json"
    fake_file.write_text(json.dumps(shuffled), encoding="utf-8")
    monkeypatch.setattr(main, "WORDS_FILE", fake_file)

    words = client.get("/api/v1/words").json()["words"]
    assert [word["id"] for word in words] == ["w01", "w02", "w03"]


def test_words_without_reference_are_left_out(references):
    for word in main.load_words():
        if word["id"] not in ("w10", "w02"):
            (references / f"{word['id']}.json").unlink()
    words = client.get("/api/v1/words").json()["words"]
    assert [word["id"] for word in words] == ["w02", "w10"]


def test_words_are_the_agreed_50():
    words = client.get("/api/v1/words").json()["words"]
    assert [word["id"] for word in words] == [f"w{n:02d}" for n in range(1, 51)]
    assert len({word["gloss"] for word in words}) == 50
    assert {word["position_zone"] for word in words} <= {"head_above", "face", "torso"}

    # P3가 같은 그룹의 다른 단어를 추천할 수 있게 그룹마다 3개 이상, 이웃한 단어끼리는 다른 그룹
    groups = [word["shape_group"] for word in words]
    assert min(groups.count(group) for group in groups) >= 3
    assert all(a != b for a, b in zip(groups, groups[1:]))
