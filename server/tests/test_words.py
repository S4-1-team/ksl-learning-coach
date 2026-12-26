import json

from fastapi.testclient import TestClient

from server.app import main

client = TestClient(main.app)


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
