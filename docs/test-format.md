# 공통 테스트 파일 형식 (초안)

- 담당: 이승혜 · 확인: 최재혁
- 목적: 추천 정책(P1~P3)을 JS(시뮬레이터·프런트)와 Python(서버)에서 따로 구현해도 **같은 입력에 같은 결과**가 나오는지 확인
- 파일 위치: `shared/policy_cases.json`

## 구조

```json
{
  "version": 1,
  "words": [
    { "id": "w01", "shape_group": "A", "position_zone": "face" },
    { "id": "w02", "shape_group": "B", "position_zone": "chest" },
    { "id": "w03", "shape_group": "A", "position_zone": "chest" },
    { "id": "w04", "shape_group": "C", "position_zone": "face" }
  ],
  "cases": [
    {
      "name": "P1: 맞으면 목록 순서대로 다음 단어",
      "policy": "P1",
      "history": [{ "word_id": "w01", "shape": "correct", "position": "correct" }],
      "expected_next": "w02"
    },
    {
      "name": "P2: 하나라도 틀리면 같은 단어 다시",
      "policy": "P2",
      "history": [{ "word_id": "w01", "shape": "wrong", "position": "correct" }],
      "expected_next": "w01"
    },
    {
      "name": "P3: 수형이 틀리면 같은 shape_group 단어",
      "policy": "P3",
      "history": [{ "word_id": "w01", "shape": "wrong", "position": "correct" }],
      "expected_next": "w03"
    },
    {
      "name": "P3: 수위가 틀리면 같은 position_zone 단어",
      "policy": "P3",
      "history": [{ "word_id": "w01", "shape": "correct", "position": "wrong" }],
      "expected_next": "w04"
    },
    {
      "name": "보류는 기록하지 않고 같은 단어 다시",
      "policy": "P3",
      "history": [{ "word_id": "w01", "shape": "hold", "position": "hold", "hold_reason": "HAND_NOT_VISIBLE" }],
      "expected_next": "w01"
    }
  ]
}
```

## 필드

| 필드 | 값 | 설명 |
| --- | --- | --- |
| `words[].shape_group` | A, B, C … | 수형이 비슷한 단어끼리 같은 그룹 |
| `words[].position_zone` | face, chest … | 수위 구역 |
| `history[].shape`, `position` | correct / wrong / hold | 요소별 판정 결과 |
| `history[].hold_reason` | HAND_NOT_VISIBLE, BODY_NOT_VISIBLE, TOO_FEW_FRAMES, LOW_QUALITY, UNCERTAIN | 보류일 때만 |
| `expected_next` | 단어 ID | 정책이 추천해야 하는 다음 단어 |

## 규칙

- 후보가 여러 개면 `words` 목록에서 앞에 있는 단어를 고름
- 정책을 바꿀 때는 이 파일의 케이스를 먼저 고치고, JS·Python 테스트를 모두 통과시킨 뒤 PR

## 첫 회의에서 확인할 것

- 학습 단어 목록과 각 단어의 `shape_group`, `position_zone`
- P3에서 수형·수위가 둘 다 틀렸을 때 어느 쪽을 먼저 볼지
