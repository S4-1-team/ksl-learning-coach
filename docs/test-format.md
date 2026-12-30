# 공통 테스트 파일 형식

- 담당: 이승혜
- 목적: 추천 정책(P1~P3)을 JS(브라우저·시뮬레이터)와 Python(시뮬레이터·평가)에서 따로 구현해도 **같은 입력에 같은 결과**가 나오는지 확인
- 파일 위치: `shared/policy_cases.json`
- 근거: 구현 결정 회의(11/29) 결정 4·5·6·8·9·13·14·16

## 정책 함수의 모양

- 게스트 추천은 **브라우저에서 실행**하고, 서버 추천 API는 두지 않습니다.
- 정책은 두 개의 순수 함수로 나눕니다.
  1. `summarize(attempts) → summary`: 시도 기록(서버 attempts·게스트 localStorage와 같은 형식)을 요약 JSON으로 바꿈
  2. `recommend(policy, words, summary) → 단어 목록`: 요약 JSON을 받아 **추천 순서대로 단어 ID 목록**을 돌려줌. 화면은 목록의 첫 단어를 다음 단어로 씀
- 정책을 바꿀 때는 이 파일의 케이스를 먼저 고치고, JS·Python 테스트를 모두 통과시킨 뒤 PR을 올립니다. 이 파일을 바꾸는 PR은 담당자 포함 2명이 승인합니다.

## 규칙 (잠정값은 코드에서 상수 하나)

| 항목 | 규칙 |
| --- | --- |
| 습득 (잠정) | 같은 단어·요소의 최근 5회 중 4회 이상 맞으면 그 요소 습득. 5회 미만이면 미습득. 수형·수위 둘 다 습득이면 단어 습득 |
| 보류 | 요약할 때 빼므로 5회에 세지 않음. 보류 직후 화면은 같은 단어를 다시 촬영하도록 안내하고, 학습자가 넘어가면 추천이 다음 단어를 고름 |
| P1 | 습득하지 않은 단어를 `words` 순서대로. 직전 단어 다음부터 시작해 한 바퀴 |
| P2 | 직전 단어의 마지막 결과에 틀림이 있으면 그 단어를 맨 앞에, 나머지는 P1 순서 |
| P3 | ① 오답률이 높은 요소(수형/수위) → ② 그 요소에서 오답률이 높은 태그(수형은 `shape_group`, 수위는 `position_zone`) → ③ 태그가 같고 습득 전이며 직전 단어가 아닌 단어를 `words` 순서대로 → ④ 후보가 없으면 P2처럼 동작 |
| 기록 없음 | 세 정책 모두 습득하지 않은 단어를 `words` 순서대로 |
| 동점 | 요소는 수형 먼저, 태그·단어는 `words`에서 앞에 있는 것 먼저 (태그 순서는 기록이 없는 단어까지 포함해서 봄) |
| 목록에 없는 단어 | 기록에 있어도 `words`에 없는 단어는 추천하지 않고, 오답률 계산에도 넣지 않음 |

## 구조

```json
{
  "version": 1,
  "words": [
    { "id": "w01", "shape_group": "A", "position_zone": "face" },
    { "id": "w02", "shape_group": "B", "position_zone": "torso" },
    { "id": "w03", "shape_group": "A", "position_zone": "torso" },
    { "id": "w04", "shape_group": "C", "position_zone": "face" },
    { "id": "w05", "shape_group": "B", "position_zone": "head_above" }
  ],
  "summarize_cases": [
    {
      "name": "보류는 빼고 요소별 최근 5회만 남김",
      "attempts": [
        { "word_id": "w01", "shape_verdict": "hold", "position_verdict": "hold", "hold_reason": "HAND_NOT_VISIBLE" },
        { "word_id": "w01", "shape_verdict": "wrong", "position_verdict": "correct", "hold_reason": null }
      ],
      "expected": {
        "last_word_id": "w01",
        "results": { "w01": { "shape": ["wrong"], "position": ["correct"] } }
      }
    }
  ],
  "recommend_cases": [
    {
      "name": "기록 없음: words 순서대로",
      "policy": "P1",
      "summary": { "last_word_id": null, "results": {} },
      "expected": ["w01", "w02", "w03", "w04", "w05"]
    },
    {
      "name": "P1: 직전 단어 다음부터, 습득한 단어(w02)는 뺌",
      "policy": "P1",
      "summary": {
        "last_word_id": "w01",
        "results": {
          "w01": { "shape": ["correct"], "position": ["correct"] },
          "w02": { "shape": ["correct", "correct", "correct", "correct", "correct"], "position": ["correct", "correct", "correct", "wrong", "correct"] }
        }
      },
      "expected": ["w03", "w04", "w05", "w01"]
    },
    {
      "name": "P2: 직전 단어에 틀림이 있으면 그 단어 먼저",
      "policy": "P2",
      "summary": { "last_word_id": "w01", "results": { "w01": { "shape": ["wrong"], "position": ["correct"] } } },
      "expected": ["w01", "w02", "w03", "w04", "w05"]
    },
    {
      "name": "P3: 수형 오답 → 같은 shape_group(A)의 다른 단어",
      "policy": "P3",
      "summary": { "last_word_id": "w01", "results": { "w01": { "shape": ["wrong"], "position": ["correct"] } } },
      "expected": ["w03"]
    },
    {
      "name": "P3: 수위 오답 → 같은 position_zone(face)의 다른 단어",
      "policy": "P3",
      "summary": { "last_word_id": "w01", "results": { "w01": { "shape": ["correct"], "position": ["wrong"] } } },
      "expected": ["w04"]
    },
    {
      "name": "P3: 같은 태그 후보가 없으면 P2처럼",
      "policy": "P3",
      "summary": { "last_word_id": "w04", "results": { "w04": { "shape": ["wrong"], "position": ["correct"] } } },
      "expected": ["w04", "w05", "w01", "w02", "w03"]
    }
  ]
}
```

## 필드

| 필드 | 값 | 설명 |
| --- | --- | --- |
| `words[].id` | 문자열 | 단어 ID. 실제 형식은 판정 API 명세 확정 때 통일 |
| `words[].shape_group` | 문자열, 빈 값 허용 | 수형이 비슷한 단어끼리 같은 그룹 (최민기 담당) |
| `words[].position_zone` | `head_above` / `face` / `torso`, 빈 값 허용 | 수위 3구역: 머리 위, 얼굴, 몸통(몸 앞 공간 포함). 얼굴 안은 나누지 않음 |
| `attempts[].shape_verdict`, `position_verdict` | `correct` / `wrong` / `hold` | 요소별 판정 결과 (기록 스키마와 같은 이름) |
| `attempts[].hold_reason` | `BODY_NOT_VISIBLE`, `HAND_NOT_VISIBLE`, `TOO_FEW_FRAMES`, `LOW_QUALITY`, `UNCERTAIN` 또는 `null` | 보류일 때만. 우선순위는 BODY > HAND > FRAMES > LOW_QUALITY > UNCERTAIN |
| `summary.results` | 단어별 `shape`·`position` 결과 목록 | 오래된 것 → 최근 순, 보류 제외, 요소별 최대 5개 |
| `expected` | 단어 ID 목록 | 추천 순서. 첫 단어가 다음 연습 단어 |

## 구현하며 정할 것

- 회원 추천도 브라우저에서 같은 함수를 쓸지 (결정 9의 후속)
- 학습 단어 목록과 각 단어의 `shape_group`·`position_zone` 값 (이슈 #9)
