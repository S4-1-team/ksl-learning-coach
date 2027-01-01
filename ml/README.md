# ml

학습·실험 코드와 노트북입니다.

- AI Hub 키포인트 전처리(정규화, 재표본화)
- 기준선 A: DTW 거리 + 요소별 임계값
- 오류 합성 생성기, 소형 모델 B(1D-CNN)
- 체크포인트는 공유 드라이브에 `모델명_날짜_데이터버전`으로 보관 (저장소에 올리지 않음)

## 폴더

| 경로 | 내용 | 담당 |
| --- | --- | --- |
| `judge/preprocess.py` | 전처리 (형식: `docs/data-format.md`) | 이승혜 |
| `judge/aihub.py` | AI Hub 키포인트 zip → 전처리 입력·npz (실행 방법은 파일 맨 위) | 이승혜 |
| `judge/baseline_a.py` | 기준선 A (DTW + 요소별 임계값) | 이승혜 |
| `judge/fit.py` | 기준선 A 임계값 정하기 (촬영자끼리의 거리, 실행 방법은 파일 맨 위) | 이승혜 |
| `judge/reference.py` | 앱에서 저장한 촬영 JSON → 단어별 시범 파일, 검사 (실행 방법은 파일 맨 위) | 이승혜 |
| `policy/recommend.py` | 추천 정책 P1~P3 (형식: `docs/test-format.md`) | 이승혜 |
| `synthesis/generate.py` | 오류 합성 생성기 (수형·수위 오류 표본) | 최민기 |
| `model_b/dataset.py` | 모델 B 학습 데이터 (사용자·시범 쌍, 실행 방법은 파일 맨 위) | 최민기 |
| `model_b/inputs.py`, `model.py`, `train.py` | 모델 B 입력 방식, 1D-CNN, 학습·평가 (실행 방법은 `train.py` 맨 위) | 최민기 |
| `eval/compare.py` | 동일한 합성·실제 영상 쌍으로 기준선 A와 모델 B 비교 | 최민기 |
| `eval/filmed.py` | 팀 촬영본(맞는 동작/일부러 틀린 동작)으로 기준선 A와 모델 B 비교 | 최민기 |
| `policy/simulate.py` | 정책 시뮬레이터 (가상 학습자로 P1~P3 비교) | 이승혜 |
| `tests/` | 테스트. `synth.py`는 AI Hub 데이터 없이 시험하는 가짜 키포인트 | |

## 실행

Python 3.10 이상

```bash
pip install -r ml/requirements.txt
python -m pytest ml/tests
```

AI Hub 변환 결과는 기본으로 저장소 안 `data/processed`에 저장됩니다. 저장소가 OneDrive·iCloud처럼 자동으로 클라우드에 올라가는 폴더에 있으면 데이터가 밖으로 나가므로, `judge/aihub.py`를 실행할 때 `--out`으로 다른 폴더를 정합니다.

모델 B 학습에는 PyTorch가 더 필요합니다. 없으면 `tests/test_model_train.py`와 `tests/test_compare.py`를 건너뜁니다.

```bash
pip install -r ml/requirements-train.txt
python ml/model_b/train.py --data data/processed --seed 0
```

`--real-pairs`를 붙이면 train 촬영자끼리의 합성하지 않은 원본 쌍을 학습에 더합니다. 기본은 꺼짐이고, 끄면 이전과 결과가 같습니다. val과 멈출 시점은 켜도 합성 표본 그대로입니다.

```bash
python ml/model_b/train.py --data data/processed --seed 0 --real-pairs --words server/app/words.json
```

- 같은 단어 쌍은 두 요소 모두 correct, 다른 단어 쌍은 `shape_group`이나 `position_zone`이 확실히 다른 요소만 wrong입니다. 태그가 같거나 비어 있는 요소는 정답을 모르므로 손실과 `pos_weight`에서 뺍니다.
- 사용자 영상마다 요소별 correct와 wrong 수를 똑같이 맞춥니다. 맞출 수 없는 영상은 실제 쌍을 만들지 않고 개수만 출력합니다. 실제 쌍이 하나도 없으면 오류로 멈춥니다.

## A와 B 비교

촬영자별 split을 채운 뒤 프로젝트 루트에서 실행합니다. PyTorch가 필요합니다.

```bash
python ml/eval/compare.py --data data/processed --words server/app/words.json --seeds 0 1 2
python ml/eval/compare.py --data data/processed --words server/app/words.json --seeds 0 1 2 --final
```

- A 임계값은 train의 다른 촬영자끼리 같은 단어를 한 원본 쌍으로 정합니다. B는 합성 train으로 학습하고 합성 val 손실로 멈출 시점을 고릅니다. 주 비교는 `diff`, 대조군은 `user_only`입니다.
- `synthetic`은 최종 합성에 채택된 같은 사용자·시범 쌍을 A에는 원래 길이로, B에는 32프레임으로 줍니다. `real`은 평가 촬영자와 train 시범의 가능한 모든 쌍 중 판정 손과 겹침 조건을 만족하는 쌍을 씁니다. 다른 단어는 태그가 확실히 다른 요소만 오류로 셉니다. 실제 학습자의 오류 검출률과는 다를 수 있습니다.
- A가 거리를 못 잰 쌍은 공통 제외합니다. `A`는 임계값을 초과해야 오류이고, `A_service`는 애매한 쌍을 보류하며 판정한 쌍으로 검출률과 오경보율을 계산합니다. 한 종류에 정답이 한쪽만 있으면 균형 정확도는 `-`입니다. 평균은 지표가 정의된 시드들의 산술평균입니다.
- B가 멈출 시점을 고를 때 쓰는 합성 val에는 A가 거리를 못 재서 공통 평가에서 빠진 표본도 들어갑니다. 이 표본 수는 시드마다 출력합니다.
- 기본 시드는 0, 1, 2입니다. 설정 확정 후에만 `--final`을 사용하세요. 모든 시드의 학습과 val 평가가 끝난 후 같은 가중치와 임계값으로 test 결과를 추가합니다.

### 촬영자 교차검증

A, 기존 B(`diff`), 실제 영상 쌍을 더한 B(`diff+real`)와 그 대조군(`user_only+real`)을 비교합니다. split이 test인 촬영자는 파일도 읽지 않고, 남은 촬영자가 정확히 5명이어야 합니다. `index.csv`는 고치지 않습니다. `--final`과 함께 쓸 수 없습니다.

```bash
python ml/eval/compare.py --cv --data data/processed --words server/app/words.json --seeds 0 1 2
```

- 촬영자를 이름순으로 놓고 한 명씩 평가용으로 뺍니다. 그다음 사람(마지막이면 첫 사람)의 합성 표본으로 멈출 시점을 정하고, 나머지 3명으로 학습합니다. A 임계값은 평가용을 뺀 4명의 같은 단어 쌍으로 정합니다.
- 단어는 `shape_group`과 `position_zone`이 고르게 고정 시드로 5묶음(50개면 10개씩)으로 나눕니다. fold마다 한 묶음을 학습, 합성, 멈출 시점, A 임계값에서 모두 뺍니다.
- 평가 시범은 학습 촬영자 3명의 영상만 쓰고, 네 모델 모두 같은 쌍으로 평가합니다. 학습한 단어끼리의 쌍과 안 쓴 단어끼리의 쌍을 따로 출력하고 섞인 쌍은 뺍니다.
- "학습한 단어"는 모든 시드에서 합성 학습 표본이 만들어진 단어입니다. 한 시드라도 표본이 없는 단어는 "학습한 단어"와 "안 쓴 단어" 어디에도 넣지 않고 fold마다 단어 ID를 출력합니다.
- 실제 학습 쌍이 0개인 fold가 있으면 학습 전에 오류로 멈춥니다. fold마다 같은 단어 쌍 수, 다른 단어 쌍 수, 실제 쌍이 들어간 단어 수(사용자 영상 기준)를 출력합니다.
- `+real`은 표본이 많아 에폭당 업데이트 횟수도 더 많습니다.
- 표의 촬영자별 값은 시드 평균이고 `mean`, `min`, `max`는 값이 계산된 촬영자만 씁니다. `n`이 그 촬영자 수입니다(예: 4/5). fold마다 평가 촬영자와 안 쓴 단어 묶음이 함께 바뀌므로, 안 쓴 단어에서 촬영자끼리의 차이에는 단어 차이도 섞여 있습니다.

## 팀 촬영본으로 A와 B 비교

앱에서 찍은 맞는 동작과 일부러 틀린 동작을 A와 B(`diff+real`)로 판정해 비교합니다. A는 서버의 판정 함수를 그대로 부르므로 서버 패키지도 필요합니다.

```bash
pip install -r server/requirements.txt -r ml/requirements-train.txt
```

### 1. 모델 B 만들기

`train.py`의 기존 옵션을 씁니다. `index.csv`에서 s06의 split이 `test`여야 합니다. `--final`을 주지 않으면 test 촬영자의 파일은 읽지 않습니다. 학습은 train, 멈출 시점은 val 촬영자로 정합니다.

```bash
python ml/model_b/train.py --data <변환 결과 폴더> --words server/app/words.json --inputs diff --real-pairs --seed 0 --save <모델 폴더>/model_b_diff_real_s0.pt
```

모델 파일에는 `--real-pairs`를 켰는지가 저장되지 않으므로 파일 이름에 적어 둡니다.

### 2. 촬영본과 라벨

- 촬영 화면의 "키포인트 JSON 저장"으로 받은 파일을 한 폴더에 모읍니다. 하위 폴더는 보지 않습니다.
- 라벨 CSV는 아래 모양입니다. 라벨은 `correct` 또는 `wrong`이고, 모르면 비워 둡니다. 빈칸인 요소만 집계에서 빠지고 파일 이름이 출력됩니다.
- 엑셀에서는 "CSV UTF-8(쉼표로 분리)"로 저장하는 것을 권장합니다.
- CP949(한글 윈도우 엑셀의 기본 CSV)와 BOM 없는 UTF-8도 읽습니다. 다만 두 인코딩으로 모두 읽히는데 결과가 서로 다르면 추측하지 않고 오류로 멈추므로, 위 형식으로 다시 저장합니다.
- 같은 열이 두 번 있거나 칸 수가 헤더와 다른 줄이 있으면 줄 번호를 알리고 멈춥니다. 끝에 남은 빈 열과 빈 줄은 괜찮습니다.

```csv
file,signer,shape_label,position_label
w01_2027-01-02T05-10-00-000Z.json,a,correct,correct
w01_2027-01-02T05-11-00-000Z.json,a,wrong,correct
w02_2027-01-02T05-12-00-000Z.json,b,,wrong
```

촬영 JSON, 라벨 CSV, 모델 파일은 저장소에 올리지 않습니다. JSON과 CSV는 `.gitignore`로 막혀 있지 않으니 저장소 밖에 둡니다.

### 3. 비교

```bash
python ml/eval/filmed.py --captures <촬영 폴더> --labels <라벨.csv> --model <모델 폴더>/model_b_diff_real_s0.pt
```

- 수형·수위마다 검출률, 오경보율(분자/분모), 균형 정확도와 A의 보류 사유별 개수를 출력합니다.
- 표마다 A와 B가 같은 표본을 쓰고, 뺀 표본은 이유, 개수, 파일 이름을 출력합니다.
  1. A가 보류하지 않은 표본: 서버의 판정 그대로입니다.
  2. `UNCERTAIN` 포함: 1에 A의 거리가 임계값 근처였던 표본을 더하고, A는 보류 없이 임계값만으로 판정합니다. 1에서는 A가 어려워한 표본이 빠져 A에 유리할 수 있으므로 함께 봅니다.
- B에는 판정하는 손이 처음 보인 프레임부터 마지막으로 보인 프레임까지만 넣습니다. 학습 데이터와 시범도 동작 구간만 있기 때문입니다. 이 구간에서 시범과 겹치는 프레임이 학습 때의 조건보다 적으면 A와 B 모두에서 뺍니다.
- 서버의 A처럼 시범에서 보이는 손만 판정합니다. 사용자에게 보이는 손이 시범과 다른 표본(예: 한 손 단어에서 반대 손도 보임)도 빼지 않고 비교하며, 표마다 개수와 파일 이름을 출력합니다. B는 두 사람의 손이 같은 쌍으로만 학습했으므로 이 표본은 **학습 때는 없던 조건**입니다. 보이는 손은 위의 동작 구간에서 절반 이상 보였는지로 정합니다.
- 같은 촬영을 다시 저장한 파일(`word_id`와 `capture`가 같음)은 이름순으로 첫 파일만 쓰고 나머지는 뺍니다. 촬영자나 라벨이 서로 다르면(한쪽만 빈칸이어도) 두 파일 이름을 알리고 멈춥니다.
- 읽지 못한 파일은 이유를 남기고 나머지를 계속 평가합니다.
- 시범을 찍은 사람의 촬영본은 시범과 비슷해 결과가 좋게 나올 수 있습니다.

## 정책 시뮬레이터

단어 목록이 없으면 가짜 단어 50개로 실행합니다.

```bash
python ml/policy/simulate.py --learners 200 --budget 500
python ml/policy/simulate.py --words server/app/words.json --json result.json
```
