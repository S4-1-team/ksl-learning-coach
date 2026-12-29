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
| `policy/simulate.py` | 정책 시뮬레이터 (가상 학습자로 P1~P3 비교) | 이승혜 |
| `tests/` | 테스트. `synth.py`는 AI Hub 데이터 없이 시험하는 가짜 키포인트 | |

## 실행

Python 3.10 이상

```bash
pip install -r ml/requirements.txt
python -m pytest ml/tests
```

모델 B 학습에는 PyTorch가 더 필요합니다. 없으면 `tests/test_model_train.py`만 건너뜁니다.

```bash
pip install -r ml/requirements-train.txt
python ml/model_b/train.py --data data/processed --seed 0
```

정책 시뮬레이터 (단어 목록이 없으면 가짜 단어 50개로 돈다):

```bash
python ml/policy/simulate.py --learners 200 --budget 500
python ml/policy/simulate.py --words server/app/words.json --json result.json
```
