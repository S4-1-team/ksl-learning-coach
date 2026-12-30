"""POST /api/v1/judge 요청 형식. (docs/api-spec.md 4절, 5.3)

FastAPI가 요청 본문을 이 클래스들과 비교해서, 맞지 않으면 우리 함수를 실행하기 전에 막는다.
클래스 하나가 JSON의 { } 하나에 해당한다. 기본값이 없는 항목은 모두 필수다.
"""
from typing import Annotated

from pydantic import BaseModel, Field

# strict: "0.5" 같은 문자열이나 true를 숫자로 바꿔 주지 않는다 / allow_inf_nan: NaN과 무한대를 막는다
Number = Annotated[float, Field(strict=True, allow_inf_nan=False)]

# 좌표는 보통 0~1이지만 화면 밖으로 조금 나갈 수 있어 넉넉히 받고, 말이 안 되게 큰 값만 막는다
Coordinate = Annotated[Number, Field(ge=-10, le=10)]

HandPoint = Annotated[list[Coordinate], Field(min_length=3, max_length=3)]  # [x, y, z]

# 점이 얼마나 잘 보이는지 나타내는 값
Visibility = Annotated[Number, Field(ge=0, le=1)]
BodyPoint = tuple[Coordinate, Coordinate, Coordinate, Visibility]  # [x, y, z, visibility]


class Hand(BaseModel):
    points: Annotated[list[HandPoint], Field(min_length=21, max_length=21)]
    score: Annotated[Number, Field(ge=0, le=1)]


class Body(BaseModel):
    # "| None"은 값이 null이어도 된다는 뜻이다. 기본값은 없으므로 키 자체는 꼭 있어야 한다
    nose: BodyPoint | None
    l_shoulder: BodyPoint | None
    r_shoulder: BodyPoint | None
    l_elbow: BodyPoint | None
    r_elbow: BodyPoint | None
    l_wrist: BodyPoint | None
    r_wrist: BodyPoint | None


class Frame(BaseModel):
    t: Number  # 촬영 시작 후 지난 시간 (밀리초)
    hands: Annotated[list[Hand], Field(max_length=2)]  # 손이 안 보이면 []
    body: Body


class Capture(BaseModel):
    fps: Annotated[Number, Field(gt=0)]
    width: Annotated[int, Field(strict=True, gt=0)]
    height: Annotated[int, Field(strict=True, gt=0)]
    frames: Annotated[list[Frame], Field(min_length=1, max_length=300)]


class JudgeRequest(BaseModel):
    word_id: Annotated[str, Field(min_length=1)]
    session_id: str
    capture: Capture
