import sys
from pathlib import Path

# ml/ 를 import 경로에 넣어 `policy`, `judge` 패키지를 바로 불러온다
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
