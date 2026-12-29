"""모델 B: 소형 1D-CNN. 출력은 수형과 수위 두 개 (각각 틀림의 로짓, 0보다 크면 틀림)."""
import torch
from torch import nn

HIDDEN = 32  # 노트북 CPU로 학습할 수 있게 작게 (가장 큰 pair 입력도 가중치 약 5만 개)
DROPOUT = 0.2


class ModelB(nn.Module):
    def __init__(self, channels, hidden=HIDDEN):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(channels, hidden, 5, padding=2), nn.ReLU(),
            nn.Conv1d(hidden, hidden, 3, padding=1), nn.ReLU(),
            nn.Conv1d(hidden, hidden, 3, padding=1), nn.ReLU(),
        )
        self.head = nn.Sequential(nn.Dropout(DROPOUT), nn.Linear(2 * hidden, 2))

    def forward(self, x):
        """x: (표본, 채널, 32) → (표본, 2) 로짓 [수형, 수위]."""
        h = self.conv(x)
        return self.head(torch.cat([h.mean(dim=2), h.amax(dim=2)], dim=1))
