"""症状多热输入的多标签处方网络。"""
from torch import nn


class HerbMLP(nn.Module):
    """两层隐层的前馈网络，直接对全部候选药材输出分数。

    Linear(n_symptoms, hidden) → BatchNorm → GELU → Dropout → Linear(hidden, hidden/2)
    → GELU → Dropout → Linear(hidden/2, n_items)
    """

    def __init__(self, n_symptoms, n_items, hidden=1024, dropout=0.6):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_symptoms, hidden),
            nn.BatchNorm1d(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, n_items),
        )

    def forward(self, symptoms):
        return self.net(symptoms)
