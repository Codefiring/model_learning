import torch
import torch.nn as nn


class SimpleBPNet(nn.Module):
    """
    简单的多层感知机，用于演示 BP 网络。
    输入：固定长度向量
    """

    def __init__(self, input_dim: int = 16, hidden_dims=(32, 16), output_dim: int = 4):
        super().__init__()
        layers = []
        last_dim = input_dim
        for h in hidden_dims:
            layers.append(nn.Linear(last_dim, h))
            layers.append(nn.ReLU())
            last_dim = h
        layers.append(nn.Linear(last_dim, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SimpleCNN(nn.Module):
    """
    简单的卷积神经网络，用于演示 CNN。
    输入：单通道 8x8 “图像”
    """

    def __init__(self, in_channels: int = 1, num_classes: int = 4):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 4, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(4, 8, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((2, 2)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(8 * 2 * 2, 16),
            nn.ReLU(),
            nn.Linear(16, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.classifier(x)
        return x


class SimpleRNN(nn.Module):
    """
    简单的 RNN 网络，用于演示序列建模。
    输入：长度为 seq_len 的序列，每个时间步为 input_dim 向量
    """

    def __init__(
        self,
        input_dim: int = 8,
        hidden_dim: int = 16,
        num_layers: int = 1,
        num_classes: int = 4,
    ):
        super().__init__()
        self.rnn = nn.RNN(
            input_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
        )
        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, input_dim)
        out, _ = self.rnn(x)
        # 取最后一个时间步的隐藏状态
        last_hidden = out[:, -1, :]
        logits = self.fc(last_hidden)
        return logits


def build_model(model_type: str):
    model_type = model_type.lower()
    if model_type == "bp":
        return SimpleBPNet()
    if model_type == "cnn":
        return SimpleCNN()
    if model_type == "rnn":
        return SimpleRNN()
    raise ValueError(f"未知的模型类型: {model_type}")



