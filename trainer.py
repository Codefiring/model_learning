from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.optim as optim


@dataclass
class TrainConfig:
    model_type: str
    lr: float = 1e-2
    batch_size: int = 16
    steps_per_run: int = 10
    device: str = "cpu"


def generate_fake_batch(model_type: str, batch_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    根据模型类型生成一个简单的伪造 batch 数据和标签，用来演示参数更新。
    """
    if model_type == "bp":
        x = torch.randn(batch_size, 16)
    elif model_type == "cnn":
        x = torch.randn(batch_size, 1, 8, 8)
    elif model_type == "rnn":
        x = torch.randn(batch_size, 5, 8)  # (batch, seq_len, input_dim)
    else:
        raise ValueError(f"未知的模型类型: {model_type}")

    # 4 分类任务
    y = torch.randint(0, 4, (batch_size,))
    return x, y


def build_optimizer(model: nn.Module, lr: float) -> optim.Optimizer:
    return optim.SGD(model.parameters(), lr=lr)


def train_steps(
    model: nn.Module,
    optimizer: optim.Optimizer,
    cfg: TrainConfig,
    num_steps: int,
) -> float:
    """
    运行若干个训练 step，并返回最后一个 step 的 loss。
    """
    model.train()
    loss_fn = nn.CrossEntropyLoss()
    last_loss = 0.0
    for _ in range(num_steps):
        x, y = generate_fake_batch(cfg.model_type, cfg.batch_size)
        x, y = x.to(cfg.device), y.to(cfg.device)

        optimizer.zero_grad()
        logits = model(x)
        loss = loss_fn(logits, y)
        loss.backward()
        optimizer.step()

        last_loss = float(loss.item())
    return last_loss


def extract_parameters(model: nn.Module, max_values: int = 10) -> List[Dict]:
    """
    将模型的参数整理成适合在页面展示的结构：
    - name: 参数名
    - shape: 张量形状
    - values_preview: 前若干个参数的扁平化列表
    """
    params_info: List[Dict] = []
    for name, param in model.named_parameters():
        data = param.detach().cpu().view(-1)
        preview = data[:max_values].tolist()
        params_info.append(
            {
                "name": name,
                "shape": list(param.shape),
                "values_preview": preview,
            }
        )
    return params_info



