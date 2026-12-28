"""MLP 集成的训练与预测（train.py 与 evaluate.py 共用）。

集成由两部分组成：
  * 多个随机种子，预测时取 logit 的平均；
  * 每个种子在其训练轨迹末段（如第 40–100 轮）做等权重的权重平均（SWA 式尾部平均），并重新估计
    BatchNorm 的滑动统计量。它等价于对这些轮次的预测取平均，但每个种子仍只保存一份权重。
"""
import os
import random

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # 确定性计算对 CuBLAS 的要求，须在初始化 CUDA 前设置

import numpy as np
import torch
from torch.nn import functional as F

from model import HerbMLP


def set_seed(seed):
    """固定 Python、NumPy、PyTorch 随机源，并开启确定性计算。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)


def _predict(model, matrix):
    with torch.inference_mode():
        return torch.cat([model(matrix[s:s + 4096]) for s in range(0, len(matrix), 4096)]).cpu().numpy()


def average_states(states):
    """对若干轮次的 state_dict 做等权重平均（整数型的计数字段取最后一个）。"""
    out = {}
    for key, value in states[-1].items():
        if value.is_floating_point():
            out[key] = torch.stack([s[key].double() for s in states]).mean(dim=0).to(value.dtype)
        else:
            out[key] = value.clone()
    return out


def refresh_batchnorm(model, x, batch_size):
    """权重平均后，用一次训练数据的前向传播重新估计 BatchNorm 的均值与方差。"""
    for module in model.modules():
        if isinstance(module, torch.nn.BatchNorm1d):
            module.reset_running_stats()
            module.momentum = None
    model.train()
    with torch.no_grad():
        for start in range(0, len(x), batch_size):
            model(x[start:start + batch_size])
    model.eval()


def train_ensemble(fit_ids, eval_sets, X_fit, Y_fit, X_eval, seeds=(2026,), epochs=40, hidden=1024, dropout=0.6,
                   lr=1e-3, batch_size=256, weight_decay=0.01, average=(), device="cuda", return_members=False, loss="mean"):
    """训练多个随机种子的 HerbMLP，返回集成预测与权重。

    X_fit / X_eval[名称] 为网络输入矩阵（多热通道，或多热通道与名称语义通道的拼接）；
    loss：二元交叉熵的归约写法。"mean" 是整体平均（语义成员的写法）；"none_mean" 是逐元素求出再取平均（多热成员的写法）。
    两种写法的损失值逐位相同，只是反向传播的舍入可能不同；各成员沿用训练时所用的写法，这样在同一环境下重复训练
    得到的权重逐位相同。
    eval_sets 为 {名称: 记录 ID 列表}，须与 X_eval 的键一致（只用于确定输出顺序）。
    average：参与权重平均的轮次；为空时直接使用最后一轮的权重。
    返回 (final, histories, states[, members])：
      final     {名称: (n, 805) 各种子平均 logit}
      histories 每个种子的逐轮训练损失
      states    [(seed, state_dict)]，每个种子一份（已做权重平均）
      members   return_members 为 True 时：{名称: (种子数, n, 805)} 各种子 logit
    """
    device = device if (device == "cpu" or torch.cuda.is_available()) else "cpu"
    x = torch.from_numpy(np.ascontiguousarray(X_fit, dtype=np.float32)).to(device)
    y = torch.from_numpy(np.ascontiguousarray(Y_fit, dtype=np.float32)).to(device)
    x_eval = {name: torch.from_numpy(np.ascontiguousarray(matrix, dtype=np.float32)).to(device) for name, matrix in X_eval.items()}
    n = len(fit_ids)
    average = tuple(sorted(average))
    sum_final = {name: 0.0 for name in x_eval}
    members = {name: [] for name in x_eval}
    histories, states = [], []
    for seed in seeds:
        set_seed(seed)
        model = HerbMLP(X_fit.shape[1], Y_fit.shape[1], hidden, dropout).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        generator = torch.Generator().manual_seed(seed)
        history, snapshots = [], []
        for epoch in range(1, max(average + (epochs,)) + 1):
            model.train()
            order = torch.randperm(n, generator=generator).to(device)
            loss_sum = 0.0
            for start in range(0, n, batch_size):
                batch = order[start:start + batch_size]
                if loss == "none_mean":                       # loss 是归约写法（字符串），损失张量另用 batch_loss 承接
                    batch_loss = F.binary_cross_entropy_with_logits(model(x[batch]), y[batch], reduction="none").mean()
                else:
                    batch_loss = F.binary_cross_entropy_with_logits(model(x[batch]), y[batch])
                if not torch.isfinite(batch_loss):
                    raise ValueError("训练损失含 NaN/Inf")
                optimizer.zero_grad(set_to_none=True)
                batch_loss.backward()
                optimizer.step()
                loss_sum += batch_loss.item() * len(batch)
            history.append(loss_sum / n)
            model.eval()
            if epoch in average:
                snapshots.append({key: value.detach().clone() for key, value in model.state_dict().items()})
        if snapshots:
            model.load_state_dict(average_states(snapshots))
            refresh_batchnorm(model, x, batch_size)
        for name, matrix in x_eval.items():
            prediction = _predict(model, matrix)
            sum_final[name] = sum_final[name] + prediction
            members[name].append(prediction)
        histories.append(history)
        states.append((seed, {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}))
    final = {name: value / len(seeds) for name, value in sum_final.items()}
    if return_members:
        return final, histories, states, {name: np.stack(value) for name, value in members.items()}
    return final, histories, states


def predict_ensemble(states, X_eval, hidden=1024, dropout=0.6):
    """用保存的模型权重重新预测（result/model.pt 自包含，可单独复现提交文件）。"""
    out_bias = max((key for key in states[0][1] if key.startswith("net.") and key.endswith(".bias")),
                   key=lambda key: int(key.split(".")[1]))
    n_items = states[0][1][out_bias].shape[0]
    outputs = {name: 0.0 for name in X_eval}
    for _, state in states:
        model = HerbMLP(X_eval[next(iter(X_eval))].shape[1], n_items, hidden, dropout)
        model.load_state_dict(state)
        model.eval()
        for name, matrix in X_eval.items():
            outputs[name] = outputs[name] + _predict(model, matrix)
    return {name: value / len(states) for name, value in outputs.items()}
