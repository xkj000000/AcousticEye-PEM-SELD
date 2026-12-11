"""
训练模块
=======
封装了完整的训练、验证、早停、学习率调度流程。
支持训练过程可视化和最优模型自动保存。
"""

import copy
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

# ======================== 训练与评估函数 ========================


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    grad_clip: float = 1.0,
) -> Tuple[float, float]:
    """
    执行一个 epoch 的训练。

    返回:
        avg_loss: 平均损失
        accuracy: 准确率 (0~1)
    """
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for batch_x, batch_y in loader:
        batch_x = batch_x.to(device, non_blocking=True)
        batch_y = batch_y.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        logits = model(batch_x)
        loss = criterion(logits, batch_y)
        loss.backward()

        # 梯度裁剪，防止梯度爆炸
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

        optimizer.step()

        total_loss += loss.item() * batch_x.size(0)
        total_correct += (logits.argmax(dim=1) == batch_y).sum().item()
        total_samples += batch_x.size(0)

    return total_loss / total_samples, total_correct / total_samples


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float]:
    """
    在验证集或测试集上评估模型。

    返回:
        avg_loss: 平均损失
        accuracy: 准确率 (0~1)
    """
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for batch_x, batch_y in loader:
        batch_x = batch_x.to(device, non_blocking=True)
        batch_y = batch_y.to(device, non_blocking=True)

        logits = model(batch_x)
        loss = criterion(logits, batch_y)

        total_loss += loss.item() * batch_x.size(0)
        total_correct += (logits.argmax(dim=1) == batch_y).sum().item()
        total_samples += batch_x.size(0)

    return total_loss / total_samples, total_correct / total_samples


@torch.no_grad()
def predict(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    """收集所有预测结果和真实标签"""
    model.eval()
    y_true = []
    y_pred = []
    y_prob = []  # 预测概率

    for batch_x, batch_y in loader:
        batch_x = batch_x.to(device, non_blocking=True)
        logits = model(batch_x)
        probs = torch.softmax(logits, dim=1)

        y_pred.append(logits.argmax(dim=1).cpu().numpy())
        y_true.append(batch_y.numpy())
        y_prob.append(probs.cpu().numpy())

    return np.concatenate(y_true), np.concatenate(y_pred), np.concatenate(y_prob)


# ======================== 训练主循环 ========================


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    num_epochs: int = 100,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-4,
    early_stopping_patience: int = 15,
    lr_scheduler_factor: float = 0.5,
    lr_scheduler_patience: int = 5,
    device: Optional[torch.device] = None,
    model_save_path: Optional[str] = None,
    class_weights: Optional[torch.Tensor] = None,
    verbose: bool = True,
) -> Dict[str, list]:
    """
    完整的模型训练流程。

    功能:
    - 自动早停（验证损失不改善时停止）
    - 学习率自适应衰减
    - 自动保存最优模型
    - 记录完整训练历史

    返回:
        history: 包含 train_loss, val_loss, train_acc, val_acc 列表的字典
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Safe device transfer with CPU fallback
    try:
        model = model.to(device)
    except Exception as e:
        print(f"[!] GPU transfer failed ({e}), falling back to CPU")
        device = torch.device("cpu")
        model = model.to(device)

    # 损失函数：支持类别权重以处理样本不平衡
    if class_weights is not None:
        class_weights = class_weights.to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    # 优化器
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

    # 学习率调度器
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=lr_scheduler_factor,
        patience=lr_scheduler_patience,
    )

    # 训练状态
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": [], "lr": []}
    best_val_loss = float("inf")
    best_state = None
    best_epoch = 0
    wait = 0
    start_time = time.time()

    if verbose:
        total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"{'='*60}")
        print(f"[START] Training on {device} | Trainable params: {total_params:,}")
        print(f"{'='*60}")

    for epoch in range(1, num_epochs + 1):
        # 训练一轮
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        # 验证
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        # 更新学习率
        scheduler.step(val_loss)

        current_lr = optimizer.param_groups[0]["lr"]
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)
        history["lr"].append(current_lr)

        # 早停判断
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            wait = 0

            if model_save_path:
                torch.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": best_state,
                        "optimizer_state_dict": optimizer.state_dict(),
                        "val_loss": val_loss,
                        "val_acc": val_acc,
                        "history": history,
                    },
                    model_save_path,
                )
        else:
            wait += 1

        if verbose:
            early_stop_marker = " [...]" if wait > 0 else ""
            best_marker = " *" if wait == 0 else ""
            print(
                f"Epoch {epoch:3d}/{num_epochs} | "
                f"train_loss: {train_loss:.4f} | train_acc: {train_acc:.4f} | "
                f"val_loss: {val_loss:.4f}{best_marker} | val_acc: {val_acc:.4f} | "
                f"lr: {current_lr:.2e}{early_stop_marker}"
            )

        if wait >= early_stopping_patience:
            if verbose:
                print(f"[T] Early stopping at epoch {epoch}. Best: epoch {best_epoch}, val_loss: {best_val_loss:.4f}")
            break

    # 恢复最优模型
    if best_state is not None:
        model.load_state_dict(best_state)

    elapsed = time.time() - start_time
    if verbose:
        print(f"{'='*60}")
        print(f"[OK] 训练完成 | 耗时: {elapsed:.0f}s | 最佳轮次: {best_epoch}")
        print(f"   最佳验证损失: {best_val_loss:.4f} | 最佳验证准确率: {history['val_acc'][best_epoch - 1]:.4f}")
        print(f"{'='*60}")

    return history
