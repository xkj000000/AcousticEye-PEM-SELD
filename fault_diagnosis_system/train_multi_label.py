"""
多标签并发故障诊断训练脚本
============================

核心变化（vs 单标签 train_unified_improved.py）：
  - 输出: Softmax → Sigmoid（每个类别独立二分类）
  - 损失: CrossEntropyLoss → BCEWithLogitsLoss (with pos_weight)
  - 评估: Accuracy → 每类 F1-score + Macro/Micro F1
  - 数据: 音频/信号叠加混合，70% 单标签 + 30% 多标签
  - 阈值: 验证集网格搜索每类最优阈值（不固定 0.5）
  - 课程学习: 前 N 个 epoch 只用单标签
  - Ensemble: Logit 空间平均 + 逐类阈值

设计要点（参考用户反馈）：
  1. RMS 等能量归一化 → α 控制 SNR (0.3~1.0)
  2. 物理合理的故障组合清单
  3. 标签为多热向量（并集）
  4. 每类独立阈值搜索
"""

import sys
import os
import time
import json
import copy
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from sklearn.metrics import f1_score, precision_score, recall_score, hamming_loss

sys.path.insert(0, str(Path(__file__).parent))

from config import (
    INDUSTRIAL_NOISE_DIR, MODEL_SAVE_DIR, RANDOM_SEED,
    AIRCOMPRESSOR_DATA_DIR, AIRCOMPRESSOR_CLASS_NAMES,
    AIRCOMPRESSOR_SAMPLE_RATE, AIRCOMPRESSOR_DURATION, AIRCOMPRESSOR_HOP_DURATION,
    AIRCOMPRESSOR_N_FFT, AIRCOMPRESSOR_HOP_LENGTH, AIRCOMPRESSOR_N_MELS,
)
from config import DATASET_ROOT
from models.cnn_lstm import CNNClassifier
from models.improved_conv_lstm import ImprovedConvLSTM
from data.multi_label_mixer import (
    create_multi_label_loaders, MultiLabelDataset,
    mix_audio_signals, mix_gpla12_signals, rms_normalize,
)

os.environ['PYTHONUNBUFFERED'] = '1'

# ======================== 数据集路径 ========================

MIMII_DG_DIR = str(DATASET_ROOT / "MIMII_DG")
DCASE2020_DIR = str(DATASET_ROOT / "This dataset is the development dataset for the DCASE 2020 Challenge Task 2 Unsupervised Detection of Anomalous Sounds for Machine Condition Monitoring")
GPLA12_DIR = str(DATASET_ROOT / "GPLA-12")
MAFAULDA_DIR = str(DATASET_ROOT / "MAFAULDA")
MIMII_DIR = str(DATASET_ROOT / "MIMII")

# ======================== 数据集配置 ========================
# 方案 B：去掉 Normal/Healthy 输出头，改用"全零标签→正常"的判定方式。
# class_names 只含故障类；negative_classes 是正常/健康类，作为全零负样本参与训练。

# AirCompressor 故障类（去掉 Healthy）
AIRCOMPRESSOR_FAULT_CLASSES = [c for c in AIRCOMPRESSOR_CLASS_NAMES if c != "Healthy"]

DATASET_CONFIGS = {
    "AirCompressor": {
        "class_names": AIRCOMPRESSOR_FAULT_CLASSES,   # 7 个故障类
        "negative_classes": ["Healthy"],               # 正常态 → 全零负样本
        "num_classes": 7,
        "data_dir": str(AIRCOMPRESSOR_DATA_DIR),
        "sample_rate": AIRCOMPRESSOR_SAMPLE_RATE,
        "n_mels": AIRCOMPRESSOR_N_MELS,
        "n_fft": AIRCOMPRESSOR_N_FFT,
        "hop_length": AIRCOMPRESSOR_HOP_LENGTH,
        "batch_size": 32,
        "epochs": 30,
        "curriculum_epochs": 8,
        "max_samples_per_class": 1500,
        "multi_label_ratio": 0.3,
    },
    "MIMII_DG": {
        "class_names": ["Valve_Fault", "Fan_Fault", "Bearing_Fault", "Gearbox_Fault"],
        "negative_classes": ["Normal"],
        "num_classes": 4,
        "data_dir": MIMII_DG_DIR,
        "sample_rate": 16000,
        "n_mels": 64,
        "n_fft": 512,
        "hop_length": 256,
        "batch_size": 32,
        "epochs": 35,
        "curriculum_epochs": 10,
        "max_samples_per_class": 2000,
        "multi_label_ratio": 0.3,
    },
    "DCASE2020": {
        "class_names": ["Valve_Fault", "Pump_Fault", "Fan_Fault"],
        "negative_classes": ["Normal"],
        "num_classes": 3,
        "data_dir": DCASE2020_DIR,
        "sample_rate": 16000,
        "n_mels": 64,
        "n_fft": 512,
        "hop_length": 256,
        "batch_size": 32,
        "epochs": 35,
        "curriculum_epochs": 10,
        "max_samples_per_class": 2000,
        "multi_label_ratio": 0.3,
    },
    "MAFAULDA": {
        "class_names": ["Imbalance", "Horizontal_Misalignment", "Vertical_Misalignment",
                        "Underhang_Bearing", "Overhang_Bearing"],
        "negative_classes": ["Normal"],
        "num_classes": 5,
        "data_dir": MAFAULDA_DIR,
        "sample_rate": 16000,
        "n_mels": 64,
        "n_fft": 512,
        "hop_length": 256,
        "batch_size": 32,
        "epochs": 35,
        "curriculum_epochs": 10,
        "max_samples_per_class": 2000,
        "multi_label_ratio": 0.3,
    },
    "MIMII": {
        "class_names": ["Valve_Fault", "Fan_Fault", "Pump_Fault"],
        "negative_classes": ["Normal"],
        "num_classes": 3,
        "data_dir": MIMII_DIR,
        "sample_rate": 16000,
        "n_mels": 64,
        "n_fft": 512,
        "hop_length": 256,
        "batch_size": 32,
        "epochs": 35,
        "curriculum_epochs": 10,
        "max_samples_per_class": 2000,
        "multi_label_ratio": 0.3,
    },
    # GPLA-12 已退出并发检测矩阵（12 类为泄漏工况/严重程度，非泄漏位置，
    # "两种泄漏类型并发"物理上不成立）。改为单标签泄漏类型识别，见 notebook。
}

# PEM 故障映射
PEM_FAULTS = {
    "氢气阀门故障":    ["AirCompressor.LIV", "AirCompressor.LOV", "AirCompressor.NRV",
                      "MIMII_DG.Valve_Fault", "DCASE2020.Valve_Fault", "MIMII.Valve_Fault"],
    "鼓风机/风扇故障":  ["MIMII_DG.Fan_Fault", "DCASE2020.Fan_Fault", "MAFAULDA.Imbalance",
                      "MIMII.Fan_Fault"],
    "水泵/流体管道故障": ["DCASE2020.Pump_Fault", "AirCompressor.Flywheel", "MIMII.Pump_Fault"],
    "旋转机械轴承故障": ["MIMII_DG.Bearing_Fault", "AirCompressor.Bearing",
                      "MAFAULDA.Underhang_Bearing", "MAFAULDA.Overhang_Bearing"],
    "传动/齿轮箱故障":  ["MIMII_DG.Gearbox_Fault", "AirCompressor.Riderbelt",
                      "MAFAULDA.Horizontal_Misalignment", "MAFAULDA.Vertical_Misalignment"],
    "活塞/压缩机故障":  ["AirCompressor.Piston"],
}


# ======================== 多标签评估工具 ========================


@torch.no_grad()
def predict_multi_label(model, loader, device):
    """收集多标签预测的 logits 和真实标签"""
    model.eval()
    all_logits, all_labels = [], []
    for bx, by in loader:
        bx, by = bx.to(device), by.to(device)
        logits = model(bx)
        all_logits.append(logits.cpu().numpy())
        all_labels.append(by.cpu().numpy())
    return np.concatenate(all_logits), np.concatenate(all_labels)


def find_best_thresholds(val_logits, val_labels, num_classes, search_range=None):
    """
    在验证集上为每个类别搜索最优阈值（最大化 F1）。

    Args:
        val_logits: (N, C) 模型输出 logits
        val_labels: (N, C) 真实多热标签
        num_classes: 类别数
        search_range: 搜索范围，默认 np.arange(0.1, 0.9, 0.05)

    Returns:
        best_thresholds: List[float] 每类最优阈值
        best_f1s: List[float] 每类最优 F1
    """
    if search_range is None:
        search_range = np.arange(0.1, 0.91, 0.05)

    val_probs = 1.0 / (1.0 + np.exp(-val_logits))  # sigmoid

    best_thresholds = []
    best_f1s = []

    for cls_idx in range(num_classes):
        best_f1, best_thresh = 0.0, 0.5
        y_true = val_labels[:, cls_idx].astype(int)

        if y_true.sum() == 0:
            # 该类别在验证集中无正样本 → 使用默认 0.5
            best_thresholds.append(0.5)
            best_f1s.append(0.0)
            continue

        for thresh in search_range:
            y_pred = (val_probs[:, cls_idx] >= thresh).astype(int)
            f1 = f1_score(y_true, y_pred, zero_division=0)
            if f1 > best_f1:
                best_f1 = f1
                best_thresh = thresh

        best_thresholds.append(float(best_thresh))
        best_f1s.append(float(best_f1))

    return best_thresholds, best_f1s


def evaluate_multi_label(logits, labels, thresholds):
    """
    多标签全面评估。

    Returns:
        dict with:
          - per_class_f1: 每类 F1
          - macro_f1: Macro-average F1
          - micro_f1: Micro-average F1
          - per_class_precision, per_class_recall
          - hamming_loss
          - subset_accuracy (exact match)
          - thresholds: 使用的阈值列表
    """
    probs = 1.0 / (1.0 + np.exp(-logits))
    preds = np.zeros_like(probs, dtype=int)

    for cls_idx, thresh in enumerate(thresholds):
        preds[:, cls_idx] = (probs[:, cls_idx] >= thresh).astype(int)

    # 每类 F1
    per_class_f1 = []
    per_class_precision = []
    per_class_recall = []
    for cls_idx in range(labels.shape[1]):
        f1 = f1_score(labels[:, cls_idx], preds[:, cls_idx], zero_division=0)
        prec = precision_score(labels[:, cls_idx], preds[:, cls_idx], zero_division=0)
        rec = recall_score(labels[:, cls_idx], preds[:, cls_idx], zero_division=0)
        per_class_f1.append(float(f1))
        per_class_precision.append(float(prec))
        per_class_recall.append(float(rec))

    # 聚合指标
    macro_f1 = float(f1_score(labels, preds, average='macro', zero_division=0))
    micro_f1 = float(f1_score(labels, preds, average='micro', zero_division=0))

    # 考虑样本不均衡的加权 F1
    weighted_f1 = float(f1_score(labels, preds, average='weighted', zero_division=0))

    # Hamming Loss（越低越好）
    hl = float(hamming_loss(labels, preds))

    # Subset Accuracy（完全匹配比例——严格指标）
    subset_acc = float(np.mean(np.all(labels == preds, axis=1)))

    return {
        "per_class_f1": per_class_f1,
        "macro_f1": macro_f1,
        "micro_f1": micro_f1,
        "weighted_f1": weighted_f1,
        "per_class_precision": per_class_precision,
        "per_class_recall": per_class_recall,
        "hamming_loss": hl,
        "subset_accuracy": subset_acc,
        "thresholds": [float(t) for t in thresholds],
    }


# ======================== 多标签训练 ========================


class FocalLoss(nn.Module):
    """多标签 Focal Loss（二元交叉熵 + 难样本权重）。

    - gamma: 聚焦参数。多标签场景正样本本就少，用 gamma=1.5 比 2.0 更稳，
      避免过度压制已分对的简单负样本导致召回率下降。
    - alpha: 每类 pos_weight（shape: (num_classes,)），只作用于正样本
      （targets==1），负样本权重为 1。与 BCEWithLogitsLoss 的 pos_weight 语义一致，
      用 sqrt(neg/pos) 缩放避免精确率掉太多。
    """
    def __init__(self, alpha=None, gamma=1.5, reduction='mean'):
        super().__init__()
        self.alpha = alpha      # shape: (num_classes,)
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, logits, targets):
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
        p_t = torch.exp(-bce)                    # 模型对正确类的置信度
        focal_weight = (1 - p_t) ** self.gamma

        if self.alpha is not None:
            alpha_t = self.alpha.unsqueeze(0).expand_as(targets)
            alpha_t = torch.where(targets == 1, alpha_t, torch.ones_like(alpha_t))
            loss = alpha_t * focal_weight * bce
        else:
            loss = focal_weight * bce

        return loss.mean() if self.reduction == 'mean' else loss.sum()


def train_multi_label_epoch(model, loader, criterion, optimizer, device):
    """一个 epoch 的多标签训练"""
    model.train()
    total_loss = 0.0
    for bx, by in loader:
        bx, by = bx.to(device), by.to(device)
        optimizer.zero_grad()
        logits = model(bx)
        loss = criterion(logits, by)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * bx.size(0)
    return total_loss / len(loader.dataset)


@torch.no_grad()
def val_multi_label_epoch(model, loader, criterion, device):
    """一个 epoch 的多标签验证"""
    model.eval()
    total_loss = 0.0
    for bx, by in loader:
        bx, by = bx.to(device), by.to(device)
        logits = model(bx)
        loss = criterion(logits, by)
        total_loss += loss.item() * bx.size(0)
    return total_loss / len(loader.dataset)


def train_model_multi_label(
    model, train_loader, val_loader, full_dataset: MultiLabelDataset,
    num_epochs, num_classes, device,
    learning_rate=1e-3, weight_decay=1e-4,
    early_stopping_patience=15, lr_scheduler_factor=0.5, lr_scheduler_patience=5,
    curriculum_epochs=10, model_save_path=None, verbose=True, loss_type="bce",
    spec_augment=False,
):
    """
    多标签训练循环。

    Args:
        full_dataset: MultiLabelDataset，用于控制课程学习
        curriculum_epochs: 前 N 个 epoch 只用单标签
    """
    # pos_weight = sqrt(num_neg / num_pos) 平方根缩放
    # 直接用 neg/pos 比例过于激进（易掉精确率），sqrt 更温和。
    # 负样本（正常/健康）计入所有故障类的 num_neg，符合"正常=全零"语义。
    label_sum = np.zeros(num_classes, dtype=np.float64)
    for s in full_dataset.samples:
        label_sum += np.asarray(s["label"], dtype=np.float64)
    num_pos = label_sum
    num_neg = max(len(full_dataset.samples), 1) - num_pos
    pos_weight = torch.tensor(
        np.sqrt(num_neg / np.maximum(num_pos, 1.0)),
        dtype=torch.float32, device=device,
    )
    if loss_type == "focal":
        criterion = FocalLoss(alpha=pos_weight, gamma=1.5, reduction='mean')
        if verbose:
            print(f"  FocalLoss(gamma=1.5), alpha(sqrt pos_weight): {[f'{w:.2f}' for w in pos_weight.cpu().numpy()]}")
    else:
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        if verbose:
            print(f"  pos_weight(sqrt): {[f'{w:.2f}' for w in pos_weight.cpu().numpy()]}")

    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=lr_scheduler_factor,
        patience=lr_scheduler_patience,
    )

    history = {"train_loss": [], "val_loss": [], "lr": []}
    best_val_loss = float("inf")
    best_state = None
    best_epoch = 0
    wait = 0
    start_time = time.time()

    if verbose:
        print(f"{'='*60}")
        print(f"[START] Multi-Label Training on {device} | Params: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
        print(f"  Curriculum: epochs 1-{curriculum_epochs} single-label only")
        print(f"{'='*60}")

    for epoch in range(1, num_epochs + 1):
        # === 课程学习：前 curriculum_epochs 个 epoch 只用单标签 ===
        in_curriculum = epoch <= curriculum_epochs
        if in_curriculum and not full_dataset.curriculum:
            full_dataset.set_curriculum(True)
            if verbose and epoch == 1:
                print(f"  [Curriculum] Single-label only phase (epoch 1-{curriculum_epochs})")
        elif not in_curriculum and full_dataset.curriculum:
            full_dataset.set_curriculum(False)
            if verbose:
                print(f"  [Curriculum] Mixing multi-label samples (epoch {curriculum_epochs+1}+)")

        # === SpecAugment：仅训练时启用，验证/测试关闭 ===
        if spec_augment:
            full_dataset.set_spec_augment(True)
        train_loss = train_multi_label_epoch(model, train_loader, criterion, optimizer, device)
        if spec_augment:
            full_dataset.set_spec_augment(False)
        val_loss = val_multi_label_epoch(model, val_loader, criterion, device)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["lr"].append(optimizer.param_groups[0]["lr"])

        scheduler.step(val_loss)

        # 早停
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            wait = 0
            if model_save_path:
                torch.save({
                    "epoch": epoch,
                    "model_state_dict": best_state,
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_loss": val_loss,
                    "history": history,
                }, model_save_path)
        else:
            wait += 1

        current_lr = optimizer.param_groups[0]["lr"]
        marker = " *" if val_loss == best_val_loss else ""
        curriculum_mark = " [C]" if in_curriculum else ""
        if verbose:
            print(f"Epoch {epoch:>4}/{num_epochs} | "
                  f"train_loss: {train_loss:.4f} | "
                  f"val_loss: {val_loss:.4f}{marker} | "
                  f"lr: {current_lr:.2e}{curriculum_mark}")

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
        print(f"[OK] Training complete | Time: {elapsed:.0f}s | Best epoch: {best_epoch}")
        print(f"     Best val_loss: {best_val_loss:.4f}")
        print(f"{'='*60}")

    return history


# ======================== 训练 + 评估单个数据集 ========================


def train_and_evaluate_multi_label(cfg_name, cfg, device, skip_training=False, loss_type="bce", learning_rate=None, use_delta=False, spec_augment=False):
    """
    对一个数据集执行完整的多标签训练+评估。

    返回:
        results: dict with model_name -> evaluation metrics
        thresholds: 每类的最优阈值
    """
    print(f"\n{'#'*70}")
    print(f"#  [{cfg_name}] Multi-Label — {cfg['num_classes']} classes")
    print(f"{'#'*70}")

    # === 加载多标签数据 ===
    print(f"\n[Loading] {cfg_name} multi-label data...")
    full_ds, train_loader, val_loader, test_loader = create_multi_label_loaders(
        dataset_name=cfg_name,
        class_names=cfg["class_names"],
        data_dir=cfg["data_dir"],
        batch_size=cfg["batch_size"],
        n_mels=cfg["n_mels"],
        n_fft=cfg["n_fft"],
        hop_length=cfg["hop_length"],
        sample_rate=cfg.get("sample_rate") or 16000,
        multi_label_ratio=cfg["multi_label_ratio"],
        max_samples_per_class=cfg["max_samples_per_class"],
        seed=RANDOM_SEED,
        negative_classes=cfg.get("negative_classes"),
        use_delta=use_delta,
        spec_augment=spec_augment,
    )

    # === 创建模型 ===
    input_channels = 3 if use_delta else 1
    print(f"\n[Model] Creating ImprovedConvLSTM...")
    model = ImprovedConvLSTM(
        input_channels=input_channels,
        n_mels=cfg["n_mels"],
        cnn2d_channels=[32, 64, 128],
        lstm_hidden_size=64,
        lstm_num_layers=2,
        lstm_dropout=0.3,
        fc_hidden_size=128,
        num_classes=cfg["num_classes"],
        classifier_dropout=0.3,
        attention_heads=4,
        use_se=True,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  [ImprovedConvLSTM] {n_params:,} params")

    # === 训练 ===
    if not skip_training:
        save_path = str(MODEL_SAVE_DIR / f"multilabel_{cfg_name.lower().replace(' ','_')}_improved.pt")
        train_model_multi_label(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            full_dataset=full_ds,
            num_epochs=cfg["epochs"],
            num_classes=cfg["num_classes"],
            device=device,
            learning_rate=learning_rate if learning_rate is not None else 1e-3,
            curriculum_epochs=cfg["curriculum_epochs"],
            model_save_path=save_path,
            verbose=True,
            loss_type=loss_type,
            spec_augment=spec_augment,
        )
    else:
        # 加载已有 checkpoint
        save_path = str(MODEL_SAVE_DIR / f"multilabel_{cfg_name.lower().replace(' ','_')}_improved.pt")
        ckpt = torch.load(save_path, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        print(f"  [Loaded] {save_path}")

    # === 验证集上搜索最优阈值 ===
    print(f"\n[Threshold Search] Grid search per-class thresholds...")
    val_logits, val_labels = predict_multi_label(model, val_loader, device)
    thresholds, val_f1s = find_best_thresholds(val_logits, val_labels, cfg["num_classes"])

    for i, (thresh, f1) in enumerate(zip(thresholds, val_f1s)):
        print(f"  {cfg['class_names'][i]:<20}: threshold={thresh:.2f}, F1={f1:.3f}")

    # === 测试集评估 ===
    print(f"\n[Evaluation] Test set...")
    test_logits, test_labels = predict_multi_label(model, test_loader, device)
    improved_results = evaluate_multi_label(test_logits, test_labels, thresholds)

    print(f"  Macro F1:  {improved_results['macro_f1']:.4f}")
    print(f"  Micro F1:  {improved_results['micro_f1']:.4f}")
    print(f"  Weighted F1: {improved_results['weighted_f1']:.4f}")
    print(f"  Hamming Loss: {improved_results['hamming_loss']:.4f}")
    print(f"  Subset Accuracy: {improved_results['subset_accuracy']:.2%}")

    # 每类 F1
    print(f"\n  Per-class F1:")
    for i, name in enumerate(cfg["class_names"]):
        print(f"    {name:<25}: F1={improved_results['per_class_f1'][i]:.3f}  "
              f"(P={improved_results['per_class_precision'][i]:.3f}, "
              f"R={improved_results['per_class_recall'][i]:.3f})")

    # === Deep-CNN 对比 ===
    print(f"\n[Deep-CNN Baseline] Training...")
    deep_cnn = CNNClassifier(
        input_channels=input_channels, n_mels=cfg["n_mels"],
        num_classes=cfg["num_classes"],
    ).to(device)

    dc_save_path = str(MODEL_SAVE_DIR / f"multilabel_{cfg_name.lower().replace(' ','_')}_deepcnn.pt")

    if not skip_training:
        train_model_multi_label(
            model=deep_cnn,
            train_loader=train_loader,
            val_loader=val_loader,
            full_dataset=full_ds,
            num_epochs=cfg["epochs"],
            num_classes=cfg["num_classes"],
            device=device,
            learning_rate=learning_rate if learning_rate is not None else 1e-3,
            curriculum_epochs=cfg["curriculum_epochs"],
            model_save_path=dc_save_path,
            verbose=True,
            loss_type=loss_type,
            spec_augment=spec_augment,
        )

    dc_val_logits, dc_val_labels = predict_multi_label(deep_cnn, val_loader, device)
    dc_thresholds, _ = find_best_thresholds(dc_val_logits, dc_val_labels, cfg["num_classes"])

    dc_test_logits, dc_test_labels = predict_multi_label(deep_cnn, test_loader, device)
    dc_results = evaluate_multi_label(dc_test_logits, dc_test_labels, dc_thresholds)

    print(f"  Deep-CNN Macro F1: {dc_results['macro_f1']:.4f}")
    print(f"  Deep-CNN Micro F1: {dc_results['micro_f1']:.4f}")

    # === Ensemble (Logit 空间平均) ===
    print(f"\n[Ensemble] Logit-space averaging...")

    # 验证集上 ensemble 阈值
    en_val_logits = (val_logits + dc_val_logits) / 2.0
    en_thresholds, _ = find_best_thresholds(en_val_logits, val_labels, cfg["num_classes"])

    # 测试集
    en_test_logits = (test_logits + dc_test_logits) / 2.0
    en_results = evaluate_multi_label(en_test_logits, test_labels, en_thresholds)

    print(f"  Ensemble Macro F1:  {en_results['macro_f1']:.4f}")
    print(f"  Ensemble Micro F1:  {en_results['micro_f1']:.4f}")
    print(f"  Ensemble Weighted F1: {en_results['weighted_f1']:.4f}")

    # === 模型一致性分析 ===
    improved_probs = 1.0 / (1.0 + np.exp(-test_logits))
    dc_probs = 1.0 / (1.0 + np.exp(-dc_test_logits))
    improved_preds = (improved_probs >= np.array(thresholds)).astype(int)
    dc_preds = (dc_probs >= np.array(dc_thresholds)).astype(int)

    agreement = np.mean(improved_preds == dc_preds)
    disagreement_rate = 1.0 - agreement
    print(f"\n  Model Agreement: {agreement:.2%}")
    print(f"  Disagreement Rate: {disagreement_rate:.2%}")
    if disagreement_rate > 0.10:
        print(f"  → Ensemble likely beneficial (models disagree on >10% of predictions)")
    else:
        print(f"  → Ensemble may have limited benefit (high agreement)")

    return {
        "dataset": cfg_name,
        "num_classes": cfg["num_classes"],
        "class_names": cfg["class_names"],
        "ImprovedConvLSTM": {
            "macro_f1": improved_results["macro_f1"],
            "micro_f1": improved_results["micro_f1"],
            "weighted_f1": improved_results["weighted_f1"],
            "hamming_loss": improved_results["hamming_loss"],
            "subset_accuracy": improved_results["subset_accuracy"],
            "per_class_f1": improved_results["per_class_f1"],
            "per_class_precision": improved_results["per_class_precision"],
            "per_class_recall": improved_results["per_class_recall"],
            "thresholds": thresholds,
            "n_params": n_params,
        },
        "Deep-CNN": {
            "macro_f1": dc_results["macro_f1"],
            "micro_f1": dc_results["micro_f1"],
            "weighted_f1": dc_results["weighted_f1"],
            "hamming_loss": dc_results["hamming_loss"],
            "subset_accuracy": dc_results["subset_accuracy"],
            "per_class_f1": dc_results["per_class_f1"],
            "thresholds": dc_thresholds,
        },
        "Ensemble": {
            "macro_f1": en_results["macro_f1"],
            "micro_f1": en_results["micro_f1"],
            "weighted_f1": en_results["weighted_f1"],
            "hamming_loss": en_results["hamming_loss"],
            "subset_accuracy": en_results["subset_accuracy"],
            "per_class_f1": en_results["per_class_f1"],
            "thresholds": en_thresholds,
        },
        "agreement": float(agreement),
        "disagreement_rate": float(disagreement_rate),
    }


# ======================== 主函数 ========================

def main():
    import argparse
    parser = argparse.ArgumentParser(description="Multi-label concurrent fault detection training")
    parser.add_argument("--loss", choices=["bce", "focal"], default="bce",
                        help="损失函数：bce=BCEWithLogitsLoss, focal=FocalLoss(gamma=1.5)")
    parser.add_argument("--datasets", nargs="*", default=None,
                        help="仅训练指定数据集（默认全部），如 --datasets MIMII_DG DCASE2020")
    parser.add_argument("--lr", type=float, default=None,
                        help="初始学习率（Focal Loss 建议 7e-4）")
    parser.add_argument("--epochs", type=int, default=None,
                        help="覆盖每个数据集的 epoch 数（试跑可用较小值）")
    parser.add_argument("--delta", action="store_true",
                        help="方案 A：叠加 delta/delta-delta 三通道特征（input 1→3 通道）")
    parser.add_argument("--spec-augment", action="store_true",
                        help="方案 B：SpecAugment 时频掩蔽数据增强（频率≤15%、时间≤10%，仅训练时）")
    parser.add_argument("--results-tag", type=str, default=None,
                        help="结果文件后缀（写到 multilabel_results_<tag>.json，避免覆盖主结果）")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"{'='*70}")
    print(f"Multi-Label Fault Diagnosis — Concurrent Fault Detection")
    print(f"Device: {device}")
    print(f"Architecture: Sigmoid + {'FocalLoss(gamma=1.5)' if args.loss == 'focal' else 'BCEWithLogitsLoss'} + Per-Class F1")
    print(f"Feature: {'3ch Mel+delta+delta2' if args.delta else '1ch Mel'} | Data: 70% single + 30% multi (physics mixing)")
    print(f"Augmentation: {'SpecAugment (freq≤15%, time≤10%)' if args.spec_augment else 'None'}")
    print(f"{'='*70}")

    all_results = {}

    run_configs = args.datasets if args.datasets else list(DATASET_CONFIGS.keys())
    for cfg_name in run_configs:
        if cfg_name not in DATASET_CONFIGS:
            print(f"[WARN] Unknown dataset '{cfg_name}', skipped. Available: {list(DATASET_CONFIGS.keys())}")
            continue
        cfg = DATASET_CONFIGS[cfg_name]
        if args.epochs is not None:
            cfg = dict(cfg)
            cfg["epochs"] = args.epochs
        results = train_and_evaluate_multi_label(
            cfg_name, cfg, device, skip_training=False,
            loss_type=args.loss, learning_rate=args.lr,
            use_delta=args.delta,
            spec_augment=args.spec_augment,
        )
        all_results[cfg_name] = results

    # ======================== 最终汇总 ========================
    print(f"\n{'='*80}")
    print(f"MULTI-LABEL FINAL SUMMARY — All Datasets")
    print(f"{'='*80}")

    print(f"\n{'Dataset':<18} {'Model':<22} {'Macro F1':>10} {'Micro F1':>10} {'Weight F1':>10} {'Subset Acc':>10}")
    print("-" * 85)

    for cfg_name in DATASET_CONFIGS:
        if cfg_name in all_results:
            r = all_results[cfg_name]
            for model_name in ["ImprovedConvLSTM", "Deep-CNN", "Ensemble"]:
                if model_name in r:
                    m = r[model_name]
                    print(f"{cfg_name:<18} {model_name:<22} "
                          f"{m['macro_f1']:>9.2%} {m['micro_f1']:>9.2%} "
                          f"{m['weighted_f1']:>9.2%} {m['subset_accuracy']:>9.2%}")

    # ======================== PEM 多故障覆盖矩阵 ========================
    print(f"\n{'='*80}")
    print(f"PEM MULTI-FAULT COVERAGE MATRIX (Multi-Label)")
    print(f"{'='*80}")

    print(f"\n{'PEM Fault Type':<24} {'Best F1 Source':<48} {'F1':>8}  Bar")
    print("-" * 95)

    coverages = []
    for pem_name, sources in PEM_FAULTS.items():
        best_f1, best_src = 0.0, ""
        for src in sources:
            ds_name, cls_name = src.split(".", 1)
            if ds_name in all_results:
                for model_name in ["ImprovedConvLSTM", "Deep-CNN", "Ensemble"]:
                    if model_name in all_results[ds_name]:
                        r = all_results[ds_name][model_name]
                        if cls_name == "*":
                            f1_val = r["macro_f1"]
                        else:
                            try:
                                cls_idx = DATASET_CONFIGS[ds_name]["class_names"].index(cls_name)
                                f1_val = r["per_class_f1"][cls_idx]
                            except (ValueError, IndexError):
                                f1_val = 0.0
                        if f1_val > best_f1:
                            best_f1 = f1_val
                            best_src = f"{ds_name}/{cls_name} ({model_name})"

        bar = "#" * int(best_f1 * 25) + "-" * (25 - int(best_f1 * 25))
        status = "[PASS]" if best_f1 >= 0.90 else "[OK]" if best_f1 >= 0.75 else "[WIP]"
        print(f"{pem_name:<24} {best_src:<48} {best_f1:>7.1%}  {bar}  {status}")
        coverages.append((pem_name, best_f1, best_src, status))

    avg_f1 = sum(c[1] for c in coverages) / len(coverages)
    n_pass = sum(1 for c in coverages if "PASS" in c[3])
    print(f"\n{'─' * 80}")
    print(f"  Average F1: {avg_f1:.1%}  |  PASS: {n_pass}/{len(coverages)}  |  "
          f"{'[ACHIEVED]' if avg_f1 >= 0.90 else '[PARTIAL]'}")

    # 保存
    if args.results_tag:
        results_path = MODEL_SAVE_DIR / f"multilabel_results_{args.results_tag}.json"
    else:
        results_path = MODEL_SAVE_DIR / "multilabel_results.json"
    clean_results = {}
    for ds_name, r in all_results.items():
        clean_results[ds_name] = {}
        for mn, mr in r.items():
            if isinstance(mr, dict) and "macro_f1" in mr:
                clean_results[ds_name][mn] = {
                    k: v for k, v in mr.items()
                    if isinstance(v, (str, int, float, list, bool, type(None)))
                }
            else:
                clean_results[ds_name][mn] = mr

    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(clean_results, f, indent=2, ensure_ascii=False)
    print(f"\n[OK] Results saved to: {results_path}")
    print(f"[DONE] Multi-label training complete!")

    return all_results


if __name__ == "__main__":
    main()
