"""
极速训练脚本 — 验证数据管道 + 快速基准测试
===========================================
使用极小子集 (10%), 少量 epoch (15), 单模型。
目的: 验证新数据集的端到端训练流程，获取初步准确率指标。
完整训练请用 train_new_datasets.py 在有 GPU 的环境运行。
"""

import sys
import time
import os
from pathlib import Path

# 强制无缓冲输出
os.environ['PYTHONUNBUFFERED'] = '1'
sys.stdout.reconfigure(line_buffering=True) if hasattr(sys.stdout, 'reconfigure') else None

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, str(Path(__file__).parent))

from config import INDUSTRIAL_NOISE_DIR, MODEL_SAVE_DIR, RANDOM_SEED
from config import DATASET_ROOT
from models.cnn_lstm import ConvLSTMClassifier, CNNClassifier
from train import train_model, evaluate, predict
from mimii_dg_data import MIMIIDGDataset, create_mimii_dataloaders
from gpla12_data import GPLA12Dataset, create_gpla12_dataloaders


def stratified_subset(dataset, fraction=0.1, seed=42):
    """分层抽样"""
    labels = dataset.labels
    indices = []
    for c in np.unique(labels):
        c_idx = np.where(labels == c)[0]
        n = max(4, int(len(c_idx) * fraction))
        sampled = np.random.RandomState(seed + c).choice(c_idx, n, replace=False)
        indices.extend(sampled.tolist())
    np.random.RandomState(seed).shuffle(indices)
    return Subset(dataset, indices)


def main():
    device = torch.device("cpu")
    print(f"Device: {device}")
    print(f"Seed: {RANDOM_SEED}")

    # ================================================================
    # MIMII DG — 极速训练 (10% subset, 15 epochs, ConvLSTM only)
    # ================================================================
    MIMII_DG_DIR = Path(str(DATASET_ROOT / "MIMII_DG"))

    print("\n" + "=" * 50)
    print("MIMII DG — Fast Training (10% subset, 15 epochs)")
    print("=" * 50)

    full_dataset = MIMIIDGDataset(
        data_dir=str(MIMII_DG_DIR),
        sample_rate=16000, segment_duration=1.0, hop_duration=0.5,
        n_fft=512, hop_length=256, n_mels=64,
        augment=True, noise_data=None,
    )

    # 极小子集
    subset = stratified_subset(full_dataset, fraction=0.1)
    total = len(subset)
    n_train = int(total * 0.7)
    n_val = int(total * 0.15)
    idx = list(range(total))
    np.random.RandomState(RANDOM_SEED).shuffle(idx)

    train_ds = Subset(subset, idx[:n_train])
    val_ds = Subset(subset, idx[n_train:n_train + n_val])
    test_ds = Subset(subset, idx[n_train + n_val:])

    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False)

    print(f"Samples: {n_train} train | {n_val} val | {len(test_ds)} test")

    # ConvLSTM only
    model = ConvLSTMClassifier(
        input_channels=1, n_mels=64,
        cnn_channels=[16, 32, 64], cnn_kernel_sizes=[7, 5, 3],
        lstm_hidden_size=64, lstm_num_layers=2,
        fc_hidden_size=128, num_classes=5,
    )
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model: ConvLSTM ({params:,} params)")

    class_weights = full_dataset.get_class_weights()

    t0 = time.time()
    history = train_model(
        model=model, train_loader=train_loader, val_loader=val_loader,
        num_epochs=15, learning_rate=1e-3, weight_decay=1e-4,
        early_stopping_patience=7, lr_scheduler_factor=0.5,
        lr_scheduler_patience=3, device=device,
        model_save_path=str(MODEL_SAVE_DIR / "mimii_dg_convlstm_fast.pt"),
        class_weights=class_weights, verbose=True,
    )
    train_time = time.time() - t0

    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
    test_loss, test_acc = evaluate(model, test_loader, criterion, device)
    y_true_test, y_pred_test, _ = predict(model, test_loader, device)

    best_val = max(history["val_acc"])
    print(f"\n[MIMII DG ConvLSTM] Test Acc: {test_acc:.2%} | Best Val: {best_val:.2%} | Time: {train_time:.0f}s")
    for i, name in enumerate(MIMIIDGDataset.CLASS_NAMES):
        mask = y_true_test == i
        if mask.any():
            print(f"  {name}: {(y_pred_test[mask] == i).mean():.2%}")

    # ================================================================
    # GPLA-12 — 极速训练 (全部数据, 30 epochs, ConvLSTM only)
    # ================================================================
    GPLA12_DIR = Path(str(DATASET_ROOT / "GPLA-12"))

    print("\n" + "=" * 50)
    print("GPLA-12 — Fast Training (full data, 30 epochs)")
    print("=" * 50)

    gpla_dataset = GPLA12Dataset(
        data_dir=str(GPLA12_DIR), version="v1", augment=True, n_mels=64,
    )

    gpla_train, gpla_val, gpla_test = create_gpla12_dataloaders(
        gpla_dataset, batch_size=16
    )

    model_gpla = ConvLSTMClassifier(
        input_channels=1, n_mels=64,
        cnn_channels=[16, 32, 64], cnn_kernel_sizes=[7, 5, 3],
        lstm_hidden_size=64, lstm_num_layers=2,
        fc_hidden_size=128, num_classes=12,
    )
    gpla_weights = gpla_dataset.get_class_weights()

    t0 = time.time()
    history_gpla = train_model(
        model=model_gpla, train_loader=gpla_train, val_loader=gpla_val,
        num_epochs=30, learning_rate=1e-3, weight_decay=1e-4,
        early_stopping_patience=10, lr_scheduler_factor=0.5,
        lr_scheduler_patience=5, device=device,
        model_save_path=str(MODEL_SAVE_DIR / "gpla12_convlstm_fast.pt"),
        class_weights=gpla_weights, verbose=True,
    )
    train_time_gpla = time.time() - t0

    criterion_gpla = nn.CrossEntropyLoss(weight=gpla_weights.to(device))
    test_loss_gpla, test_acc_gpla = evaluate(model_gpla, gpla_test, criterion_gpla, device)
    best_val_gpla = max(history_gpla["val_acc"])

    print(f"\n[GPLA-12 ConvLSTM] Test Acc: {test_acc_gpla:.2%} | Best Val: {best_val_gpla:.2%} | Time: {train_time_gpla:.0f}s")

    # ================================================================
    # FINAL SUMMARY
    # ================================================================
    print("\n" + "=" * 50)
    print("FINAL SUMMARY")
    print("=" * 50)
    print(f"MIMII DG (5-class):  ConvLSTM Test Acc = {test_acc:.2%}")
    print(f"GPLA-12 (12-class): ConvLSTM Test Acc = {test_acc_gpla:.2%}")
    print(f"\nModels saved to: {MODEL_SAVE_DIR}")


if __name__ == "__main__":
    # 强制 flush
    sys.stdout = open(sys.stdout.fileno(), 'w', buffering=1)
    main()
