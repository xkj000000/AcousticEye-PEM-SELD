"""
MIMII DG 改进训练脚本 — 解决类别不平衡问题
===========================================
问题: Normal 类 22,800 样本 vs 故障类各 5,700 (4:1 不平衡)
结果: Normal 类准确率仅 7.9%，但故障类 61-97%

修复策略:
1. 降采样 Normal 类使其与故障类数量一致
2. 使用类别权重平衡损失函数
3. 更多 epoch (50) 收敛到更优解
"""

import sys
import time
import os
from pathlib import Path

os.environ['PYTHONUNBUFFERED'] = '1'

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler

sys.path.insert(0, str(Path(__file__).parent))

from config import INDUSTRIAL_NOISE_DIR, MODEL_SAVE_DIR, RANDOM_SEED
from config import DATASET_ROOT
from models.cnn_lstm import ConvLSTMClassifier, BiLSTMConvLSTMClassifier, CNNClassifier
from train import train_model, evaluate, predict
from mimii_dg_data import MIMIIDGDataset


def balanced_subset(dataset, samples_per_class=3000, seed=42):
    """
    从每个类别中取相同数量的样本，确保类别平衡。

    对于 MIMII DG: 5 类 × 3000 = 15,000 样本 (随机: 20% = 3000)
    """
    labels = dataset.labels
    indices = []
    rng = np.random.RandomState(seed)

    for c in np.unique(labels):
        c_idx = np.where(labels == c)[0]
        n = min(samples_per_class, len(c_idx))
        sampled = rng.choice(c_idx, n, replace=False)
        indices.extend(sampled.tolist())

    rng.shuffle(indices)
    print(f"  Balanced subset: {len(indices)} samples ({samples_per_class} per class)")
    for c in np.unique(labels):
        n_c = sum(1 for i in indices if labels[i] == c)
        print(f"    Class {c}: {n_c} samples")

    return Subset(dataset, indices)


def main():
    device = torch.device("cpu")
    print(f"Device: {device}")

    MIMII_DG_DIR = Path(str(DATASET_ROOT / "MIMII_DG"))

    # 加载噪声（可选）
    noise_data = None
    if INDUSTRIAL_NOISE_DIR.exists():
        from air_compressor_data import load_noise_signals
        print("[Noise] Loading industrial noise...")
        noise_data = load_noise_signals(str(INDUSTRIAL_NOISE_DIR), 16000)

    print("\n" + "=" * 60)
    print("MIMII DG — Improved Training (Balanced + 50 epochs)")
    print("=" * 60)

    full_dataset = MIMIIDGDataset(
        data_dir=str(MIMII_DG_DIR),
        sample_rate=16000, segment_duration=1.0, hop_duration=0.5,
        n_fft=512, hop_length=256, n_mels=64,
        augment=True, noise_data=noise_data,
    )

    # 每个类别取相同数量
    subset = balanced_subset(full_dataset, samples_per_class=3000, seed=RANDOM_SEED)

    # 划分 train/val/test
    total = len(subset)
    n_train = int(total * 0.7)
    n_val = int(total * 0.15)

    idx = list(range(total))
    rng = np.random.RandomState(RANDOM_SEED)
    rng.shuffle(idx)

    train_ds = Subset(subset, idx[:n_train])
    val_ds = Subset(subset, idx[n_train:n_train + n_val])
    test_ds = Subset(subset, idx[n_train + n_val:])

    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False)

    print(f"\nSplit: {len(train_ds)} train | {len(val_ds)} val | {len(test_ds)} test")

    # 由于数据已经平衡，使用均匀权重
    class_weights = torch.ones(5)

    results = {}
    model_configs = {
        "ConvLSTM": ConvLSTMClassifier(
            input_channels=1, n_mels=64,
            cnn_channels=[16, 32, 64], cnn_kernel_sizes=[7, 5, 3],
            lstm_hidden_size=64, lstm_num_layers=2,
            fc_hidden_size=128, num_classes=5,
        ),
        "BiLSTM-ConvLSTM": BiLSTMConvLSTMClassifier(
            input_channels=1, n_mels=64,
            cnn_channels=[16, 32, 64], cnn_kernel_sizes=[7, 5, 3],
            lstm_hidden_size=64, lstm_num_layers=2,
            fc_hidden_size=128, num_classes=5,
        ),
        "Deep-CNN": CNNClassifier(
            input_channels=1, n_mels=64, num_classes=5,
        ),
    }

    for model_name, model in model_configs.items():
        params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"\n{'#' * 50}")
        print(f"#  {model_name} ({params:,} params)")
        print(f"{'#' * 50}")

        save_path = str(MODEL_SAVE_DIR / f"mimii_dg_{model_name.lower().replace(' ', '_')}_v2.pt")

        t0 = time.time()
        history = train_model(
            model=model, train_loader=train_loader, val_loader=val_loader,
            num_epochs=50, learning_rate=1e-3, weight_decay=1e-4,
            early_stopping_patience=12, lr_scheduler_factor=0.5,
            lr_scheduler_patience=5, device=device,
            model_save_path=save_path,
            class_weights=class_weights, verbose=True,
        )
        train_time = time.time() - t0

        criterion = nn.CrossEntropyLoss()
        test_loss, test_acc = evaluate(model, test_loader, criterion, device)
        y_true, y_pred, _ = predict(model, test_loader, device)

        best_val = max(history["val_acc"])
        best_epoch = history["val_acc"].index(best_val) + 1
        results[model_name] = {
            "test_acc": test_acc, "train_time": train_time,
            "params": params, "best_val_acc": best_val,
            "best_epoch": best_epoch, "y_true": y_true, "y_pred": y_pred,
        }

        print(f"\n[OK] {model_name}: Test Acc = {test_acc:.2%} | "
              f"Best Val = {best_val:.2%} (epoch {best_epoch}) | Time = {train_time:.0f}s")

        for i, name in enumerate(MIMIIDGDataset.CLASS_NAMES):
            mask = y_true == i
            if mask.any():
                acc = (y_pred[mask] == i).mean()
                print(f"  {name:<20}: {acc:.2%} ({mask.sum()} samples)")

    # 汇总
    print(f"\n{'=' * 60}")
    print("MIMII DG — Improved Results Summary")
    print(f"{'=' * 60}")
    sorted_results = sorted(results.items(), key=lambda x: x[1]["test_acc"], reverse=True)
    for name, r in sorted_results:
        print(f"  {name:<20} Test: {r['test_acc']:.2%} | "
              f"Val: {r['best_val_acc']:.2%} | Time: {r['train_time']:.0f}s")

    best_name, best = sorted_results[0]
    print(f"\n[Best] {best_name}: {best['test_acc']:.2%} (epoch {best['best_epoch']})")

    return results


if __name__ == "__main__":
    main()
