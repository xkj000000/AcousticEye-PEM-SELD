"""
快速训练脚本 — 数据子集 + 精简 Epoch
=====================================
使用数据子集快速验证 MIMII DG 和 GPLA-12 数据集上的模型性能。
完整训练请运行 train_new_datasets.py。
"""

import sys
import time
from pathlib import Path
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, str(Path(__file__).parent))

from config import INDUSTRIAL_NOISE_DIR, MODEL_SAVE_DIR, RANDOM_SEED
from config import DATASET_ROOT
from models.cnn_lstm import (
    ConvLSTMClassifier, BiLSTMConvLSTMClassifier, CNNClassifier,
)
from train import train_model, evaluate, predict
from mimii_dg_data import MIMIIDGDataset


def stratified_subset(dataset, fraction: float = 0.3, seed: int = 42):
    """从数据集中分层抽样，保持类别比例"""
    labels = dataset.labels
    n_classes = len(np.unique(labels))

    indices = []
    for c in range(n_classes):
        c_indices = np.where(labels == c)[0]
        n_sample = max(2, int(len(c_indices) * fraction))
        rng = np.random.RandomState(seed + c)
        sampled = rng.choice(c_indices, n_sample, replace=False)
        indices.extend(sampled.tolist())

    rng = np.random.RandomState(seed)
    rng.shuffle(indices)
    return Subset(dataset, indices)


def get_device():
    if torch.cuda.is_available():
        print(f"[GPU] {torch.cuda.get_device_name(0)}")
        return torch.device("cuda")
    print("[CPU] Using CPU")
    return torch.device("cpu")


def main():
    device = get_device()
    print(f"[Seed] {RANDOM_SEED}")

    # ================================================================
    # MIMII DG — Quick Train (30% data, 30 epochs)
    # ================================================================
    MIMII_DG_DIR = Path(
        str(DATASET_ROOT / "MIMII_DG")
    )

    print(f"\n{'='*60}")
    print("MIMII DG — Quick Training (30% subset, 30 epochs)")
    print(f"{'='*60}")

    noise_data = None
    if INDUSTRIAL_NOISE_DIR.exists():
        from air_compressor_data import load_noise_signals
        print("[Noise] Loading industrial noise...")
        noise_data = load_noise_signals(str(INDUSTRIAL_NOISE_DIR), 16000)

    full_dataset = MIMIIDGDataset(
        data_dir=str(MIMII_DG_DIR),
        sample_rate=16000,
        segment_duration=1.0,
        hop_duration=0.5,  # 0.5s hop = 19 segments per 10s file
        n_fft=512,
        hop_length=256,
        n_mels=64,
        augment=True,
        noise_data=noise_data,
    )

    # 分层抽样 30%
    mimii_subset = stratified_subset(full_dataset, fraction=0.3)
    print(f"[MIMII DG] Full: {len(full_dataset)} → Subset: {len(mimii_subset)}")

    # 手动划分 (使用 Subset 不能用 random_split)
    total = len(mimii_subset)
    n_train = int(total * 0.7)
    n_val = int(total * 0.15)

    indices = list(range(total))
    rng = np.random.RandomState(RANDOM_SEED)
    rng.shuffle(indices)

    train_idx = indices[:n_train]
    val_idx = indices[n_train:n_train + n_val]
    test_idx = indices[n_train + n_val:]

    train_ds = Subset(mimii_subset, train_idx)
    val_ds = Subset(mimii_subset, val_idx)
    test_ds = Subset(mimii_subset, test_idx)

    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=0)

    print(f"  Train: {len(train_ds)} | Val: {len(val_ds)} | Test: {len(test_ds)}")

    mimii_results = {}
    models_to_train = {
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

    class_weights = full_dataset.get_class_weights()

    for model_name, model in models_to_train.items():
        params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"\n{'#'*50}")
        print(f"#  [MIMII DG] {model_name} ({params:,} params)")
        print(f"{'#'*50}")

        save_path = str(MODEL_SAVE_DIR / f"mimii_dg_{model_name.lower().replace(' ', '_')}_quick.pt")

        t0 = time.time()
        history = train_model(
            model=model, train_loader=train_loader, val_loader=val_loader,
            num_epochs=30, learning_rate=1e-3, weight_decay=1e-4,
            early_stopping_patience=10, lr_scheduler_factor=0.5,
            lr_scheduler_patience=5, device=device,
            model_save_path=save_path,
            class_weights=class_weights, verbose=True,
        )
        train_time = time.time() - t0

        criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
        test_loss, test_acc = evaluate(model, test_loader, criterion, device)
        y_true, y_pred, _ = predict(model, test_loader, device)

        best_val = max(history["val_acc"])
        print(f"  [OK] Test Acc: {test_acc:.2%} | Best Val: {best_val:.2%} | Time: {train_time:.0f}s")

        # 各类别准确率
        for i, name in enumerate(MIMIIDGDataset.CLASS_NAMES):
            mask = y_true == i
            if mask.any():
                acc = (y_pred[mask] == i).mean()
                print(f"    {name}: {acc:.2%} ({mask.sum()} samples)")

        mimii_results[model_name] = {
            "test_acc": test_acc, "train_time": train_time,
            "params": params, "best_val_acc": best_val,
        }

    # 汇总
    print(f"\n{'='*60}")
    print("MIMII DG — Quick Results")
    print(f"{'='*60}")
    for name, r in sorted(mimii_results.items(), key=lambda x: x[1]["test_acc"], reverse=True):
        print(f"  {name:<20} Test Acc: {r['test_acc']:.2%} | "
              f"Val Acc: {r['best_val_acc']:.2%} | Time: {r['train_time']:.0f}s")

    # ================================================================
    # GPLA-12 (小数据集直接用全部数据)
    # ================================================================
    GPLA12_DIR = Path(
        str(DATASET_ROOT / "GPLA-12")
    )

    print(f"\n{'='*60}")
    print("GPLA-12 — Training (full data, 80 epochs)")
    print(f"{'='*60}")

    from gpla12_data import GPLA12Dataset, create_gpla12_dataloaders

    gpla12_dataset = GPLA12Dataset(
        data_dir=str(GPLA12_DIR), version="v1",
        augment=True, n_mels=64,
    )

    gpla_train, gpla_val, gpla_test = create_gpla12_dataloaders(
        gpla12_dataset, batch_size=16
    )

    gpla12_results = {}
    gpla_models = {
        "ConvLSTM": ConvLSTMClassifier(
            input_channels=1, n_mels=64,
            cnn_channels=[16, 32, 64], cnn_kernel_sizes=[7, 5, 3],
            lstm_hidden_size=64, lstm_num_layers=2,
            fc_hidden_size=128, num_classes=12,
        ),
        "BiLSTM-ConvLSTM": BiLSTMConvLSTMClassifier(
            input_channels=1, n_mels=64,
            cnn_channels=[16, 32, 64], cnn_kernel_sizes=[7, 5, 3],
            lstm_hidden_size=64, lstm_num_layers=2,
            fc_hidden_size=128, num_classes=12,
        ),
        "Deep-CNN": CNNClassifier(
            input_channels=1, n_mels=64, num_classes=12,
        ),
    }

    gpla_weights = gpla12_dataset.get_class_weights()

    for model_name, model in gpla_models.items():
        params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"\n{'#'*50}")
        print(f"#  [GPLA-12] {model_name} ({params:,} params)")
        print(f"{'#'*50}")

        save_path = str(MODEL_SAVE_DIR / f"gpla12_{model_name.lower().replace(' ', '_')}_quick.pt")

        t0 = time.time()
        history = train_model(
            model=model, train_loader=gpla_train, val_loader=gpla_val,
            num_epochs=80, learning_rate=1e-3, weight_decay=1e-4,
            early_stopping_patience=20, lr_scheduler_factor=0.5,
            lr_scheduler_patience=8, device=device,
            model_save_path=save_path,
            class_weights=gpla_weights, verbose=True,
        )
        train_time = time.time() - t0

        criterion = nn.CrossEntropyLoss(weight=gpla_weights.to(device))
        test_loss, test_acc = evaluate(model, gpla_test, criterion, device)

        best_val = max(history["val_acc"])
        print(f"  [OK] Test Acc: {test_acc:.2%} | Best Val: {best_val:.2%} | Time: {train_time:.0f}s")

        gpla12_results[model_name] = {
            "test_acc": test_acc, "train_time": train_time,
            "params": params, "best_val_acc": best_val,
        }

    # 汇总
    print(f"\n{'='*60}")
    print("GPLA-12 — Results")
    print(f"{'='*60}")
    for name, r in sorted(gpla12_results.items(), key=lambda x: x[1]["test_acc"], reverse=True):
        print(f"  {name:<20} Test Acc: {r['test_acc']:.2%} | "
              f"Val Acc: {r['best_val_acc']:.2%} | Time: {r['train_time']:.0f}s")

    # ================================================================
    # FINAL SUMMARY
    # ================================================================
    print(f"\n{'='*60}")
    print("FINAL SUMMARY")
    print(f"{'='*60}")
    print(f"\n{'Dataset':<20} {'Model':<18} {'Test Acc':>10}")
    print("-" * 50)
    best_mimii = max(mimii_results.items(), key=lambda x: x[1]["test_acc"])
    best_gpla = max(gpla12_results.items(), key=lambda x: x[1]["test_acc"])
    print(f"{'MIMII DG (5-class)':<20} {best_mimii[0]:<18} {best_mimii[1]['test_acc']:>9.2%}")
    print(f"{'GPLA-12 (12-class)':<20} {best_gpla[0]:<18} {best_gpla[1]['test_acc']:>9.2%}")

    return mimii_results, gpla12_results


if __name__ == "__main__":
    main()
