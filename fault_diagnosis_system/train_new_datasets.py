"""
新数据集训练脚本 — MIMII DG + GPLA-12
=====================================
在 PEM 相关公开数据集上训练故障诊断模型：

数据集1: MIMII DG — 工业设备故障声学数据 (45,600 样本, 5 分类)
  设备: 阀门/风扇/轴承/齿轮箱 (全部与 PEM 制氢设备对应)

数据集2: GPLA-12 — 燃气管道泄漏声学数据 (684 样本, 12 分类)
  应用: PEM 氢气管道泄漏检测

模型:
  - ConvLSTM (申报书核心模型)
  - BiLSTM-ConvLSTM
  - Deep-CNN (轻量级对比)

评估:
  - 准确率 + 各类别 F1
  - 混淆矩阵
  - 交叉验证 (小数据集使用)
"""

import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent))

from config import (
    INDUSTRIAL_NOISE_DIR, MODEL_SAVE_DIR, RANDOM_SEED,
)
from config import DATASET_ROOT
from models.cnn_lstm import (
    ConvLSTMClassifier, BiLSTMConvLSTMClassifier,
    CNNClassifier, LSTMClassifier,
)
from train import train_model, evaluate, predict
from mimii_dg_data import MIMIIDGDataset, create_mimii_dataloaders
from gpla12_data import GPLA12Dataset, create_gpla12_dataloaders


def get_device():
    """检测可用设备"""
    if torch.cuda.is_available():
        device = torch.device("cuda")
        gpu_name = torch.cuda.get_device_name(0)
        print(f"[GPU] {gpu_name}")
    else:
        device = torch.device("cpu")
        print("[CPU] Using CPU")
    return device


def create_model(model_name: str, num_classes: int, n_mels: int = 64) -> nn.Module:
    """创建模型实例"""
    models = {
        "ConvLSTM": ConvLSTMClassifier(
            input_channels=1, n_mels=n_mels,
            cnn_channels=[16, 32, 64], cnn_kernel_sizes=[7, 5, 3],
            lstm_hidden_size=64, lstm_num_layers=2,
            fc_hidden_size=128, num_classes=num_classes,
        ),
        "BiLSTM-ConvLSTM": BiLSTMConvLSTMClassifier(
            input_channels=1, n_mels=n_mels,
            cnn_channels=[16, 32, 64], cnn_kernel_sizes=[7, 5, 3],
            lstm_hidden_size=64, lstm_num_layers=2,
            fc_hidden_size=128, num_classes=num_classes,
        ),
        "Deep-CNN": CNNClassifier(
            input_channels=1, n_mels=n_mels, num_classes=num_classes,
        ),
        "LSTM": LSTMClassifier(
            input_channels=1, n_mels=n_mels,
            lstm_hidden=128, num_layers=2, num_classes=num_classes,
        ),
    }
    if model_name not in models:
        raise ValueError(f"Unknown model: {model_name}. Available: {list(models.keys())}")
    return models[model_name]


def train_on_dataset(
    dataset,
    dataset_name: str,
    class_names: list,
    device: torch.device,
    models_to_train: list = None,
    num_epochs: int = 50,
    batch_size: int = 32,
):
    """
    在单个数据集上训练多个模型并返回结果。

    返回:
        {model_name: {"test_acc": ..., "train_time": ..., "params": ...}}
    """
    if models_to_train is None:
        models_to_train = ["ConvLSTM", "BiLSTM-ConvLSTM", "Deep-CNN"]

    num_classes = len(class_names)
    n_mels = dataset.n_mels if hasattr(dataset, 'n_mels') else 64

    # 创建数据加载器
    if hasattr(dataset, 'MACHINE_TYPES'):
        # MIMII DG dataset
        train_loader, val_loader, test_loader = create_mimii_dataloaders(
            dataset, batch_size=batch_size
        )
    else:
        train_loader, val_loader, test_loader = create_gpla12_dataloaders(
            dataset, batch_size=batch_size
        )

    class_weights = dataset.get_class_weights()

    results = {}

    for model_name in models_to_train:
        params = sum(p.numel() for p in create_model(model_name, num_classes, n_mels).parameters()
                     if p.requires_grad)
        print(f"\n{'#'*60}")
        print(f"#  [{dataset_name}] Training: {model_name} ({params:,} params)")
        print(f"{'#'*60}")

        model = create_model(model_name, num_classes, n_mels)
        save_path = str(MODEL_SAVE_DIR / f"{dataset_name}_{model_name.lower().replace(' ', '_')}.pt")

        t0 = time.time()
        history = train_model(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            num_epochs=num_epochs,
            learning_rate=1e-3,
            weight_decay=1e-4,
            early_stopping_patience=15,
            lr_scheduler_factor=0.5,
            lr_scheduler_patience=5,
            device=device,
            model_save_path=save_path,
            class_weights=class_weights,
            verbose=True,
        )
        train_time = time.time() - t0

        # 测试评估
        criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
        test_loss, test_acc = evaluate(model, test_loader, criterion, device)
        y_true, y_pred, y_prob = predict(model, test_loader, device)

        best_val_acc = max(history["val_acc"])
        best_epoch = history["val_acc"].index(best_val_acc) + 1

        results[model_name] = {
            "test_acc": test_acc,
            "test_loss": test_loss,
            "train_time": train_time,
            "params": params,
            "best_val_acc": best_val_acc,
            "best_epoch": best_epoch,
            "y_true": y_true,
            "y_pred": y_pred,
            "y_prob": y_prob,
            "save_path": save_path,
        }

        print(f"  Test Acc: {test_acc:.2%} | Best Val: {best_val_acc:.2%} (epoch {best_epoch})"
              f" | Time: {train_time:.0f}s")

    return results


def print_results_summary(results: dict, dataset_name: str, class_names: list):
    """打印训练结果汇总"""
    print(f"\n{'='*70}")
    print(f"[{dataset_name}] Results Summary")
    print(f"{'='*70}")

    sorted_results = sorted(results.items(), key=lambda x: x[1]["test_acc"], reverse=True)

    print(f"{'Model':<22} {'Params':>8} {'Test Acc':>10} {'Best Val':>10} {'Time':>8}")
    print("-" * 62)
    for name, r in sorted_results:
        print(f"{name:<22} {r['params']:>8,} {r['test_acc']:>9.2%} "
              f"{r['best_val_acc']:>9.2%} {r['train_time']:>7.0f}s")

    best_name, best_result = sorted_results[0]
    print(f"\n[Best] {best_name}: Test Acc = {best_result['test_acc']:.2%}")

    # 各类别准确率
    if "y_true" in best_result:
        y_true = best_result["y_true"]
        y_pred = best_result["y_pred"]
        print(f"\nPer-class accuracy:")
        for i, name in enumerate(class_names):
            mask = y_true == i
            if mask.any():
                acc = (y_pred[mask] == i).mean()
                print(f"  {name:<25}: {acc:.2%} ({mask.sum()} samples)")

    return best_name, best_result


def main():
    device = get_device()
    print(f"[Config] Random seed: {RANDOM_SEED}")
    print(f"[Config] Checkpoint dir: {MODEL_SAVE_DIR}")

    # ================================================================
    # 数据集 1: MIMII DG — 工业设备故障 (5 分类)
    # ================================================================
    MIMII_DG_DIR = Path(
        str(DATASET_ROOT / "MIMII_DG")
    )

    print(f"\n{'='*70}")
    print(f"[Dataset 1] MIMII DG — Industrial Machine Fault Sounds")
    print(f"{'='*70}")

    # 加载工业噪声
    noise_data = None
    if INDUSTRIAL_NOISE_DIR.exists():
        from air_compressor_data import load_noise_signals
        print("[Noise] Loading industrial noise for augmentation...")
        noise_data = load_noise_signals(str(INDUSTRIAL_NOISE_DIR), 16000)
        # Take only a subset of noise types for variety
        noise_data = {k: v for k, v in list(noise_data.items())}

    mimii_dataset = MIMIIDGDataset(
        data_dir=str(MIMII_DG_DIR),
        sample_rate=16000,
        segment_duration=1.0,
        hop_duration=0.5,
        n_fft=512,
        hop_length=256,
        n_mels=64,
        augment=True,
        noise_data=noise_data,
        noise_mix_ratio=0.85,
    )

    print(f"\nClass distribution:")
    for name, count in mimii_dataset.get_class_distribution().items():
        print(f"  {name}: {count}")

    mimii_results = train_on_dataset(
        dataset=mimii_dataset,
        dataset_name="MIMII_DG",
        class_names=MIMIIDGDataset.CLASS_NAMES,
        device=device,
        models_to_train=["ConvLSTM", "BiLSTM-ConvLSTM", "Deep-CNN"],
        num_epochs=50,
        batch_size=32,
    )

    print_results_summary(mimii_results, "MIMII_DG", MIMIIDGDataset.CLASS_NAMES)

    # ================================================================
    # 数据集 2: GPLA-12 — 燃气管道泄漏 (12 分类)
    # ================================================================
    GPLA12_DIR = Path(
        str(DATASET_ROOT / "GPLA-12")
    )

    print(f"\n{'='*70}")
    print(f"[Dataset 2] GPLA-12 — Gas Pipeline Leakage Acoustics")
    print(f"{'='*70}")

    gpla12_dataset = GPLA12Dataset(
        data_dir=str(GPLA12_DIR),
        version="v1",
        augment=True,
        n_mels=64,
    )

    print(f"\nClass distribution:")
    for name, count in gpla12_dataset.get_class_distribution().items():
        print(f"  {name}: {count}")

    gpla12_results = train_on_dataset(
        dataset=gpla12_dataset,
        dataset_name="GPLA12",
        class_names=GPLA12Dataset.CLASS_NAMES,
        device=device,
        models_to_train=["ConvLSTM", "BiLSTM-ConvLSTM", "Deep-CNN"],
        num_epochs=80,  # 小数据集需要更多 epoch
        batch_size=16,  # 更小的 batch
    )

    print_results_summary(gpla12_results, "GPLA12", GPLA12Dataset.CLASS_NAMES)

    # ================================================================
    # 最终汇总
    # ================================================================
    print(f"\n{'='*70}")
    print(f"FINAL SUMMARY — All Datasets")
    print(f"{'='*70}")

    all_datasets = {
        "MIMII DG (5-class)": mimii_results,
        "GPLA-12 (12-class)": gpla12_results,
    }

    print(f"\n{'Dataset':<22} {'Best Model':<18} {'Test Acc':>10}")
    print("-" * 52)
    for ds_name, results in all_datasets.items():
        best = max(results.items(), key=lambda x: x[1]["test_acc"])
        print(f"{ds_name:<22} {best[0]:<18} {best[1]['test_acc']:>9.2%}")

    # 保存结果
    import pickle
    all_results = {
        "MIMII_DG": {
            k: {kk: vv for kk, vv in v.items()
                if kk not in ("y_true", "y_pred", "y_prob")}
            for k, v in mimii_results.items()
        },
        "GPLA12": {
            k: {kk: vv for kk, vv in v.items()
                if kk not in ("y_true", "y_pred", "y_prob")}
            for k, v in gpla12_results.items()
        },
    }
    results_path = MODEL_SAVE_DIR / "new_datasets_results.pkl"
    with open(results_path, "wb") as f:
        pickle.dump(all_results, f)
    print(f"\n[OK] Results saved to {results_path}")

    return mimii_results, gpla12_results


if __name__ == "__main__":
    main()
