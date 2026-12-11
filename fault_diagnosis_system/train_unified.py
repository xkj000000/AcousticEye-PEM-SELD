"""
统一训练脚本 — 所有 PEM 相关数据集
===================================
整合 4 大数据集，训练 ConvLSTM + Deep-CNN，输出统一 PEM 故障覆盖报告。

数据集                         设备类型          PEM 映射
─────────────────────────────────────────────────────────────
AirCompressor (8类)           空压机部件        阀门/轴承/活塞/传动带
MIMII DG (5类)               阀门/风扇/轴承/齿轮 阀门/鼓风机/轴承/齿轮箱
DCASE 2020 (4类)             阀门/水泵/风扇     阀门/水泵/鼓风机
GPLA-12 (12类)               燃气管道泄漏       氢气管道泄漏

训练策略: 每个数据集独立训练（类别结构不同），统一评估汇总。
"""

import sys
import os
import time
import json
from pathlib import Path
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset, Dataset

sys.path.insert(0, str(Path(__file__).parent))

from config import (
    INDUSTRIAL_NOISE_DIR, MODEL_SAVE_DIR, RANDOM_SEED,
    AIRCOMPRESSOR_DATA_DIR, AIRCOMPRESSOR_CLASS_NAMES, AIRCOMPRESSOR_NUM_CLASSES,
    AIRCOMPRESSOR_SAMPLE_RATE, AIRCOMPRESSOR_DURATION, AIRCOMPRESSOR_HOP_DURATION,
    AIRCOMPRESSOR_N_FFT, AIRCOMPRESSOR_HOP_LENGTH, AIRCOMPRESSOR_N_MELS,
)
from config import DATASET_ROOT
from models.cnn_lstm import ConvLSTMClassifier, CNNClassifier
from train import train_model, evaluate, predict
from mimii_dg_data import MIMIIDGDataset
from air_compressor_data import AirCompressorDataset
from gpla12_data import GPLA12Dataset

# ======================== 配置 ========================

@dataclass
class DatasetConfig:
    """单个数据集的训练配置"""
    name: str                    # 数据集名称
    num_classes: int             # 类别数
    class_names: List[str]       # 类别名列表
    pem_mapping: str             # PEM 故障映射说明
    samples_per_class: int = 2000  # 平衡采样每类数量
    epochs: int = 30             # 训练轮数
    batch_size: int = 32         # 批大小

# 数据集配置
DATASET_CONFIGS = {
    "AirCompressor": DatasetConfig(
        name="AirCompressor",
        num_classes=AIRCOMPRESSOR_NUM_CLASSES,
        class_names=AIRCOMPRESSOR_CLASS_NAMES,
        pem_mapping="空压机部件 → PEM阀门(LIV/LOV/NRV)、轴承(Bearing)、活塞(Piston)、传动带(Riderbelt)",
        samples_per_class=1500,
        epochs=25,
    ),
    "MIMII_DG": DatasetConfig(
        name="MIMII DG",
        num_classes=5,
        class_names=["Normal", "Valve_Fault", "Fan_Fault", "Bearing_Fault", "Gearbox_Fault"],
        pem_mapping="阀门→氢气阀门、风扇→鼓风机、轴承→旋转机械、齿轮箱→传动系统",
        samples_per_class=2000,
        epochs=30,
    ),
    "DCASE2020": DatasetConfig(
        name="DCASE 2020",
        num_classes=4,
        class_names=["Normal", "Valve_Fault", "Pump_Fault", "Fan_Fault"],
        pem_mapping="阀门→氢气阀门、水泵→水流管道、风扇→鼓风机",
        samples_per_class=2000,
        epochs=30,
    ),
    "GPLA12": DatasetConfig(
        name="GPLA-12",
        num_classes=12,
        class_names=[f"Leak_{i+1:02d}" for i in range(12)],
        pem_mapping="12类燃气泄漏状态→氢气管道泄漏检测",
        samples_per_class=40,    # 数据集小(每类57样本)，用全部
        epochs=60,
        batch_size=16,
    ),
}

# 训练的模型
MODELS_TO_TRAIN = ["ConvLSTM", "Deep-CNN"]


# ======================== 数据加载工厂 ========================

def load_dataset(cfg: DatasetConfig) -> Tuple[Dataset, int, DataLoader, DataLoader, DataLoader]:
    """根据配置加载数据集，返回 (full_dataset, n_mels, train_loader, val_loader, test_loader)"""

    if cfg.name == "AirCompressor":
        ds = AirCompressorDataset(
            data_dir=str(AIRCOMPRESSOR_DATA_DIR),
            class_names=AIRCOMPRESSOR_CLASS_NAMES,
            sample_rate=AIRCOMPRESSOR_SAMPLE_RATE,
            segment_duration=AIRCOMPRESSOR_DURATION,
            hop_duration=AIRCOMPRESSOR_HOP_DURATION,
            n_fft=AIRCOMPRESSOR_N_FFT, hop_length=AIRCOMPRESSOR_HOP_LENGTH,
            n_mels=AIRCOMPRESSOR_N_MELS, augment=True,
            noise_dir=str(INDUSTRIAL_NOISE_DIR) if INDUSTRIAL_NOISE_DIR.exists() else None,
        )
        n_mels = AIRCOMPRESSOR_N_MELS

    elif cfg.name == "MIMII DG":
        ds = MIMIIDGDataset(
            data_dir=str(Path(str(DATASET_ROOT / "MIMII_DG"))),
            sample_rate=16000, segment_duration=1.0, hop_duration=0.5,
            n_fft=512, hop_length=256, n_mels=64, augment=True,
        )
        n_mels = 64

    elif cfg.name == "DCASE 2020":
        from train_dcase2020 import DCASE2020Dataset
        ds = DCASE2020Dataset(
            data_dir=str(DATASET_ROOT / "This dataset is the development dataset for the DCASE 2020 Challenge Task 2 Unsupervised Detection of Anomalous Sounds for Machine Condition Monitoring"),
            machine_types=["valve", "pump", "fan"], augment=True,
        )
        n_mels = 64

    elif cfg.name == "GPLA-12":
        ds = GPLA12Dataset(
            data_dir=str(Path(str(DATASET_ROOT / "GPLA-12"))),
            version="v1", augment=True, n_mels=64,
        )
        n_mels = 64

    else:
        raise ValueError(f"Unknown dataset: {cfg.name}")

    # 平衡采样 + 划分
    labels = ds.labels
    indices = []
    rng = np.random.RandomState(RANDOM_SEED)
    for c in np.unique(labels):
        c_idx = np.where(labels == c)[0]
        n = min(cfg.samples_per_class, len(c_idx))
        indices.extend(rng.choice(c_idx, n, replace=False).tolist())
    rng.shuffle(indices)

    subset = Subset(ds, indices)
    total = len(indices)
    n_tr = int(total * 0.7)
    n_vl = int(total * 0.15)
    idx = list(range(total))
    rng.shuffle(idx)

    tr_ld = DataLoader(Subset(subset, idx[:n_tr]), batch_size=cfg.batch_size, shuffle=True)
    vl_ld = DataLoader(Subset(subset, idx[n_tr:n_tr + n_vl]), batch_size=cfg.batch_size, shuffle=False)
    te_ld = DataLoader(Subset(subset, idx[n_tr + n_vl:]), batch_size=cfg.batch_size, shuffle=False)

    print(f"  Balance: {cfg.samples_per_class}/class → {total} total")
    print(f"  Split: {n_tr} train | {n_vl} val | {total - n_tr - n_vl} test")

    return ds, n_mels, tr_ld, vl_ld, te_ld


# ======================== 模型训练 ========================

def train_one_model(model_name: str, model: nn.Module, cfg: DatasetConfig,
                    tr_ld, vl_ld, te_ld, class_weights, device) -> dict:
    """训练单个模型并返回结果字典"""
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n  [{model_name}] {params:,} params")

    save_path = str(MODEL_SAVE_DIR / f"unified_{cfg.name.lower().replace(' ','_')}_{model_name.lower().replace('-','_')}.pt")

    t0 = time.time()
    history = train_model(
        model=model, train_loader=tr_ld, val_loader=vl_ld,
        num_epochs=cfg.epochs, learning_rate=1e-3, weight_decay=1e-4,
        early_stopping_patience=max(8, cfg.epochs // 4),
        lr_scheduler_factor=0.5, lr_scheduler_patience=max(3, cfg.epochs // 8),
        device=device, model_save_path=save_path,
        class_weights=class_weights, verbose=False,
    )
    elapsed = time.time() - t0

    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
    test_loss, test_acc = evaluate(model, te_ld, criterion, device)
    y_true, y_pred, _ = predict(model, te_ld, device)

    best_val = max(history["val_acc"])
    best_epoch = history["val_acc"].index(best_val) + 1

    # 各类别准确率
    per_class = {}
    for i, name in enumerate(cfg.class_names):
        mask = y_true == i
        if mask.any():
            per_class[name] = float((y_pred[mask] == i).mean())

    return {
        "model": model_name, "params": params,
        "test_acc": float(test_acc), "best_val_acc": float(best_val),
        "best_epoch": best_epoch, "train_time_s": int(elapsed),
        "per_class_acc": per_class, "save_path": save_path,
    }


# ======================== 主函数 ========================

def main():
    os.environ['PYTHONUNBUFFERED'] = '1'
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"{'='*70}")
    print(f"PEM Fault Diagnosis — Unified Training Pipeline")
    print(f"Device: {device} | Seed: {RANDOM_SEED}")
    print(f"Datasets: {list(DATASET_CONFIGS.keys())}")
    print(f"Models: {MODELS_TO_TRAIN}")
    print(f"{'='*70}")

    all_results = {}

    for ds_name, cfg in DATASET_CONFIGS.items():
        print(f"\n{'#'*70}")
        print(f"#  [{ds_name}] {cfg.num_classes}-class | {cfg.pem_mapping}")
        print(f"{'#'*70}")

        # 加载数据
        print(f"\n[Loading] {ds_name}...")
        ds, n_mels, tr_ld, vl_ld, te_ld = load_dataset(cfg)

        # 类别权重
        class_weights = ds.get_class_weights()

        ds_results = {}

        for model_name in MODELS_TO_TRAIN:
            if model_name == "ConvLSTM":
                model = ConvLSTMClassifier(
                    input_channels=1, n_mels=n_mels,
                    cnn_channels=[16, 32, 64], cnn_kernel_sizes=[7, 5, 3],
                    lstm_hidden_size=64, lstm_num_layers=2,
                    fc_hidden_size=128, num_classes=cfg.num_classes,
                )
            elif model_name == "Deep-CNN":
                model = CNNClassifier(
                    input_channels=1, n_mels=n_mels,
                    num_classes=cfg.num_classes,
                )
            else:
                continue

            result = train_one_model(model_name, model, cfg,
                                     tr_ld, vl_ld, te_ld,
                                     class_weights, device)
            ds_results[model_name] = result

            # 打印简要结果
            print(f"    Test Acc: {result['test_acc']:.2%} | "
                  f"Best Val: {result['best_val_acc']:.2%} (ep {result['best_epoch']}) | "
                  f"Time: {result['train_time_s']}s")
            for cls_name, acc in result['per_class_acc'].items():
                print(f"      {cls_name:<20}: {acc:.2%}")

        all_results[ds_name] = ds_results

    # ======================== 最终汇总 ========================
    print(f"\n{'='*70}")
    print(f"FINAL REPORT — PEM Fault Diagnosis System")
    print(f"{'='*70}")

    # 按数据集汇总
    print(f"\n{'Dataset':<18} {'Model':<12} {'Test Acc':>10} {'Time':>8}")
    print("-" * 50)
    for ds_name, results in all_results.items():
        for model_name, r in results.items():
            print(f"{ds_name:<18} {model_name:<12} {r['test_acc']:>9.2%} {r['train_time_s']:>7d}s")

    # PEM 故障类型覆盖矩阵
    print(f"\n{'='*70}")
    print(f"PEM Fault Coverage Matrix")
    print(f"{'='*70}")

    pem_faults = {
        "氢气阀门故障":     ["AirCompressor.LIV", "AirCompressor.LOV", "AirCompressor.NRV",
                           "MIMII_DG.Valve_Fault", "DCASE2020.Valve_Fault"],
        "鼓风机/风扇故障":   ["MIMII_DG.Fan_Fault", "DCASE2020.Fan_Fault", "AirCompressor.Bearing"],
        "水泵/流体管道故障": ["DCASE2020.Pump_Fault", "AirCompressor.Flywheel"],
        "旋转机械轴承故障":  ["MIMII_DG.Bearing_Fault", "AirCompressor.Bearing"],
        "传动/齿轮箱故障":   ["MIMII_DG.Gearbox_Fault", "AirCompressor.Riderbelt"],
        "活塞/压缩机故障":   ["AirCompressor.Piston"],
        "氢气管道泄漏":      ["GPLA12.*"],
    }

    print(f"\n{'PEM Fault Type':<22} {'Best Source':<30} {'Accuracy':>10}")
    print("-" * 64)

    for pem_name, sources in pem_faults.items():
        best_acc = 0.0
        best_src = ""
        for src in sources:
            ds_name, cls_name = src.split(".", 1)
            if ds_name in all_results:
                for model_name, r in all_results[ds_name].items():
                    if cls_name == "*":
                        acc = r['test_acc']
                    else:
                        acc = r['per_class_acc'].get(cls_name, 0.0)
                    if acc > best_acc:
                        best_acc = acc
                        best_src = f"{ds_name}/{cls_name} ({model_name})"

        bar = "#" * int(best_acc * 20) + "-" * (20 - int(best_acc * 20))
        print(f"{pem_name:<22} {best_src:<30} {best_acc:>8.1%}  {bar}")

    # 保存结果
    results_path = MODEL_SAVE_DIR / "unified_training_results.json"
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"\n[OK] Results saved to: {results_path}")

    # 输出最佳模型
    print(f"\n[Models] All saved to: {MODEL_SAVE_DIR}")
    print(f"[Done] Unified training complete!")

    return all_results


if __name__ == "__main__":
    main()
