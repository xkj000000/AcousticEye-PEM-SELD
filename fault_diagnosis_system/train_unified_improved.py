"""
改进版统一训练脚本 — ImprovedConvLSTM + 双模型融合
===================================================
训练改进版 ConvLSTM（2D CNN + SE + BiLSTM + Attention）在所有 4 数据集上，
并与已训练的 Deep-CNN 检查点做软投票 Ensemble。

预期:
  - ImprovedConvLSTM: 比原始 ConvLSTM 提升 5-15%
  - Ensemble: 比单模型最佳再提升 1-3%
"""

import sys
import os
import time
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset, Dataset

sys.path.insert(0, str(Path(__file__).parent))

from config import (
    DATASET_ROOT, INDUSTRIAL_NOISE_DIR, MODEL_SAVE_DIR, RANDOM_SEED,
    AIRCOMPRESSOR_DATA_DIR, AIRCOMPRESSOR_CLASS_NAMES, AIRCOMPRESSOR_NUM_CLASSES,
    AIRCOMPRESSOR_SAMPLE_RATE, AIRCOMPRESSOR_DURATION, AIRCOMPRESSOR_HOP_DURATION,
    AIRCOMPRESSOR_N_FFT, AIRCOMPRESSOR_HOP_LENGTH, AIRCOMPRESSOR_N_MELS,
)
from models.cnn_lstm import CNNClassifier
from models.improved_conv_lstm import ImprovedConvLSTM, DualModelEnsemble
from train import train_model, evaluate, predict
from mimii_dg_data import MIMIIDGDataset
from air_compressor_data import AirCompressorDataset
from gpla12_data import GPLA12Dataset
from train_dcase2020 import DCASE2020Dataset

os.environ['PYTHONUNBUFFERED'] = '1'

# ======================== 配置 ========================

SKIP_DATASETS = {"AirCompressor"}  # Already trained, skip

# DCASE2020 and GPLA-12 use different naming conventions
CHECKPOINT_NAME_MAP = {
    "AirCompressor": "unified_aircompressor",
    "MIMII_DG": "unified_mimii_dg",
    "DCASE2020": "unified_dcase_2020",
    "GPLA12": "unified_gpla-12",
}

DATASET_CONFIGS = {
    "AirCompressor": {
        "class_names": AIRCOMPRESSOR_CLASS_NAMES,
        "num_classes": 8,
        "samples_per_class": 1500,
        "batch_size": 32,
        "n_mels": AIRCOMPRESSOR_N_MELS,
        "epochs": 30,
    },
    "MIMII_DG": {
        "class_names": ["Normal", "Valve_Fault", "Fan_Fault", "Bearing_Fault", "Gearbox_Fault"],
        "num_classes": 5,
        "samples_per_class": 2000,
        "batch_size": 32,
        "n_mels": 64,
        "epochs": 35,
    },
    "DCASE2020": {
        "class_names": ["Normal", "Valve_Fault", "Pump_Fault", "Fan_Fault"],
        "num_classes": 4,
        "samples_per_class": 2000,
        "batch_size": 32,
        "n_mels": 64,
        "epochs": 35,
    },
    "GPLA12": {
        "class_names": [f"Leak_{i+1:02d}" for i in range(12)],
        "num_classes": 12,
        "samples_per_class": 40,
        "batch_size": 16,
        "n_mels": 64,
        "epochs": 80,
    },
}

# PEM 故障映射
PEM_FAULTS = {
    "氢气阀门故障":    ["AirCompressor.LIV", "AirCompressor.LOV", "AirCompressor.NRV",
                      "MIMII_DG.Valve_Fault", "DCASE2020.Valve_Fault"],
    "鼓风机/风扇故障":  ["MIMII_DG.Fan_Fault", "DCASE2020.Fan_Fault"],
    "水泵/流体管道故障": ["DCASE2020.Pump_Fault", "AirCompressor.Flywheel"],
    "旋转机械轴承故障": ["MIMII_DG.Bearing_Fault", "AirCompressor.Bearing"],
    "传动/齿轮箱故障":  ["MIMII_DG.Gearbox_Fault", "AirCompressor.Riderbelt"],
    "活塞/压缩机故障":  ["AirCompressor.Piston"],
    "氢气管道泄漏":     ["GPLA12.*"],
    "空压机正常状态":   ["AirCompressor.Healthy"],
}


# ======================== 数据加载 ========================

def load_dataset(cfg_name, cfg):
    """根据配置加载数据集"""
    if cfg_name == "AirCompressor":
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
    elif cfg_name == "MIMII_DG":
        ds = MIMIIDGDataset(
            data_dir=str(DATASET_ROOT / "MIMII_DG"),
            sample_rate=16000, segment_duration=1.0, hop_duration=0.5,
            n_fft=512, hop_length=256, n_mels=64, augment=True,
        )
    elif cfg_name == "DCASE2020":
        ds = DCASE2020Dataset(
            data_dir=str(DATASET_ROOT / "This dataset is the development dataset for the DCASE 2020 Challenge Task 2 Unsupervised Detection of Anomalous Sounds for Machine Condition Monitoring"),
            machine_types=["valve", "pump", "fan"], augment=True,
        )
    elif cfg_name == "GPLA12":
        ds = GPLA12Dataset(
            data_dir=str(DATASET_ROOT / "GPLA-12"),
            version="v1", augment=True, n_mels=64,
        )
    else:
        raise ValueError(f"Unknown: {cfg_name}")

    # 平衡采样 + 划分
    labels = ds.labels
    if isinstance(labels, torch.Tensor):
        labels_arr = labels.numpy()
    else:
        labels_arr = labels

    indices = []
    rng = np.random.RandomState(RANDOM_SEED)
    for c in np.unique(labels_arr):
        c_idx = np.where(labels_arr == c)[0]
        n = min(cfg["samples_per_class"], len(c_idx))
        indices.extend(rng.choice(c_idx, n, replace=False).tolist())
    rng.shuffle(indices)

    subset = Subset(ds, indices)
    total = len(indices)
    n_tr = int(total * 0.7)
    n_vl = int(total * 0.15)
    idx = list(range(total))
    rng.shuffle(idx)

    tr_ld = DataLoader(Subset(subset, idx[:n_tr]), batch_size=cfg["batch_size"], shuffle=True)
    vl_ld = DataLoader(Subset(subset, idx[n_tr:n_tr+n_vl]), batch_size=cfg["batch_size"], shuffle=False)
    te_ld = DataLoader(Subset(subset, idx[n_tr+n_vl:]), batch_size=cfg["batch_size"], shuffle=False)

    print(f"  Balance: {cfg['samples_per_class']}/class -> {total} total")
    print(f"  Split: {n_tr} train | {n_vl} val | {total-n_tr-n_vl} test")

    return ds, tr_ld, vl_ld, te_ld


# ======================== 训练 ImprovedConvLSTM ========================

def train_improved(cfg_name, cfg, tr_ld, vl_ld, te_ld, class_weights, device):
    """训练 ImprovedConvLSTM"""
    model = ImprovedConvLSTM(
        input_channels=1,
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

    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n  [ImprovedConvLSTM] {params:,} params")

    base = CHECKPOINT_NAME_MAP.get(cfg_name, f"unified_{cfg_name.lower().replace(' ','_')}")
    save_path = str(MODEL_SAVE_DIR / f"{base}_improved_conv_lstm.pt")

    t0 = time.time()
    history = train_model(
        model=model, train_loader=tr_ld, val_loader=vl_ld,
        num_epochs=cfg["epochs"], learning_rate=1e-3, weight_decay=1e-4,
        early_stopping_patience=max(10, cfg["epochs"] // 4),
        lr_scheduler_factor=0.5, lr_scheduler_patience=max(4, cfg["epochs"] // 8),
        device=device, model_save_path=save_path,
        class_weights=class_weights, verbose=True,
    )
    elapsed = time.time() - t0

    # 评估
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
    test_loss, test_acc = evaluate(model, te_ld, criterion, device)
    y_true, y_pred, _ = predict(model, te_ld, device)

    best_val = max(history["val_acc"])
    best_epoch = history["val_acc"].index(best_val) + 1

    per_class = {}
    for i, name in enumerate(cfg["class_names"]):
        mask = y_true == i
        if mask.any():
            per_class[name] = float((y_pred[mask] == i).mean())

    return {
        "model": "ImprovedConvLSTM", "params": params,
        "test_acc": float(test_acc), "best_val_acc": float(best_val),
        "best_epoch": best_epoch, "train_time_s": int(elapsed),
        "per_class_acc": per_class, "save_path": save_path,
    }, model


# ======================== Ensemble 评估 ========================

def evaluate_ensemble(cfg_name, cfg, improved_model, te_ld, device):
    """加载 Deep-CNN checkpoint，创建 Ensemble 并评估"""
    default_prefix = "unified_" + cfg_name.lower().replace(" ", "_")
    deep_cnn_path = MODEL_SAVE_DIR / f"{CHECKPOINT_NAME_MAP.get(cfg_name, default_prefix)}_deep_cnn.pt"

    if not deep_cnn_path.exists():
        print(f"  [!] Deep-CNN checkpoint not found: {deep_cnn_path}")
        return None

    # 加载 Deep-CNN
    deep_cnn = CNNClassifier(
        input_channels=1, n_mels=cfg["n_mels"],
        num_classes=cfg["num_classes"],
    ).to(device)
    ckpt = torch.load(deep_cnn_path, map_location=device)
    deep_cnn.load_state_dict(ckpt.get("model_state_dict", ckpt))

    # 创建 Ensemble
    ensemble = DualModelEnsemble(improved_model, deep_cnn).to(device)
    ensemble.eval()

    # 评估
    y_true, y_pred, y_prob = [], [], []
    for bx, by in te_ld:
        bx, by = bx.to(device), by.to(device)
        with torch.no_grad():
            logits = ensemble(bx)
        y_pred.append(logits.argmax(dim=1).cpu().numpy())
        y_prob.append(torch.softmax(logits, dim=1).cpu().numpy())
        y_true.append(by.cpu().numpy())

    y_true = np.concatenate(y_true)
    y_pred = np.concatenate(y_pred)
    y_prob = np.concatenate(y_prob)
    acc = float((y_pred == y_true).mean())

    per_class = {}
    for i, name in enumerate(cfg["class_names"]):
        mask = y_true == i
        if mask.any():
            per_class[name] = float((y_pred[mask] == i).mean())

    return {
        "model": "Ensemble (ImprovedConvLSTM + Deep-CNN)",
        "test_acc": acc,
        "per_class_acc": per_class,
    }


# ======================== 主函数 ========================

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"{'='*70}")
    print(f"PEM Fault Diagnosis — ImprovedConvLSTM + Ensemble Training")
    print(f"Device: {device}")
    print(f"Models: ImprovedConvLSTM (2D CNN + SE + BiLSTM + Attention)")
    print(f"Ensemble: ImprovedConvLSTM + Deep-CNN (Soft Voting)")
    print(f"{'='*70}")

    all_results = {}

    # 加载旧的训练结果以便对比
    old_results_path = MODEL_SAVE_DIR / "unified_training_results.json"
    old_results = {}
    if old_results_path.exists():
        with open(old_results_path, 'r', encoding='utf-8') as f:
            old_results = json.load(f)

    for cfg_name, cfg in DATASET_CONFIGS.items():
        if cfg_name in SKIP_DATASETS:
            print(f"\n[Skipping] {cfg_name} — already trained")
            continue
        print(f"\n{'#'*70}")
        print(f"#  [{cfg_name}] {cfg['num_classes']}-class")
        print(f"{'#'*70}")

        # 加载数据
        print(f"\n[Loading] {cfg_name}...")
        ds, tr_ld, vl_ld, te_ld = load_dataset(cfg_name, cfg)
        class_weights = ds.get_class_weights()

        # ===== Training ImprovedConvLSTM =====
        print(f"\n[Training] ImprovedConvLSTM ({cfg['epochs']} epochs)...")
        improved_result, improved_model = train_improved(
            cfg_name, cfg, tr_ld, vl_ld, te_ld, class_weights, device
        )

        print(f"\n  [Result] ImprovedConvLSTM: test_acc={improved_result['test_acc']:.2%}")

        # 与旧 ConvLSTM 对比
        if cfg_name in old_results and "ConvLSTM" in old_results[cfg_name]:
            old_cl = old_results[cfg_name]["ConvLSTM"]["test_acc"]
            delta = improved_result["test_acc"] - old_cl
            print(f"  [Compare] Old ConvLSTM: {old_cl:.2%} → Improved: {improved_result['test_acc']:.2%}  (Δ={delta:+.1%})")

        # ===== Ensemble =====
        print(f"\n[Ensemble] ImprovedConvLSTM + Deep-CNN...")
        ensemble_result = evaluate_ensemble(cfg_name, cfg, improved_model, te_ld, device)

        if ensemble_result:
            print(f"  [Result] Ensemble: test_acc={ensemble_result['test_acc']:.2%}")
            # 与单模型对比
            best_single = max(
                old_results.get(cfg_name, {}).get("Deep-CNN", {}).get("test_acc", 0),
                improved_result["test_acc"],
            )
            delta_e = ensemble_result["test_acc"] - best_single
            print(f"  [Compare] Best Single: {best_single:.2%} → Ensemble: {ensemble_result['test_acc']:.2%}  (Δ={delta_e:+.1%})")
            ensemble_result["best_single"] = best_single
            ensemble_result["ensemble_delta"] = delta_e

        all_results[cfg_name] = {
            "ImprovedConvLSTM": improved_result,
            "Ensemble": ensemble_result,
        }

    # ======================== 最终汇总 ========================
    print(f"\n{'='*80}")
    print(f"FINAL COMPARISON — All Models Across All Datasets")
    print(f"{'='*80}")

    print(f"\n{'Dataset':<18} {'Old ConvLSTM':>13} {'Old DeepCNN':>13} {'New Improved':>13} {'Ensemble':>13}")
    print("-" * 75)

    for cfg_name in DATASET_CONFIGS:
        old_cl = old_results.get(cfg_name, {}).get("ConvLSTM", {}).get("test_acc", 0)
        old_dc = old_results.get(cfg_name, {}).get("Deep-CNN", {}).get("test_acc", 0)
        if cfg_name in all_results and "ImprovedConvLSTM" in all_results[cfg_name]:
            new_im = all_results[cfg_name]["ImprovedConvLSTM"]["test_acc"]
            new_en = all_results[cfg_name].get("Ensemble", {}) if isinstance(all_results[cfg_name].get("Ensemble"), dict) else {}
            new_en = new_en.get("test_acc", 0) if new_en else 0
        else:
            new_im = 0
            new_en = 0

        print(f"{cfg_name:<18} {old_cl:>12.2%} {old_dc:>12.2%} {new_im:>12.2%} {new_en:>12.2%}")

    # ======================== PEM 覆盖矩阵（更新版） ========================
    print(f"\n{'='*80}")
    print(f"PEM FAULT COVERAGE MATRIX — Updated (with ImprovedConvLSTM + Ensemble)")
    print(f"{'='*80}")

    # 合并所有结果源
    combined = {}
    for ds_name in DATASET_CONFIGS:
        combined[ds_name] = {}
        # Old Deep-CNN (always available)
        if ds_name in old_results and "Deep-CNN" in old_results[ds_name]:
            combined[ds_name]["Deep-CNN"] = old_results[ds_name]["Deep-CNN"]
        # New ImprovedConvLSTM (only if trained this run)
        if ds_name in all_results and "ImprovedConvLSTM" in all_results[ds_name]:
            combined[ds_name]["ImprovedConvLSTM"] = all_results[ds_name]["ImprovedConvLSTM"]
            if all_results[ds_name].get("Ensemble"):
                combined[ds_name]["Ensemble"] = all_results[ds_name]["Ensemble"]

    print(f"\n{'PEM Fault Type':<24} {'Best Source':<45} {'Accuracy':>10}  Status")
    print("-" * 95)

    for pem_name, sources in PEM_FAULTS.items():
        best_acc, best_src = 0.0, ""
        for src in sources:
            ds_name, cls_name = src.split(".", 1)
            if ds_name in combined:
                for model_name, r in combined[ds_name].items():
                    acc = r["test_acc"] if cls_name == "*" else r.get("per_class_acc", {}).get(cls_name, 0.0)
                    if acc > best_acc:
                        best_acc = acc
                        best_src = f"{ds_name}/{cls_name} ({model_name})"

        bar = "#" * int(best_acc * 25) + "-" * (25 - int(best_acc * 25))
        status = "[PASS]" if best_acc >= 0.90 else "[OK]" if best_acc >= 0.75 else "[WIP]"
        print(f"{pem_name:<24} {best_src:<45} {best_acc:>8.1%}  {bar}  {status}")

    # 保存结果
    results_path = MODEL_SAVE_DIR / "unified_improved_results.json"
    # 清理不可序列化的对象
    clean_results = {}
    for ds_name, ds_data in all_results.items():
        clean_results[ds_name] = {}
        for model_name, r in ds_data.items():
            if r and isinstance(r, dict):
                clean_results[ds_name][model_name] = {
                    k: v for k, v in r.items()
                    if isinstance(v, (str, int, float, dict, list, type(None)))
                }
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(clean_results, f, indent=2, ensure_ascii=False)
    print(f"\n[OK] Results saved to: {results_path}")
    print(f"[Done] Improved training complete!")

    return all_results


if __name__ == "__main__":
    main()
