# -*- coding: utf-8 -*-
"""
去噪消融实验：OFF vs 维纳滤波
=============================
验证「在训练侧 + 评估侧同时开去噪」对多标签故障诊断精度的影响。

公平性保证：
  - 同一数据集 (AirCompressor)、同一 seed、同一 train/val/test 划分
    （划分由固定 seed 的 shuffle 决定，与去噪无关，因此两臂样本完全一致）
  - 唯一变量是 denoise_method（None vs "wiener"），在 cache 加载后、
    划分之前统一施加，train/val/test 口径一致
  - 训练超参、课程学习、阈值搜索、评估指标与生产 train_multi_label.py 完全一致

为控制时间，本实验只训 ImprovedConvLSTM（生产主模型，delta 三通道），
不含 Deep-CNN / Ensemble。结论是「去噪的方向性影响」，不是最终 ensemble 的绝对数。

结果与 checkpoint 均存到 checkpoints/ablation/，不会覆盖生产权重。
"""

import sys
import os
import time
import json
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))

from config import MODEL_SAVE_DIR, RANDOM_SEED
from models.improved_conv_lstm import ImprovedConvLSTM
from data.multi_label_mixer import create_multi_label_loaders
from train_multi_label import (
    train_model_multi_label,
    predict_multi_label,
    find_best_thresholds,
    evaluate_multi_label,
    DATASET_CONFIGS,
)


def run_arm(denoise_method, use_delta=True, device="cuda"):
    """跑一臂：denoise_method 为 None 或 "wiener"，返回测试集评估 dict。"""
    cfg = dict(DATASET_CONFIGS["AirCompressor"])
    label = denoise_method or "none"

    full_ds, train_loader, val_loader, test_loader = create_multi_label_loaders(
        dataset_name="AirCompressor",
        class_names=cfg["class_names"],
        data_dir=cfg["data_dir"],
        batch_size=cfg["batch_size"],
        n_mels=cfg["n_mels"],
        n_fft=cfg["n_fft"],
        hop_length=cfg["hop_length"],
        sample_rate=cfg["sample_rate"],
        multi_label_ratio=cfg["multi_label_ratio"],
        max_samples_per_class=cfg["max_samples_per_class"],
        seed=RANDOM_SEED,
        negative_classes=cfg["negative_classes"],
        use_delta=use_delta,
        denoise_method=denoise_method,
        save_manifest=False,  # 消融不写生产 manifest
    )

    input_channels = 3 if use_delta else 1
    model = ImprovedConvLSTM(
        input_channels=input_channels, n_mels=cfg["n_mels"],
        cnn2d_channels=[32, 64, 128],
        lstm_hidden_size=64, lstm_num_layers=2, lstm_dropout=0.3,
        fc_hidden_size=128, num_classes=cfg["num_classes"],
        classifier_dropout=0.3, attention_heads=4, use_se=True,
    ).to(device)

    save_dir = Path(MODEL_SAVE_DIR) / "ablation"
    save_dir.mkdir(exist_ok=True)
    save_path = str(save_dir / f"multilabel_aircompressor_denoise_{label}.pt")

    train_model_multi_label(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        full_dataset=full_ds,
        num_epochs=cfg["epochs"],
        num_classes=cfg["num_classes"],
        device=device,
        learning_rate=1e-3,
        curriculum_epochs=cfg["curriculum_epochs"],
        model_save_path=save_path,
        verbose=True,
        loss_type="bce",
        spec_augment=False,
    )

    val_logits, val_labels = predict_multi_label(model, val_loader, device)
    thresholds, _ = find_best_thresholds(val_logits, val_labels, cfg["num_classes"])

    test_logits, test_labels = predict_multi_label(model, test_loader, device)
    results = evaluate_multi_label(test_logits, test_labels, thresholds)
    return results


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device} | Seed: {RANDOM_SEED}")

    cfg = DATASET_CONFIGS["AirCompressor"]
    arms = {}
    for label, dm in [("none", None), ("wiener", "wiener")]:
        print(f"\n{'='*70}\n[ARM] denoise={label}  (unique variable: {dm})\n{'='*70}")
        t0 = time.time()
        arms[label] = run_arm(dm, use_delta=True, device=device)
        print(f"[ARM] denoise={label} 用时 {time.time()-t0:.0f}s")

    # ===== 对比 =====
    print("\n" + "=" * 70)
    print("消融对比：无去噪 vs 维纳滤波 (ImprovedConvLSTM, AirCompressor)")
    print("=" * 70)

    header = f"{'指标':<20}{'无去噪':>12}{'维纳滤波':>12}{'变化':>10}"
    print(header)
    print("-" * len(header))
    for metric, worse_is_better in [
        ("macro_f1", False), ("micro_f1", False), ("weighted_f1", False),
        ("hamming_loss", True), ("subset_accuracy", False),
    ]:
        a = arms["none"][metric]
        b = arms["wiener"][metric]
        d = b - a
        print(f"{metric:<20}{a:>12.4f}{b:>12.4f}{d:>+10.4f}")

    print("\n每类 F1:")
    print(f"{'类别':<22}{'无去噪':>10}{'维纳滤波':>10}{'变化':>10}")
    for i, name in enumerate(cfg["class_names"]):
        a = arms["none"]["per_class_f1"][i]
        b = arms["wiener"]["per_class_f1"][i]
        print(f"{name:<22}{a:>10.3f}{b:>10.3f}{b-a:>+10.3f}")

    out_path = Path(MODEL_SAVE_DIR) / "ablation" / "denoise_ablation_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(arms, f, ensure_ascii=False, indent=2)
    print(f"\n[OK] 结果已保存: {out_path}")


if __name__ == "__main__":
    main()
