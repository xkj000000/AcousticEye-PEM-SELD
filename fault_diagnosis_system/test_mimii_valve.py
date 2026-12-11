# -*- coding: utf-8 -*-
"""
MIMII valve 单类试运行
======================
验证「阀门故障 vs 正常」在真实 MIMII 2019 数据上能否训练出有效模型。

说明：fan/pump 尚未下载，因此 class_names 只有 Valve_Fault 一个故障类，
Normal 作为负样本（全零标签）。这是单类检测，不是多故障并发——目的只是
确认 MIMII 数据接进管线后训练/评估全链路能跑通，并给出阀门故障的检出 F1。
"""
import sys
import json
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))

from config import MODEL_SAVE_DIR, RANDOM_SEED
from config import DATASET_ROOT
from models.improved_conv_lstm import ImprovedConvLSTM
from data.multi_label_mixer import create_multi_label_loaders
from train_multi_label import (
    train_model_multi_label,
    predict_multi_label,
    find_best_thresholds,
    evaluate_multi_label,
)

CLASS_NAMES = ["Valve_Fault"]
NEGATIVE = ["Normal"]
DATA_DIR = str(DATASET_ROOT / "MIMII")


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    full_ds, train_loader, val_loader, test_loader = create_multi_label_loaders(
        dataset_name="MIMII",
        class_names=CLASS_NAMES,
        data_dir=DATA_DIR,
        batch_size=32,
        n_mels=64, n_fft=512, hop_length=256, sample_rate=16000,
        multi_label_ratio=0.3,
        max_samples_per_class=2000,
        seed=RANDOM_SEED,
        negative_classes=NEGATIVE,
        use_delta=True,
        save_manifest=False,
    )

    model = ImprovedConvLSTM(
        input_channels=3, n_mels=64,
        cnn2d_channels=[32, 64, 128],
        lstm_hidden_size=64, lstm_num_layers=2, lstm_dropout=0.3,
        fc_hidden_size=128, num_classes=len(CLASS_NAMES),
        classifier_dropout=0.3, attention_heads=4, use_se=True,
    ).to(device)

    save_path = str(MODEL_SAVE_DIR / "multilabel_mimii_valve_test.pt")
    train_model_multi_label(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        full_dataset=full_ds,
        num_epochs=30,
        num_classes=len(CLASS_NAMES),
        device=device,
        learning_rate=1e-3,
        curriculum_epochs=8,
        model_save_path=save_path,
        verbose=True,
        loss_type="bce",
        spec_augment=False,
    )

    val_logits, val_labels = predict_multi_label(model, val_loader, device)
    thresholds, _ = find_best_thresholds(val_logits, val_labels, len(CLASS_NAMES))

    test_logits, test_labels = predict_multi_label(model, test_loader, device)
    results = evaluate_multi_label(test_logits, test_labels, thresholds)

    print("\n" + "=" * 60)
    print("MIMII valve 单类检测结果 (真实数据)")
    print("=" * 60)
    for i, name in enumerate(CLASS_NAMES):
        print(f"  {name}: F1={results['per_class_f1'][i]:.4f}  "
              f"(P={results['per_class_precision'][i]:.4f}, "
              f"R={results['per_class_recall'][i]:.4f}, thr={thresholds[i]:.2f})")
    print(f"  macro F1: {results['macro_f1']:.4f}")
    print(f"  micro F1: {results['micro_f1']:.4f}")
    print(f"  subset acc: {results['subset_accuracy']:.4f}")
    print(f"  hamming loss: {results['hamming_loss']:.4f}")

    out = str(MODEL_SAVE_DIR / "mimii_valve_test_results.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"[OK] 结果已保存: {out}")


if __name__ == "__main__":
    main()
