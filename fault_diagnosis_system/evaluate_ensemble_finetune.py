"""
零成本集成微调：加载已训练好的 delta 模型 checkpoint，不重新训练，
仅在验证集上搜索 (1) 最优集成权重 (2) 更精细的每类阈值，再在测试集评估。

用法：
    python evaluate_ensemble_finetune.py MIMII_DG
    python evaluate_ensemble_finetune.py DCASE2020

依赖 delta 三通道 checkpoint（multilabel_<ds>_improved.pt / _deepcnn.pt）。
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch

import train_multi_label as tml


def load_delta_models(cfg, device):
    """构建三通道模型并加载 delta checkpoint。"""
    num_classes = cfg["num_classes"]
    improved = tml.ImprovedConvLSTM(
        input_channels=3, n_mels=cfg["n_mels"],
        cnn2d_channels=[32, 64, 128],
        lstm_hidden_size=64, lstm_num_layers=2, lstm_dropout=0.3,
        fc_hidden_size=128, num_classes=num_classes,
        classifier_dropout=0.3, attention_heads=4, use_se=True,
    ).to(device)
    deep_cnn = tml.CNNClassifier(
        input_channels=3, n_mels=cfg["n_mels"], num_classes=num_classes,
    ).to(device)
    return improved, deep_cnn


def main():
    ds_name = sys.argv[1] if len(sys.argv) > 1 else "MIMII_DG"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = tml.DATASET_CONFIGS[ds_name]
    num_classes = cfg["num_classes"]
    class_names = cfg["class_names"]

    print(f"[Loading] {ds_name} delta (3ch) data...")
    full_ds, _, val_loader, test_loader = tml.create_multi_label_loaders(
        dataset_name=ds_name,
        class_names=cfg["class_names"],
        data_dir=cfg["data_dir"],
        batch_size=cfg["batch_size"],
        n_mels=cfg["n_mels"],
        n_fft=cfg["n_fft"],
        hop_length=cfg["hop_length"],
        sample_rate=cfg.get("sample_rate") or 16000,
        multi_label_ratio=cfg["multi_label_ratio"],
        max_samples_per_class=cfg["max_samples_per_class"],
        seed=tml.RANDOM_SEED,
        negative_classes=cfg.get("negative_classes"),
        use_delta=True,
    )

    improved, deep_cnn = load_delta_models(cfg, device)
    base = ds_name.lower().replace(" ", "_")
    improved.load_state_dict(torch.load(
        str(tml.MODEL_SAVE_DIR / f"multilabel_{base}_improved.pt"),
        map_location=device)["model_state_dict"])
    deep_cnn.load_state_dict(torch.load(
        str(tml.MODEL_SAVE_DIR / f"multilabel_{base}_deepcnn.pt"),
        map_location=device)["model_state_dict"])
    improved.eval(); deep_cnn.eval()
    print(f"[Loaded] checkpoints OK")

    # 收集 logits
    val_logits_i, val_labels = tml.predict_multi_label(improved, val_loader, device)
    val_logits_d, _ = tml.predict_multi_label(deep_cnn, val_loader, device)
    test_logits_i, test_labels = tml.predict_multi_label(improved, test_loader, device)
    test_logits_d, _ = tml.predict_multi_label(deep_cnn, test_loader, device)

    fine_range = np.arange(0.1, 1.0, 0.01)   # 精细阈值步长 0.01（原 0.05）

    # 网格搜索集成权重（w = Deep-CNN 权重）
    print(f"\n[Ensemble Weight Search] (w = Deep-CNN weight, fine threshold step=0.01)")
    best_w, best_val_f1, best_thresholds = None, -1.0, None
    rows = []
    for w in np.arange(0.30, 0.86, 0.05):
        w = round(float(w), 2)
        weighted_val = w * val_logits_d + (1 - w) * val_logits_i
        thresh, _ = tml.find_best_thresholds(weighted_val, val_labels, num_classes,
                                             search_range=fine_range)
        val_res = tml.evaluate_multi_label(weighted_val, val_labels, thresh)
        rows.append((w, val_res["macro_f1"]))
        print(f"  w={w:.2f}: val Macro F1 = {val_res['macro_f1']:.4f}")
        if val_res["macro_f1"] > best_val_f1:
            best_val_f1, best_w, best_thresholds = val_res["macro_f1"], w, thresh

    print(f"\n[Best] w={best_w:.2f} -> val Macro F1 = {best_val_f1:.4f}")
    print(f"  thresholds: {[f'{t:.2f}' for t in best_thresholds]}")

    # 测试集评估（最优权重 + 最优阈值）
    weighted_test = best_w * test_logits_d + (1 - best_w) * test_logits_i
    test_res = tml.evaluate_multi_label(weighted_test, test_labels, best_thresholds)

    print(f"\n[Test] Macro F1 = {test_res['macro_f1']:.4f}")
    print(f"  Micro F1 = {test_res['micro_f1']:.4f}")
    print(f"  Weighted F1 = {test_res['weighted_f1']:.4f}")
    print(f"  Hamming = {test_res['hamming_loss']:.4f} | Subset Acc = {test_res['subset_accuracy']:.2%}")
    print(f"\n  Per-class F1:")
    for i, name in enumerate(class_names):
        print(f"    {name:<25}: F1={test_res['per_class_f1'][i]:.3f} "
              f"(P={test_res['per_class_precision'][i]:.3f}, R={test_res['per_class_recall'][i]:.3f})")


if __name__ == "__main__":
    main()
