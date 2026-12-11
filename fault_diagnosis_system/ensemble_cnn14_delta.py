"""
CNN14(迁移学习) × delta 模型 的三模型集成
=========================================

CNN14 用 32kHz 原始波形特征，delta 模型用 16kHz Mel+delta+delta2 特征，
两者输入表示互补。在 logit 空间做加权集成，验证集上网格搜索最优权重，
测试集评估。

集成结构：
    delta_logits = w_dc * Deep-CNN + (1 - w_dc) * ImprovedConvLSTM
    final_logits = w_c  * CNN14      + (1 - w_c) * delta_logits

两套数据用同一 seed=42，样本构建 + 划分应当对齐（脚本内会校验标签一致）。

用法：
    python ensemble_cnn14_delta.py DCASE2020
"""

import sys
import os
import gc
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import train_multi_label as tml
import train_transfer_panns as ttp


def collect_delta_logits(ds_name, cfg, device):
    """加载 delta 数据 + ImprovedConvLSTM/Deep-CNN，收集 val/test logits。"""
    print(f"[1/3] Loading delta (3ch) data for {ds_name}...")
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

    base = ds_name.lower().replace(" ", "_")
    # delta 三通道 checkpoint 的命名不统一：DCASE2020 被 SpecAugment 覆盖后保存为
    # _delta_ 后缀；AirCompressor / MIMII_DG 从未覆盖，仍用无后缀名。逐个回退尝试。
    def _load_ckpt(model, tag):
        candidates = [
            tml.MODEL_SAVE_DIR / f"multilabel_{base}_delta_{tag}.pt",
            tml.MODEL_SAVE_DIR / f"multilabel_{base}_{tag}.pt",
        ]
        for p in candidates:
            if p.exists():
                model.load_state_dict(torch.load(str(p), map_location=device)["model_state_dict"])
                return str(p.name)
        raise FileNotFoundError(f"no checkpoint for {base}_{tag}: {[str(c) for c in candidates]}")

    imp_src = _load_ckpt(improved, "improved")
    dc_src = _load_ckpt(deep_cnn, "deepcnn")
    improved.eval(); deep_cnn.eval()
    print(f"  [delta ckpt] improved <- {imp_src} | deepcnn <- {dc_src}")

    val_logits_i, val_labels = tml.predict_multi_label(improved, val_loader, device)
    val_logits_d, _ = tml.predict_multi_label(deep_cnn, val_loader, device)
    test_logits_i, test_labels = tml.predict_multi_label(improved, test_loader, device)
    test_logits_d, _ = tml.predict_multi_label(deep_cnn, test_loader, device)

    del full_ds, improved, deep_cnn, val_loader, test_loader
    gc.collect(); torch.cuda.empty_cache()

    return (val_logits_i, val_logits_d, val_labels,
            test_logits_i, test_logits_d, test_labels)


def collect_cnn14_logits(ds_name, cfg, device):
    """加载 32kHz 波形数据 + 微调 CNN14，收集 val/test logits。"""
    print(f"[2/3] Loading 32kHz waveform data for {ds_name}...")
    full_ds, _, val_loader, test_loader = ttp.create_transfer_loaders(
        dataset_name=ds_name,
        class_names=cfg["class_names"],
        data_dir=cfg["data_dir"],
        batch_size=cfg["batch_size"],
        max_samples_per_class=cfg["max_samples_per_class"],
        multi_label_ratio=cfg["multi_label_ratio"],
        negative_classes=cfg.get("negative_classes"),
    )

    model = ttp.Cnn14Transfer(
        num_classes=cfg["num_classes"],
        pretrained_path=str(ttp.PRETRAINED_PATH),
        unfreeze=True,
    ).to(device)
    base = ds_name.lower().replace(" ", "_")
    model.load_state_dict(torch.load(
        str(tml.MODEL_SAVE_DIR / f"multilabel_{base}_panns.pt"),
        map_location=device)["model_state_dict"])
    model.eval()

    val_logits_c, val_labels = tml.predict_multi_label(model, val_loader, device)
    test_logits_c, test_labels = tml.predict_multi_label(model, test_loader, device)

    del full_ds, model, val_loader, test_loader
    gc.collect(); torch.cuda.empty_cache()

    return val_logits_c, val_labels, test_logits_c, test_labels


def main():
    ds_name = sys.argv[1] if len(sys.argv) > 1 else "DCASE2020"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = tml.DATASET_CONFIGS[ds_name]
    num_classes = cfg["num_classes"]

    (val_i, val_d, val_labels_delta, test_i, test_d, test_labels_delta) = \
        collect_delta_logits(ds_name, cfg, device)
    val_c, val_labels_cnn, test_c, test_labels_cnn = \
        collect_cnn14_logits(ds_name, cfg, device)

    # === 校验两套数据标签对齐 ===
    val_aligned = np.array_equal(val_labels_delta, val_labels_cnn)
    test_aligned = np.array_equal(test_labels_delta, test_labels_cnn)
    print(f"[3/3] Label alignment: val={val_aligned}, test={test_aligned}")
    if not (val_aligned and test_aligned):
        print("[!] WARNING: 两套数据划分不一致，集成结果可能无意义！")

    val_labels = val_labels_delta
    test_labels = test_labels_delta
    fine_range = np.arange(0.1, 1.0, 0.01)
    coarse_range = np.arange(0.1, 1.0, 0.05)  # 权重搜索用粗阈值，加速

    # === 网格搜索：w_dc（delta 内部 Deep-CNN 权重）× w_c（CNN14 权重） ===
    print(f"\n[Ensemble Weight Search] (w_dc=Deep-CNN in delta, w_c=CNN14)")
    best = {"val_f1": -1.0}
    for w_dc in np.arange(0.30, 0.86, 0.05):
        w_dc = round(float(w_dc), 2)
        delta_val = w_dc * val_d + (1 - w_dc) * val_i
        for w_c in np.arange(0.0, 0.81, 0.05):
            w_c = round(float(w_c), 2)
            final_val = w_c * val_c + (1 - w_c) * delta_val
            thresh, _ = tml.find_best_thresholds(final_val, val_labels, num_classes,
                                                 search_range=coarse_range)
            val_f1 = tml.evaluate_multi_label(final_val, val_labels, thresh)["macro_f1"]
            if val_f1 > best["val_f1"]:
                best = {"w_dc": w_dc, "w_c": w_c, "val_f1": val_f1}

    print(f"  best: w_dc={best['w_dc']:.2f}, w_c={best['w_c']:.2f} -> val Macro F1={best['val_f1']:.4f}")

    # === 最优权重 + 精细阈值搜索 ===
    w_dc, w_c = best["w_dc"], best["w_c"]
    delta_val = w_dc * val_d + (1 - w_dc) * val_i
    delta_test = w_dc * test_d + (1 - w_dc) * test_i
    final_val = w_c * val_c + (1 - w_c) * delta_val
    final_test = w_c * test_c + (1 - w_c) * delta_test
    thresholds, _ = tml.find_best_thresholds(final_val, val_labels, num_classes,
                                             search_range=fine_range)
    res = tml.evaluate_multi_label(final_test, test_labels, thresholds)

    print(f"\n[Test — 3-model ensemble] Macro F1 = {res['macro_f1']:.4f}")
    print(f"  Micro F1 = {res['micro_f1']:.4f} | Weighted F1 = {res['weighted_f1']:.4f}")
    print(f"  Hamming = {res['hamming_loss']:.4f} | Subset Acc = {res['subset_accuracy']:.2%}")
    print(f"\n  Per-class F1:")
    for i, name in enumerate(cfg["class_names"]):
        print(f"    {name:<25}: F1={res['per_class_f1'][i]:.3f} "
              f"(P={res['per_class_precision'][i]:.3f}, R={res['per_class_recall'][i]:.3f})")

    # === 参考对照 ===
    print(f"\n[Reference] (for comparison)")
    # delta alone (best w_dc)
    t_delta = tml.find_best_thresholds(best["w_dc"] * val_d + (1 - best["w_dc"]) * val_i,
                                       val_labels, num_classes, fine_range)[0]
    delta_alone = tml.evaluate_multi_label(best["w_dc"] * test_d + (1 - best["w_dc"]) * test_i,
                                           test_labels, t_delta)
    print(f"  delta ensemble alone (w_dc={best['w_dc']:.2f}): Macro F1 = {delta_alone['macro_f1']:.4f}")
    # CNN14 alone
    t_c = tml.find_best_thresholds(val_c, val_labels, num_classes, fine_range)[0]
    cnn_alone = tml.evaluate_multi_label(test_c, test_labels, t_c)
    print(f"  CNN14 alone:                                  Macro F1 = {cnn_alone['macro_f1']:.4f}")


if __name__ == "__main__":
    main()
