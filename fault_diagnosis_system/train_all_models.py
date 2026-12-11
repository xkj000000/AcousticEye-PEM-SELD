"""
多模型对比训练脚本 — AirCompressor 音频故障诊断
===============================================
在 AirCompressor 真实音频数据集上训练并对比 5 种模型架构：

1. ConvLSTM          — 申报书核心模型 (CNN + 单向 LSTM)
2. BiLSTM-ConvLSTM   — 参考 MATLAB 系统 (CNN + 双向 LSTM)
3. Wide ConvLSTM     — 宽通道增强版 (更大容量)
4. Deep CNN          — 纯 2D CNN 消融对比
5. LSTM              — 纯 LSTM 消融对比

支持：
- 噪声预过滤（维纳滤波 / 频谱减法）
- 工业噪声数据增强
- 类别权重平衡
- 自动 GPU 检测与 CPU 回退
"""

import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

# 添加父目录到 Python 路径
sys.path.insert(0, str(Path(__file__).parent))

from config import (
    AIRCOMPRESSOR_DATA_DIR, INDUSTRIAL_NOISE_DIR,
    AIRCOMPRESSOR_CLASS_NAMES, AIRCOMPRESSOR_NUM_CLASSES,
    AIRCOMPRESSOR_SAMPLE_RATE, AIRCOMPRESSOR_DURATION,
    AIRCOMPRESSOR_HOP_DURATION, AIRCOMPRESSOR_N_FFT,
    AIRCOMPRESSOR_HOP_LENGTH, AIRCOMPRESSOR_N_MELS,
    MODEL_SAVE_DIR, RANDOM_SEED,
    DENOISE_METHOD, DENOISE_ENABLED,
)
from air_compressor_data import AirCompressorDataset, create_aircompressor_dataloaders
from models.cnn_lstm import (
    ConvLSTMClassifier, BiLSTMConvLSTMClassifier,
    WideConvLSTMClassifier, CNNClassifier, LSTMClassifier,
)
from train import train_model, evaluate, predict


# ======================== 模型工厂 ========================

def create_models(num_classes: int = 8, n_mels: int = 64) -> dict:
    """创建所有待训练的模型实例"""
    return {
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
        "Wide-ConvLSTM": WideConvLSTMClassifier(
            input_channels=1, n_mels=n_mels,
            lstm_hidden_size=128, lstm_num_layers=2,
            fc_hidden_size=256, num_classes=num_classes,
        ),
        "Deep-CNN": CNNClassifier(
            input_channels=1, n_mels=n_mels, num_classes=num_classes,
        ),
        "LSTM": LSTMClassifier(
            input_channels=1, n_mels=n_mels,
            lstm_hidden=128, num_layers=2, num_classes=num_classes,
        ),
    }


# ======================== 单模型训练 ========================

def train_single_model(
    model: nn.Module,
    model_name: str,
    train_loader,
    val_loader,
    test_loader,
    class_weights: torch.Tensor,
    device: torch.device,
    num_epochs: int = 50,
    verbose: bool = True,
) -> dict:
    """
    训练单个模型并返回测试结果。

    返回:
        {
            "name": str, "params": int,
            "test_acc": float, "test_loss": float,
            "train_time": float, "history": dict,
            "y_true": ndarray, "y_pred": ndarray,
        }
    """
    if verbose:
        params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"\n{'#'*60}")
        print(f"#  Training: {model_name} ({params:,} params)")
        print(f"{'#'*60}")

    save_path = str(MODEL_SAVE_DIR / f"aircompressor_{model_name.lower().replace(' ', '_')}.pt")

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
        verbose=verbose,
    )
    train_time = time.time() - t0

    # 测试评估
    test_loss, test_acc = evaluate(model, test_loader,
                                   nn.CrossEntropyLoss(weight=class_weights.to(device)),
                                   device)
    y_true, y_pred, y_prob = predict(model, test_loader, device)

    params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    return {
        "name": model_name,
        "params": params,
        "test_acc": test_acc,
        "test_loss": test_loss,
        "train_time": train_time,
        "history": history,
        "y_true": y_true,
        "y_pred": y_pred,
        "y_prob": y_prob,
        "save_path": save_path,
    }


# ======================== 主函数 ========================

def main():
    # --- 设备检测 ---
    if torch.cuda.is_available():
        device = torch.device("cuda")
        gpu_name = torch.cuda.get_device_name(0)
        print(f"[GPU] {gpu_name}")
        print(f"[GPU Memory] {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    else:
        device = torch.device("cpu")
        print("[CPU] No GPU detected, using CPU")

    print(f"[Config] Denoise: {DENOISE_METHOD if DENOISE_ENABLED else 'disabled'}")
    print(f"[Config] Classes: {AIRCOMPRESSOR_NUM_CLASSES} ({', '.join(AIRCOMPRESSOR_CLASS_NAMES)})")

    # --- 数据加载 ---
    # 注意：dataset 共用同一个实例，通过 random_split 保证划分一致
    denoise_method = DENOISE_METHOD if DENOISE_ENABLED else None

    print(f"\n{'='*60}")
    print("[Step 1] Loading AirCompressor dataset...")
    print(f"{'='*60}")

    dataset = AirCompressorDataset(
        data_dir=str(AIRCOMPRESSOR_DATA_DIR),
        noise_dir=str(INDUSTRIAL_NOISE_DIR) if INDUSTRIAL_NOISE_DIR.exists() else None,
        class_names=AIRCOMPRESSOR_CLASS_NAMES,
        sample_rate=AIRCOMPRESSOR_SAMPLE_RATE,
        segment_duration=AIRCOMPRESSOR_DURATION,
        hop_duration=AIRCOMPRESSOR_HOP_DURATION,
        n_fft=AIRCOMPRESSOR_N_FFT,
        hop_length=AIRCOMPRESSOR_HOP_LENGTH,
        n_mels=AIRCOMPRESSOR_N_MELS,
        augment=True,
        noise_mix_ratio=0.85,
        denoise_method=denoise_method,
    )

    train_loader, val_loader, test_loader = create_aircompressor_dataloaders(
        dataset, batch_size=32
    )

    class_weights = dataset.get_class_weights()
    print(f"Class weights: {class_weights.tolist()}")

    # --- 创建模型并训练 ---
    print(f"\n{'='*60}")
    print("[Step 2] Training all models...")
    print(f"{'='*60}")

    models_dict = create_models(num_classes=AIRCOMPRESSOR_NUM_CLASSES, n_mels=AIRCOMPRESSOR_N_MELS)
    results = {}

    for model_name, model in models_dict.items():
        result = train_single_model(
            model=model,
            model_name=model_name,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            class_weights=class_weights,
            device=device,
            num_epochs=50,
        )
        results[model_name] = result

    # --- 汇总对比 ---
    print(f"\n{'='*60}")
    print("[Step 3] Results Summary")
    print(f"{'='*60}")

    # 按准确率排序
    sorted_results = sorted(results.items(), key=lambda x: x[1]["test_acc"], reverse=True)

    print(f"\n{'Model':<22} {'Params':>8} {'Test Acc':>10} {'Time':>8} {'Best Val Acc':>14}")
    print("-" * 65)
    for name, r in sorted_results:
        best_val_acc = max(r["history"]["val_acc"])
        print(f"{name:<22} {r['params']:>8,} {r['test_acc']:>9.2%} "
              f"{r['train_time']:>7.0f}s {best_val_acc:>13.2%}")

    # --- 保存全部结果 ---
    import pickle
    results_path = MODEL_SAVE_DIR / "aircompressor_all_results.pkl"
    with open(results_path, "wb") as f:
        pickle.dump({
            "results": {k: {kk: vv for kk, vv in v.items()
                           if kk not in ("y_true", "y_pred", "y_prob", "history")}
                        for k, v in results.items()},
            "class_names": AIRCOMPRESSOR_CLASS_NAMES,
            "denoise_method": denoise_method,
        }, f)
    print(f"\n[OK] Results saved to {results_path}")

    # 最佳模型
    best_name, best_result = sorted_results[0]
    print(f"\n{'='*60}")
    print(f"[BEST] {best_name}: Test Acc = {best_result['test_acc']:.2%}")
    print(f"       Params = {best_result['params']:,}")
    print(f"       Model  = {best_result['save_path']}")
    print(f"{'='*60}")

    return results


if __name__ == "__main__":
    main()
