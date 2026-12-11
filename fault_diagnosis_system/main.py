"""
故障诊断系统 - 主入口
=====================
一键式运行完整的故障诊断 pipeline：
  数据加载 → 模型训练 → 评估 → 可视化

用法：
  python main.py --mode train       # 训练模式
  python main.py --mode evaluate    # 评估模式
  python main.py --mode predict     # 推理模式（单文件预测）
  python main.py --mode demo        # 演示模式（用模拟数据跑通全流程）
"""

import argparse
import random
import sys
from pathlib import Path

import numpy as np
import torch

from config import *
from data_utils import FaultDiagnosisDataset, create_dataloaders
from models import ConvLSTMClassifier, CNNClassifier, LSTMClassifier
from train import train_model, evaluate, predict
from utils.visualization import (
    plot_training_history,
    plot_confusion_matrix,
    plot_classification_report,
    plot_spectrogram,
)


def set_seed(seed: int = 42):
    """固定所有随机种子，确保实验可复现"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    """Auto-select device, with fallback to CPU if CUDA is incompatible"""
    if torch.cuda.is_available():
        try:
            # Quick CUDA sanity check with a tiny tensor
            test = torch.zeros(1).cuda()
            device = torch.device("cuda")
            print(f"[PC] GPU available: {torch.cuda.get_device_name(0)}")
            return device
        except Exception as e:
            print(f"[!] GPU detected but incompatible: {e}")
            print("[!] Falling back to CPU. Upgrade PyTorch for RTX 50-series support.")
    device = torch.device("cpu")
    print("[PC] Using CPU for training")
    return device


def create_model(model_name: str) -> torch.nn.Module:
    """
    根据名称创建模型。

    可选: "cnn_lstm" (默认/推荐), "cnn", "lstm"
    """
    if model_name == "cnn":
        return CNNClassifier(
            input_channels=N_CHANNELS,
            n_mels=N_MELS,
            num_classes=NUM_CLASSES,
        )
    elif model_name == "lstm":
        return LSTMClassifier(
            input_channels=N_CHANNELS,
            n_mels=N_MELS,
            lstm_hidden=LSTM_HIDDEN_SIZE * 2,
            num_layers=LSTM_NUM_LAYERS,
            num_classes=NUM_CLASSES,
        )
    else:  # 默认: ConvLSTM（申报书核心模型）
        return ConvLSTMClassifier(
            input_channels=N_CHANNELS,
            n_mels=N_MELS,
            cnn_channels=CNN_CHANNELS,
            cnn_kernel_sizes=CNN_KERNEL_SIZES,
            lstm_hidden_size=LSTM_HIDDEN_SIZE,
            lstm_num_layers=LSTM_NUM_LAYERS,
            lstm_dropout=LSTM_DROPOUT,
            fc_hidden_size=FC_HIDDEN_SIZE,
            num_classes=NUM_CLASSES,
            classifier_dropout=CLASSIFIER_DROPOUT,
        )


def mode_demo():
    """演示模式：使用模拟数据跑通完整流程，验证系统可用"""
    print("=" * 60)
    print("[EDU] 故障诊断系统 — 演示模式")
    print("=" * 60)

    set_seed(RANDOM_SEED)
    device = get_device()

    # 1. 创建模拟数据集
    print("\n[P] 步骤 1/5: 创建模拟数据集...")
    dataset = FaultDiagnosisDataset(
        label_names=LABEL_NAMES,
        sample_rate=SAMPLE_RATE,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
        segment_duration=DURATION,
        augment=False,  # 演示模式不做增强
    )
    print(f"   样本总数: {len(dataset)}")
    print(f"   每个样本形状: (16, 128, ~172) [通道, Mel频带, 时间帧]")

    # 2. 划分数据集
    print(f"\n[=] 步骤 2/5: 划分数据集...")
    train_loader, val_loader, test_loader = create_dataloaders(
        dataset,
        batch_size=BATCH_SIZE,
        train_ratio=TRAIN_RATIO,
        val_ratio=VAL_RATIO,
        test_ratio=TEST_RATIO,
        random_seed=RANDOM_SEED,
    )

    # 3. 创建模型
    print(f"\n[B]  步骤 3/5: 创建 ConvLSTM 模型...")
    model = create_model("cnn_lstm")
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"   模型: ConvLSTM")
    print(f"   可训练参数: {total_params:,}")
    print(model)

    # 4. 训练
    print(f"\n[F] 步骤 4/5: 开始训练...")
    model_save_path = MODEL_SAVE_DIR / "best_model_demo.pth"
    class_weights = dataset.get_class_weights() if len(dataset) > 0 else None

    history = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        num_epochs=NUM_EPOCHS,
        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        early_stopping_patience=EARLY_STOPPING_PATIENCE,
        lr_scheduler_factor=LR_SCHEDULER_FACTOR,
        lr_scheduler_patience=LR_SCHEDULER_PATIENCE,
        device=device,
        model_save_path=str(model_save_path),
        class_weights=class_weights,
    )

    # 5. 测试和可视化
    print(f"\n[CHART] 步骤 5/5: 测试评估与可视化...")
    y_true, y_pred, y_prob = predict(model, test_loader, device)
    test_loss, test_acc = evaluate(model, test_loader, torch.nn.CrossEntropyLoss(), device)
    print(f"\n   测试集准确率: {test_acc:.4f} ({test_acc*100:.1f}%)")
    print(f"   测试集损失:   {test_loss:.4f}")

    # 绘制结果
    plot_training_history(history)
    plot_confusion_matrix(y_true, y_pred, LABEL_NAMES)
    report_df = plot_classification_report(y_true, y_pred, LABEL_NAMES)

    if y_prob.shape[1] > 1:  # 多分类才画 ROC
        from utils.visualization import plot_roc_curves

        plot_roc_curves(y_true, y_prob, LABEL_NAMES)

    print(f"\n[OK] 演示完成！模型已保存到: {model_save_path}")
    print(f"   当你有真实数据时，使用 --mode train --data_dir <你的数据目录> 进行训练")


def mode_train(data_dir: str = None, model_name: str = "cnn_lstm"):
    """训练模式：使用真实数据训练模型"""
    print("=" * 60)
    print("[F] 故障诊断系统 — 训练模式")
    print("=" * 60)

    set_seed(RANDOM_SEED)
    device = get_device()

    # 1. 加载数据
    print(f"\n[P] 加载数据...")
    if data_dir and Path(data_dir).exists():
        dataset = FaultDiagnosisDataset(
            data_root=data_dir,
            label_names=LABEL_NAMES,
            sample_rate=SAMPLE_RATE,
            n_fft=N_FFT,
            hop_length=HOP_LENGTH,
            n_mels=N_MELS,
            segment_duration=DURATION,
            augment=True,  # 训练时启用数据增强
        )
    else:
        print(f"[!] 未提供有效数据目录，使用模拟数据演示")
        dataset = FaultDiagnosisDataset(label_names=LABEL_NAMES, augment=True)

    train_loader, val_loader, test_loader = create_dataloaders(
        dataset,
        batch_size=BATCH_SIZE,
        train_ratio=TRAIN_RATIO,
        val_ratio=VAL_RATIO,
        test_ratio=TEST_RATIO,
        random_seed=RANDOM_SEED,
    )

    # 2. 创建模型
    print(f"\n[B]  创建模型: {model_name}")
    model = create_model(model_name)
    print(f"   可训练参数: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    # 3. 训练
    model_save_path = MODEL_SAVE_DIR / f"best_{model_name}_model.pth"
    class_weights = dataset.get_class_weights()

    history = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        num_epochs=NUM_EPOCHS,
        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        early_stopping_patience=EARLY_STOPPING_PATIENCE,
        device=device,
        model_save_path=str(model_save_path),
        class_weights=class_weights,
    )

    # 4. 测试
    print(f"\n[CHART] 最终测试评估...")
    y_true, y_pred, y_prob = predict(model, test_loader, device)
    test_loss, test_acc = evaluate(model, test_loader, torch.nn.CrossEntropyLoss(), device)

    print(f"\n{'='*60}")
    print(f"[=] 测试集结果:")
    print(f"   准确率: {test_acc:.4f} ({test_acc*100:.1f}%)")
    print(f"   损失:   {test_loss:.4f}")
    print(f"{'='*60}")

    plot_training_history(history)
    plot_confusion_matrix(y_true, y_pred, LABEL_NAMES)
    plot_classification_report(y_true, y_pred, LABEL_NAMES)

    print(f"\n[OK] 模型已保存到: {model_save_path}")


def mode_evaluate(model_path: str, data_dir: str = None):
    """评估模式：加载已训练的模型并在测试集上评估"""
    print("=" * 60)
    print("[=] 故障诊断系统 — 评估模式")
    print("=" * 60)

    if not model_path or not Path(model_path).exists():
        print(f"[X] 模型文件不存在: {model_path}")
        return

    device = get_device()

    # 加载数据
    if data_dir and Path(data_dir).exists():
        dataset = FaultDiagnosisDataset(data_root=data_dir, label_names=LABEL_NAMES, augment=False)
    else:
        dataset = FaultDiagnosisDataset(label_names=LABEL_NAMES, augment=False)

    _, _, test_loader = create_dataloaders(dataset, batch_size=BATCH_SIZE, random_seed=RANDOM_SEED)

    # 加载模型
    model = create_model("cnn_lstm")
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    if "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
        print(f"   从 epoch {checkpoint.get('epoch', '?')} 恢复模型")
    else:
        model.load_state_dict(checkpoint)

    model = model.to(device)

    # 评估
    y_true, y_pred, y_prob = predict(model, test_loader, device)
    test_loss, test_acc = evaluate(model, test_loader, torch.nn.CrossEntropyLoss(), device)

    print(f"\n[=] 评估结果:")
    print(f"   准确率: {test_acc:.4f} ({test_acc*100:.1f}%)")
    print(f"   损失:   {test_loss:.4f}")

    plot_confusion_matrix(y_true, y_pred, LABEL_NAMES)
    plot_classification_report(y_true, y_pred, LABEL_NAMES)


def mode_predict(model_path: str, audio_file: str):
    """推理模式：对单个音频文件进行故障预测"""
    print("=" * 60)
    print("[?] 故障诊断系统 — 推理模式")
    print("=" * 60)

    if not model_path or not Path(model_path).exists():
        print(f"[X] 模型文件不存在: {model_path}")
        return
    if not audio_file or not Path(audio_file).exists():
        print(f"[X] 音频文件不存在: {audio_file}")
        return

    device = get_device()

    # 加载模型
    model = create_model("cnn_lstm")
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    if "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)
    model = model.to(device)
    model.eval()

    # 加载并处理音频（这里简化处理，实际使用时需要完整预处理）
    from data_utils import load_audio, compute_mel_spectrogram

    try:
        audio = load_audio(audio_file, target_sr=SAMPLE_RATE, duration=DURATION)
        mel_spec = compute_mel_spectrogram(audio, SAMPLE_RATE, N_FFT, HOP_LENGTH, N_MELS)
        # 标准化（使用时需要训练集的 mean/std）
        mel_tensor = torch.tensor(mel_spec, dtype=torch.float32).unsqueeze(0).to(device)

        with torch.no_grad():
            logits = model(mel_tensor)
            probs = torch.softmax(logits, dim=1).squeeze().cpu().numpy()

        print(f"\n[?] 诊断结果（{Path(audio_file).name}）:")
        print("-" * 50)

        # 按概率降序排列
        sorted_idx = np.argsort(probs)[::-1]
        for rank, idx in enumerate(sorted_idx):
            bar = "█" * int(probs[idx] * 40)
            print(f"  {rank+1}. {LABEL_NAMES[idx]:<20s}  {probs[idx]:.1%}  {bar}")

        print("-" * 50)
        pred_label = LABEL_NAMES[sorted_idx[0]]
        pred_conf = probs[sorted_idx[0]]
        print(f"  [TARGET] 预测故障: {pred_label}")
        print(f"  [=] 置信度:   {pred_conf:.1%}")

        if pred_conf < 0.7:
            print(f"  [!] 置信度较低，建议人工复核")

    except Exception as e:
        print(f"[X] 处理失败: {e}")


# ======================== CLI 入口 ========================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PEM电解水制氢设备声学故障诊断系统")
    parser.add_argument(
        "--mode",
        type=str,
        default="demo",
        choices=["demo", "train", "evaluate", "predict"],
        help="运行模式: demo(演示) / train(训练) / evaluate(评估) / predict(推理)",
    )
    parser.add_argument("--model", type=str, default="cnn_lstm", help="模型选择: cnn_lstm / cnn / lstm")
    parser.add_argument("--data_dir", type=str, default=None, help="音频数据目录")
    parser.add_argument("--model_path", type=str, default=None, help="训练好的模型路径")
    parser.add_argument("--audio_file", type=str, default=None, help="待诊断的音频文件")

    args = parser.parse_args()

    if args.mode == "demo":
        mode_demo()
    elif args.mode == "train":
        mode_train(args.data_dir, args.model)
    elif args.mode == "evaluate":
        mode_evaluate(args.model_path, args.data_dir)
    elif args.mode == "predict":
        mode_predict(args.model_path, args.audio_file)
    else:
        parser.print_help()
