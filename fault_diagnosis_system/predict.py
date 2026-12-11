# -*- coding: utf-8 -*-
"""
统一推理入口
=============
原始音频 → 预处理 (preprocess.py) → 多标签故障诊断模型 → 输出故障类别。

链路：
  现场录音.wav → 读取/单声道/重采样16kHz → 去直流/归一化 → 滑窗切1s
  → 梅尔频谱 (dB) → delta 三通道 → 模型 Sigmoid → 逐类阈值 → 故障类别

输入通道数（1 或 3）从 checkpoint 第一个卷积层自动探测，
无需手动指定 delta / 单通道。

用法示例：
  python predict.py --audio 现场录音.wav
  python predict.py --audio a.wav --dataset MIMII_DG --model ImprovedConvLSTM
  python predict.py --audio a.wav --dataset DCASE2020 --model Deep-CNN
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))

from config import MODEL_SAVE_DIR
from models.improved_conv_lstm import ImprovedConvLSTM
from models.cnn_lstm import CNNClassifier
import preprocess


# 数据集 → checkpoint 文件名里的数据集段
DATASET_KEY = {
    "AirCompressor": "aircompressor",
    "MIMII_DG": "mimii_dg",
    "DCASE2020": "dcase2020",
}


def build_checkpoint_path(dataset, model):
    """构造 checkpoint 路径（模型名 → 文件名片段）。"""
    ds = DATASET_KEY[dataset]
    if model == "ImprovedConvLSTM":
        return MODEL_SAVE_DIR / f"multilabel_{ds}_improved.pt"
    elif model == "Deep-CNN":
        return MODEL_SAVE_DIR / f"multilabel_{ds}_deepcnn.pt"
    raise ValueError(f"Unknown model: {model}")


def load_state_dict(path):
    """加载 checkpoint 的 state_dict（兼容带/不带 'model_state_dict' 包装）。"""
    ckpt = torch.load(str(path), map_location="cpu", weights_only=True)
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        return ckpt["model_state_dict"]
    return ckpt


def detect_input_channels(path, state_dict=None):
    """从 checkpoint 第一个 Conv2d 权重推断输入通道数（3=delta, 1=单通道）。"""
    sd = load_state_dict(path) if state_dict is None else state_dict
    for k, v in sd.items():
        if k.endswith("weight") and getattr(v, "ndim", 0) == 4:
            return int(v.shape[1])
    raise ValueError(f"无法从 {path} 推断输入通道数")


def build_model(model, num_classes, input_channels):
    """按配置重建模型架构。"""
    if model == "ImprovedConvLSTM":
        return ImprovedConvLSTM(
            input_channels=input_channels, n_mels=64,
            cnn2d_channels=[32, 64, 128],
            lstm_hidden_size=64, lstm_num_layers=2, lstm_dropout=0.3,
            fc_hidden_size=128, num_classes=num_classes,
            classifier_dropout=0.3, attention_heads=4, use_se=True,
        )
    elif model == "Deep-CNN":
        return CNNClassifier(input_channels=input_channels, n_mels=64, num_classes=num_classes)
    raise ValueError(f"Unknown model: {model}")


def load_model(dataset, model_name, num_classes, input_channels):
    """加载单个模型 + 权重。"""
    path = build_checkpoint_path(dataset, model_name)
    if not path.exists():
        raise FileNotFoundError(f"checkpoint 不存在: {path}")
    net = build_model(model_name, num_classes, input_channels)
    net.load_state_dict(load_state_dict(path))
    net.eval()
    print(f"  [Loaded] {model_name}: {path.name} (in_channels={input_channels})")
    return net


class Predictor:
    """Keep one set of trained weights and its thresholds resident for live inference."""

    def __init__(self, dataset, model, results_json=None):
        model_names = ("ImprovedConvLSTM", "Deep-CNN") if model == "Ensemble" else (model,)
        self.paths = [build_checkpoint_path(dataset, name) for name in model_names]
        states = [load_state_dict(path) for path in self.paths]
        channels = [detect_input_channels(path, state) for path, state in zip(self.paths, states)]
        if channels[0] not in (1, 3) or len(set(channels)) != 1:
            raise ValueError(f"模型输入通道不一致或不受支持: {channels}")
        self.use_delta = channels[0] == 3
        if results_json is None:
            results_json = MODEL_SAVE_DIR / ("multilabel_results_delta.json" if self.use_delta else "multilabel_results.json")
        with open(results_json, encoding="utf-8") as file:
            entry = json.load(file)[dataset]
        self.class_names = entry["class_names"]
        self.thresholds = np.asarray(entry[model]["thresholds"], dtype=float)
        num_classes = entry["num_classes"]
        if (len(self.class_names) != num_classes or self.thresholds.shape != (num_classes,)
                or not np.all((0 <= self.thresholds) & (self.thresholds <= 1))):
            raise ValueError("故障类别与模型阈值不匹配")
        self.models = []
        for name, state in zip(model_names, states):
            net = build_model(name, num_classes, channels[0])
            net.load_state_dict(state)
            self.models.append(net.eval())

    def probabilities(self, specs):
        batch = torch.as_tensor(np.stack(specs), dtype=torch.float32)
        with torch.inference_mode():
            logits = self.models[0](batch)
            if len(self.models) == 2:
                logits = (logits + self.models[1](batch)) / 2.0
            return torch.sigmoid(logits).numpy()

    def predict_file(self, audio_path):
        specs, _ = preprocess.preprocess_audio(audio_path, use_delta=self.use_delta)
        if not specs:
            return None
        probs = self.probabilities(specs)
        if not np.isfinite(probs).all():
            raise ValueError("模型返回了非有限分数")
        preds = (probs >= self.thresholds).astype(int)
        return dict(class_names=self.class_names, probs=probs, preds=preds,
                    thresholds=self.thresholds.tolist())


def run_inference(audio_path, dataset, model, results_json=None):
    """完整推理：预处理 → 模型 → 故障类别。"""

    print(f"诊断音频: {audio_path}，数据集: {dataset}，模型: {model}")
    result = Predictor(dataset, model, results_json).predict_file(audio_path)
    if result is None:
        print("[!] 未得到任何有效片段（音频可能短于 1s 或全是静音）。")
        return None
    class_names, probs, preds = (result[key] for key in ("class_names", "probs", "preds"))
    num_classes = len(class_names)

    # ---- 输出 ----
    print("\n结果（阈值判定的故障类别）\n" + "=" * 62)
    print(f"{'片段':<6} " + "  ".join(f"{c[:14]:>14}" for c in class_names))
    for i, (p, pr) in enumerate(zip(preds, probs)):
        flagged = [class_names[j] for j in range(num_classes) if p[j] == 1]
        status = "、".join(flagged) if flagged else "（正常/无故障）"
        print(f"{i+1:<6} " + "  ".join(f"{pr[j]*100:>13.1f}%" for j in range(num_classes)) + f"   → {status}")

    # 延续原有规则：任一有效片段达到类阈值即记录该类。
    print("\n" + "=" * 62)
    print("整体诊断结论（跨片段汇总）:")
    for j, c in enumerate(class_names):
        hit = int(preds[:, j].sum())
        avg_p = float(probs[:, j].mean())
        if hit > 0 or avg_p >= 0.4:
            print(f"  - {c:<20} 命中 {hit}/{len(preds)} 片段  平均概率 {avg_p:.1%}")

    detected = sorted({class_names[j] for j in range(num_classes) if preds[:, j].sum() > 0})
    print(f"\n  → 最终判定故障类别: {'、'.join(detected) if detected else '无（正常状态）'}")
    return result


def main():
    parser = argparse.ArgumentParser(description="音频 → 预处理 → 多标签故障诊断")
    parser.add_argument("--audio", required=True, help="输入音频文件路径 (wav)")
    parser.add_argument("--dataset", default="AirCompressor", choices=["AirCompressor", "MIMII_DG", "DCASE2020"])
    parser.add_argument("--model", default="Ensemble", choices=["ImprovedConvLSTM", "Deep-CNN", "Ensemble"])
    parser.add_argument("--results", default=None, help="结果 JSON 路径（默认自动选）")
    args = parser.parse_args()

    run_inference(args.audio, args.dataset, args.model, args.results)


if __name__ == "__main__":
    main()
