"""
可视化工具模块
==============
提供训练曲线、混淆矩阵、频谱图可视化、GradCAM 等功能。
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc
import pandas as pd

# 设置中文字体
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
sns.set_theme(style="whitegrid")


def plot_training_history(history: dict, save_path: str = None):
    """绘制训练过程的损失和准确率曲线"""
    epochs = np.arange(1, len(history["train_loss"]) + 1)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5), dpi=150)

    # 损失曲线
    ax = axes[0]
    ax.plot(epochs, history["train_loss"], color="#4C72B0", linewidth=2, label="训练损失")
    ax.plot(epochs, history["val_loss"], color="#C44E52", linewidth=2, label="验证损失")
    ax.set_title("损失曲线", fontweight="bold", fontsize=13)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.legend(frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # 准确率曲线
    ax = axes[1]
    ax.plot(epochs, history["train_acc"], color="#55A868", linewidth=2, label="训练准确率")
    ax.plot(epochs, history["val_acc"], color="#9467BD", linewidth=2, label="验证准确率")
    ax.set_title("准确率曲线", fontweight="bold", fontsize=13)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # 学习率变化
    ax = axes[2]
    ax.plot(epochs, history["lr"], color="#DD8452", linewidth=2)
    ax.set_title("学习率变化", fontweight="bold", fontsize=13)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Learning Rate")
    ax.set_yscale("log")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, label_names: list, save_path: str = None):
    """绘制混淆矩阵热力图"""
    cm = confusion_matrix(y_true, y_pred)

    # 按行归一化（显示召回率）
    cm_norm = cm.astype("float") / cm.sum(axis=1, keepdims=True).clip(min=1)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6), dpi=150)

    # 原始计数
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=label_names,
        yticklabels=label_names,
        linewidths=0.5,
        linecolor="white",
        ax=axes[0],
    )
    axes[0].set_title("混淆矩阵（样本数）", fontweight="bold", fontsize=13)
    axes[0].set_xlabel("预测类别")
    axes[0].set_ylabel("真实类别")

    # 归一化（召回率）
    sns.heatmap(
        cm_norm,
        annot=True,
        fmt=".2f",
        cmap="YlOrRd",
        xticklabels=label_names,
        yticklabels=label_names,
        linewidths=0.5,
        linecolor="white",
        ax=axes[1],
    )
    axes[1].set_title("混淆矩阵（归一化 / 召回率）", fontweight="bold", fontsize=13)
    axes[1].set_xlabel("预测类别")
    axes[1].set_ylabel("真实类别")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_classification_report(y_true: np.ndarray, y_pred: np.ndarray, label_names: list):
    """打印并可视化分类报告"""
    report = classification_report(y_true, y_pred, target_names=label_names, output_dict=True, zero_division=0)
    df = pd.DataFrame(report).T

    # 只保留各类别的 precision, recall, f1-score
    metrics_df = df.loc[label_names, ["precision", "recall", "f1-score"]].astype(float)

    fig, ax = plt.subplots(figsize=(10, 5), dpi=150)
    x = np.arange(len(label_names))
    width = 0.25

    bars1 = ax.bar(x - width, metrics_df["precision"], width, label="精确率 Precision", color="#4C72B0", edgecolor="white")
    bars2 = ax.bar(x, metrics_df["recall"], width, label="召回率 Recall", color="#55A868", edgecolor="white")
    bars3 = ax.bar(x + width, metrics_df["f1-score"], width, label="F1 Score", color="#DD8452", edgecolor="white")

    # 在柱上标注数值
    for bar in [bars1, bars2, bars3]:
        for rect in bar:
            height = rect.get_height()
            ax.annotate(
                f"{height:.2f}",
                xy=(rect.get_x() + rect.get_width() / 2, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7,
            )

    ax.set_title("分类报告（各类别指标对比）", fontweight="bold", fontsize=13)
    ax.set_xticks(x)
    ax.set_xticklabels(label_names, rotation=30, ha="right", fontsize=9)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("分数")
    ax.legend(frameon=False, fontsize=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.show()

    return df


def plot_spectrogram(spec: np.ndarray, title: str = "Mel 频谱图", save_path: str = None):
    """
    可视化单个 Mel 频谱图（取第一个通道）。

    参数:
        spec: shape = (n_channels, n_mels, n_frames) 或 (n_mels, n_frames)
    """
    if spec.ndim == 3:
        spec = spec[0]  # 取第一个通道

    fig, ax = plt.subplots(figsize=(12, 5), dpi=150)
    im = ax.imshow(spec, aspect="auto", origin="lower", cmap="magma")
    ax.set_title(title, fontweight="bold", fontsize=13)
    ax.set_xlabel("时间帧")
    ax.set_ylabel("Mel 频带")
    plt.colorbar(im, ax=ax, label="dB")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_roc_curves(
    y_true: np.ndarray, y_prob: np.ndarray, label_names: list, save_path: str = None
):
    """绘制每个类别的 ROC 曲线"""
    n_classes = len(label_names)
    # One-hot 编码
    y_true_onehot = np.eye(n_classes)[y_true]

    fig, ax = plt.subplots(figsize=(10, 8), dpi=150)
    colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#9467BD", "#8C564B"]

    for i in range(n_classes):
        fpr, tpr, _ = roc_curve(y_true_onehot[:, i], y_prob[:, i])
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=colors[i % len(colors)], linewidth=2, label=f"{label_names[i]} (AUC={roc_auc:.3f})")

    # 对角线（随机分类器）
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, alpha=0.5, label="随机分类器")

    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("假阳性率 (False Positive Rate)", fontsize=12)
    ax.set_ylabel("真阳性率 (True Positive Rate)", fontsize=12)
    ax.set_title("ROC 曲线", fontweight="bold", fontsize=14)
    ax.legend(frameon=False, fontsize=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
