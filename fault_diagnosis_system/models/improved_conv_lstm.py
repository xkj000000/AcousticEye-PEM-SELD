"""
改进版 ConvLSTM 故障诊断模型 + 双模型融合
=========================================
针对原始 ConvLSTM (1D CNN + LSTM) 的三项核心改进：

1. 1D CNN → 2D CNN 骨干
   - 原始: 逐帧 1D 卷积沿频率轴 → 丢失时频 2D 纹理
   - 改进: 2D 卷积同时捕捉频率×时间的局部模式 (与 Deep-CNN 一致)

2. SE (Squeeze-and-Excitation) 通道注意力
   - 每个 CNN Block 后插入 SE 模块
   - 自动学习各通道的重要性权重，抑制噪声频带

3. BiLSTM + Multi-head Self-Attention 池化
   - 双向 LSTM 捕获前后文时序依赖
   - Attention 池化替代 "取最后一个时间步"，聚焦关键帧

双模型融合 (DualModelEnsemble):
   - ImprovedConvLSTM + Deep-CNN 软投票 (平均 Softmax 概率)
   - 互补: ConvLSTM 提供时序理解, Deep-CNN 提供空间纹理
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ======================== SE 通道注意力 ========================

class SELayer(nn.Module):
    """
    Squeeze-and-Excitation 通道注意力模块。

    对每个通道计算全局统计量 → 学习通道间依赖 → 重新加权。
    几乎零额外计算量，稳定提升 1-3% 准确率。
    """
    def __init__(self, channel, reduction=16):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        b, c, h, w = x.shape
        # Squeeze: 全局平均池化 → (B, C)
        y = F.adaptive_avg_pool2d(x, 1).view(b, c)
        # Excitation: FC → Sigmoid → (B, C, 1, 1)
        y = self.fc(y).view(b, c, 1, 1)
        # Scale
        return x * y.expand_as(x)


# ======================== 多头自注意力池化 ========================

class AttentionPooling(nn.Module):
    """
    Multi-head Self-Attention 池化。

    用一个可学习的 query 向量对所有时间步做交叉注意力，
    自动聚焦关键帧，替代简单的 "取最后一个时间步"。
    """
    def __init__(self, dim, num_heads=4):
        super().__init__()
        self.attention = nn.MultiheadAttention(
            embed_dim=dim, num_heads=num_heads,
            batch_first=True, dropout=0.1,
        )
        # 可学习的全局 query
        self.query = nn.Parameter(torch.randn(1, 1, dim) * 0.02)

    def forward(self, x):
        """
        Args:
            x: (B, T, D)  LSTM 输出序列
        Returns:
            pooled: (B, D)  注意力池化后的特征
        """
        B = x.shape[0]
        query = self.query.expand(B, -1, -1)  # (B, 1, D)
        out, attn_weights = self.attention(query, x, x)
        return out.squeeze(1)  # (B, D)


# ======================== 2D CNN 骨干块 ========================

class Conv2DBlock(nn.Module):
    """2D 卷积块: Conv2D → BN → ReLU → SE → MaxPool"""
    def __init__(self, in_ch, out_ch, kernel_size=3, use_se=True, se_reduction=16):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=kernel_size, padding=kernel_size // 2),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
        self.se = SELayer(out_ch, se_reduction) if use_se else nn.Identity()
        self.pool = nn.MaxPool2d(kernel_size=(2, 2))

    def forward(self, x):
        x = self.conv(x)
        x = self.se(x)
        x = self.pool(x)
        return x


# ======================== 改进版 ConvLSTM ========================

class ImprovedConvLSTM(nn.Module):
    """
    改进版 ConvLSTM — 融合 2D CNN + SE 注意力 + BiLSTM + Attention 池化

    架构:
      Input: (B, 1, N_MELS, T)

      [2D CNN Backbone with SE]
      Block1: Conv2D(1→32, 3×3) + SE + MaxPool(2×2) → (B, 32, M/2, T/2)
      Block2: Conv2D(32→64, 3×3) + SE + MaxPool(2×2) → (B, 64, M/4, T/4)
      Block3: Conv2D(64→128, 3×3) + SE + MaxPool(2×2) → (B, 128, M/8, T/8)

      [Time Preserving Pooling]
      AdaptiveAvgPool2d((1, T_out)) → squeeze → (B, 128, T')

      [BiLSTM 时序建模]
      BiLSTM(128, 64, 2 layers, bidirectional) → (B, T', 128)

      [Attention Pooling]
      MultiheadAttention(query=learnable, key=lstm_out, value=lstm_out) → (B, 128)

      [Classifier]
      Linear(128→128) + ReLU + Dropout(0.3)
      Linear(128→N_CLASSES)

    参数量: ~150K-300K (取决于 n_mels 和类别数)
    """

    def __init__(
        self,
        input_channels: int = 1,
        n_mels: int = 64,
        cnn2d_channels: list = None,      # 2D CNN 通道数
        lstm_hidden_size: int = 64,
        lstm_num_layers: int = 2,
        lstm_dropout: float = 0.3,
        fc_hidden_size: int = 128,
        num_classes: int = 6,
        classifier_dropout: float = 0.3,
        attention_heads: int = 4,
        use_se: bool = True,
    ):
        super().__init__()

        if cnn2d_channels is None:
            cnn2d_channels = [32, 64, 128]

        self.n_mels = n_mels

        # ============ 2D CNN Backbone ============
        cnn_blocks = []
        in_ch = input_channels
        for i, out_ch in enumerate(cnn2d_channels):
            cnn_blocks.append(
                Conv2DBlock(in_ch, out_ch, kernel_size=3, use_se=use_se)
            )
            in_ch = out_ch

        self.cnn_backbone = nn.Sequential(*cnn_blocks)
        self.cnn_out_dim = cnn2d_channels[-1]  # 128

        # ============ BiLSTM ============
        self.lstm = nn.LSTM(
            input_size=self.cnn_out_dim,
            hidden_size=lstm_hidden_size,
            num_layers=lstm_num_layers,
            batch_first=True,
            dropout=lstm_dropout if lstm_num_layers > 1 else 0.0,
            bidirectional=True,  # 双向
        )

        # BiLSTM 输出维度 = hidden * 2 (双向拼接)
        lstm_output_dim = lstm_hidden_size * 2

        # ============ Attention Pooling ============
        self.attention_pool = AttentionPooling(
            dim=lstm_output_dim,
            num_heads=attention_heads,
        )

        # ============ Classifier ============
        self.classifier = nn.Sequential(
            nn.Linear(lstm_output_dim, fc_hidden_size),
            nn.ReLU(inplace=True),
            nn.Dropout(classifier_dropout),
            nn.Linear(fc_hidden_size, num_classes),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, N_MELS, T) Mel 频谱图
        Returns:
            logits: (B, num_classes)
        """
        B = x.shape[0]

        # 1. 2D CNN 骨干: (B, 1, M, T) → (B, 128, M/8, T/8)
        cnn_feat = self.cnn_backbone(x)  # (B, 128, H, W)

        # 2. 频率轴全局池化，保留时间维度
        # (B, 128, H, W) → AdaptiveAvgPool2d((1, W)) → (B, 128, 1, T')
        cnn_feat = F.adaptive_avg_pool2d(cnn_feat, (1, cnn_feat.shape[3]))
        cnn_feat = cnn_feat.squeeze(2)  # (B, 128, T')
        cnn_feat = cnn_feat.permute(0, 2, 1)  # (B, T', 128)

        # 3. BiLSTM: (B, T', 128) → (B, T', 128)
        lstm_out, _ = self.lstm(cnn_feat)  # (B, T', H*2)

        # 4. Attention Pooling: (B, T', 128) → (B, 128)
        pooled = self.attention_pool(lstm_out)

        # 5. Classifier
        logits = self.classifier(pooled)

        return logits

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """提取分类器前的特征向量 (用于可视化)"""
        B = x.shape[0]
        cnn_feat = self.cnn_backbone(x)
        cnn_feat = F.adaptive_avg_pool2d(cnn_feat, (1, cnn_feat.shape[3]))
        cnn_feat = cnn_feat.squeeze(2).permute(0, 2, 1)
        lstm_out, _ = self.lstm(cnn_feat)
        return self.attention_pool(lstm_out)


# ======================== 双模型融合 Ensemble ========================

class DualModelEnsemble(nn.Module):
    """
    双模型融合 (Soft Voting Ensemble)

    将 ImprovedConvLSTM 和 Deep-CNN 的 Softmax 概率取平均。

    设计理由:
      - Deep-CNN:  纯 2D CNN, 侧重空间纹理 → 对稳态故障频谱敏感
      - ImprovedConvLSTM: 2D CNN + BiLSTM + Attention → 同时捕获空间+时序特征
      - 两模型互补: 平均概率可纠正各自过拟合方向的偏差

    预期提升: 单模型最佳基础上 +1~3%

    Usage:
        ensemble = DualModelEnsemble(conv_lstm_model, deep_cnn_model)
        logits = ensemble(x)  # 或 probs = ensemble.predict_proba(x)
    """

    def __init__(self, model_a: nn.Module, model_b: nn.Module):
        """
        Args:
            model_a: 第一个模型 (ImprovedConvLSTM)
            model_b: 第二个模型 (Deep-CNN / CNNClassifier)
        """
        super().__init__()
        self.model_a = model_a
        self.model_b = model_b

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        软投票: 平均两个模型的 logits (与平均概率等价)

        Returns:
            logits: (B, num_classes)
        """
        logit_a = self.model_a(x)
        logit_b = self.model_b(x)
        # Logit 平均 ≈ 概率平均 (Softmax 的单调性保证)
        return (logit_a + logit_b) / 2.0

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """返回融合后的概率分布"""
        self.eval()
        with torch.no_grad():
            prob_a = F.softmax(self.model_a(x), dim=1)
            prob_b = F.softmax(self.model_b(x), dim=1)
        return (prob_a + prob_b) / 2.0

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """返回融合后的预测类别"""
        probs = self.predict_proba(x)
        return probs.argmax(dim=1)


# ======================== 测试代码 ========================

if __name__ == "__main__":
    # 快速测试
    print("=" * 60)
    print("Testing ImprovedConvLSTM + DualModelEnsemble")
    print("=" * 60)

    # 测试 ImprovedConvLSTM
    model = ImprovedConvLSTM(
        input_channels=1, n_mels=64,
        cnn2d_channels=[32, 64, 128],
        lstm_hidden_size=64, lstm_num_layers=2,
        fc_hidden_size=128, num_classes=8,
    )

    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n[ImprovedConvLSTM] {params:,} params")

    # 前向传播测试
    dummy = torch.randn(4, 1, 64, 63)
    model.eval()
    with torch.no_grad():
        out = model(dummy)
    print(f"  Input:  {tuple(dummy.shape)}")
    print(f"  Output: {tuple(out.shape)}")
    print(f"  [OK] Forward pass works!")

    # 测试 Ensemble
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from models.cnn_lstm import CNNClassifier
    model_a = ImprovedConvLSTM(input_channels=1, n_mels=64, num_classes=8)
    model_b = CNNClassifier(input_channels=1, n_mels=64, num_classes=8)
    ensemble = DualModelEnsemble(model_a, model_b)

    ens_params = sum(p.numel() for p in ensemble.parameters() if p.requires_grad)
    print(f"\n[DualModelEnsemble] {ens_params:,} total params")

    ensemble.eval()
    with torch.no_grad():
        logits = ensemble(dummy)
        probs = ensemble.predict_proba(dummy)
        preds = ensemble.predict(dummy)
    print(f"  Logits: {tuple(logits.shape)}")
    print(f"  Probs:  {tuple(probs.shape)}, sum≈{probs[0].sum():.2f}")
    print(f"  Preds:  {preds.tolist()}")
    print(f"  [OK] Ensemble works!")

    print(f"\n[OK] All tests passed!")
