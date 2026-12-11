"""
CNN + LSTM (ConvLSTM) 故障诊断模型
===================================
这是申报书中指定的核心模型架构：
1. 两层 1D 卷积提取空间频谱特征
2. 64 单元 LSTM 捕捉时序演化规律
3. 全连接层 + Softmax 分类

同时提供单独的 CNN 和 LSTM 模型用于对比实验。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvLSTMClassifier(nn.Module):
    """
    ConvLSTM 故障诊断分类器（申报书核心模型）

    架构: 输入频谱图 → 2层1D CNN → LSTM → FC → Softmax → 输出故障类型

    设计思路:
    - CNN 部分沿频率轴（mel bands）做 1D 卷积，每个时间帧独立提取频域特征
    - LSTM 部分接收 CNN 输出的时间序列特征，建模故障声音的时序演化
    - 这种设计契合声学故障信号"空间频谱 + 时序演化"双重特性
    """

    def __init__(
        self,
        input_channels: int = 16,  # 麦克风通道数
        n_mels: int = 128,  # Mel 频带数
        cnn_channels: list = None,  # CNN 各层通道数
        cnn_kernel_sizes: list = None,  # CNN 各层卷积核大小
        lstm_hidden_size: int = 64,  # LSTM 隐状态维度
        lstm_num_layers: int = 2,  # LSTM 堆叠层数
        lstm_dropout: float = 0.3,  # LSTM 层间 dropout
        fc_hidden_size: int = 128,  # FC 隐藏层维度
        num_classes: int = 6,  # 故障类别数
        classifier_dropout: float = 0.3,  # 分类器 dropout
    ):
        super().__init__()

        if cnn_channels is None:
            cnn_channels = [16, 32, 64]
        if cnn_kernel_sizes is None:
            cnn_kernel_sizes = [7, 5, 3]

        # ================== 空间特征提取 (CNN) ==================
        # 输入: (batch, 16, 128, n_frames) → 对每个时间帧沿 mel 频率轴做 1D 卷积
        # 首先用 2D 卷积降维：合并所有麦克风通道
        self.input_proj = nn.Sequential(
            nn.Conv2d(input_channels, 1, kernel_size=1),  # 多通道 → 单通道频谱
            nn.BatchNorm2d(1),
            nn.ReLU(),
        )

        # 1D CNN 沿频率轴提取特征
        cnn_layers = []
        in_ch = 1
        for out_ch, ks in zip(cnn_channels, cnn_kernel_sizes):
            cnn_layers.extend(
                [
                    nn.Conv1d(in_ch, out_ch, kernel_size=ks, padding=ks // 2),
                    nn.BatchNorm1d(out_ch),
                    nn.ReLU(),
                    nn.MaxPool1d(kernel_size=2),  # 每次池化频率轴减半
                ]
            )
            in_ch = out_ch
        cnn_layers.append(nn.AdaptiveAvgPool1d(1))  # 全局平均池化 → 每帧一个特征向量
        self.cnn = nn.Sequential(*cnn_layers)

        # 计算 CNN 输出特征维度
        self.cnn_out_dim = cnn_channels[-1]  # 每帧 = CNN 最终通道数

        # ================== 时序特征捕捉 (LSTM) ==================
        self.lstm = nn.LSTM(
            input_size=self.cnn_out_dim,
            hidden_size=lstm_hidden_size,
            num_layers=lstm_num_layers,
            batch_first=True,  # 输入格式 (batch, seq_len, feature)
            dropout=lstm_dropout if lstm_num_layers > 1 else 0.0,
            bidirectional=False,
        )

        # ================== 分类器 ==================
        self.classifier = nn.Sequential(
            nn.Linear(lstm_hidden_size, fc_hidden_size),
            nn.ReLU(),
            nn.Dropout(classifier_dropout),
            nn.Linear(fc_hidden_size, num_classes),
        )

        # 权重初始化
        self._init_weights()

    def _init_weights(self):
        """Kaiming 初始化卷积和全连接层权重"""
        for m in self.modules():
            if isinstance(m, (nn.Conv1d, nn.Conv2d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d) or isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播。

        参数:
            x: shape = (batch, n_channels, n_mels, n_frames) 的 Mel 频谱图

        返回:
            logits: shape = (batch, num_classes) 的分类 logits
        """
        batch_size = x.shape[0]
        n_frames = x.shape[3]

        # 1. 多通道投影为单通道: (B, 16, 128, T) → (B, 1, 128, T)
        x = self.input_proj(x)

        # 2. 重塑为 (B*T, 1, 128) 对每帧独立做 1D CNN
        x = x.squeeze(1)  # (B, 128, T)
        x = x.permute(0, 2, 1)  # (B, T, 128)
        x = x.reshape(batch_size * n_frames, 1, -1)  # (B*T, 1, 128)

        # 3. CNN 特征提取: (B*T, 1, 128) → (B*T, 64, 1) → (B*T, 64)
        cnn_out = self.cnn(x)  # (B*T, 64, 1)
        cnn_out = cnn_out.squeeze(-1)  # (B*T, 64)

        # 4. 恢复时序维度: (B*T, 64) → (B, T, 64)
        cnn_out = cnn_out.reshape(batch_size, n_frames, self.cnn_out_dim)

        # 5. LSTM 时序建模: (B, T, 64) → (B, T, 64)
        lstm_out, (h_n, c_n) = self.lstm(cnn_out)

        # 6. 取最后一个时间步 → 分类器
        last_out = lstm_out[:, -1, :]  # (B, 64)
        logits = self.classifier(last_out)  # (B, num_classes)

        return logits

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        提取 LSTM 输出的特征向量（用于 GradCAM 等可视化）。

        返回:
            features: shape = (batch, lstm_hidden_size)
        """
        batch_size = x.shape[0]
        n_frames = x.shape[3]

        x = self.input_proj(x)
        x = x.squeeze(1).permute(0, 2, 1).reshape(batch_size * n_frames, 1, -1)
        cnn_out = self.cnn(x).squeeze(-1).reshape(batch_size, n_frames, self.cnn_out_dim)
        lstm_out, _ = self.lstm(cnn_out)
        return lstm_out[:, -1, :]  # (B, lstm_hidden_size)


class BiLSTMConvLSTMClassifier(nn.Module):
    """
    双向 LSTM ConvLSTM 分类器（参考 MATLAB BiLSTM 系统设计）。

    与 ConvLSTMClassifier 的区别：
    - LSTM 改为双向 (bidirectional=True)
    - 前向和后向隐状态拼接，提供更丰富的时序上下文
    - 分类器输入维度加倍 (lstm_hidden_size * 2)

    参考: MATLAB 系统的 buildLSTM.m 中使用 bilstmLayer(100)
    """

    def __init__(
        self,
        input_channels: int = 1,
        n_mels: int = 64,
        cnn_channels: list = None,
        cnn_kernel_sizes: list = None,
        lstm_hidden_size: int = 64,
        lstm_num_layers: int = 2,
        lstm_dropout: float = 0.3,
        fc_hidden_size: int = 128,
        num_classes: int = 8,
        classifier_dropout: float = 0.3,
    ):
        super().__init__()

        if cnn_channels is None:
            cnn_channels = [16, 32, 64]
        if cnn_kernel_sizes is None:
            cnn_kernel_sizes = [7, 5, 3]

        self.n_mels = n_mels
        self.cnn_out_dim = cnn_channels[-1]

        # 输入投影：多通道→单通道
        self.input_proj = nn.Sequential(
            nn.Conv2d(input_channels, 1, kernel_size=1),
            nn.BatchNorm2d(1),
            nn.ReLU(),
        )

        # 1D CNN 沿频率轴
        cnn_layers = []
        in_ch = 1
        for out_ch, ks in zip(cnn_channels, cnn_kernel_sizes):
            cnn_layers.extend([
                nn.Conv1d(in_ch, out_ch, kernel_size=ks, padding=ks // 2),
                nn.BatchNorm1d(out_ch),
                nn.ReLU(),
                nn.MaxPool1d(kernel_size=2),
            ])
            in_ch = out_ch
        cnn_layers.append(nn.AdaptiveAvgPool1d(1))
        self.cnn = nn.Sequential(*cnn_layers)

        # 双向 LSTM
        self.lstm = nn.LSTM(
            input_size=self.cnn_out_dim,
            hidden_size=lstm_hidden_size,
            num_layers=lstm_num_layers,
            batch_first=True,
            dropout=lstm_dropout if lstm_num_layers > 1 else 0.0,
            bidirectional=True,  # ← 关键区别
        )

        # 分类器（输入维度加倍，因为拼接了前向+后向）
        self.classifier = nn.Sequential(
            nn.Linear(lstm_hidden_size * 2, fc_hidden_size),
            nn.ReLU(),
            nn.Dropout(classifier_dropout),
            nn.Linear(fc_hidden_size, num_classes),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv1d, nn.Conv2d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, _, _, n_frames = x.shape

        x = self.input_proj(x)  # (B, 1, M, T)
        x = x.squeeze(1).permute(0, 2, 1)  # (B, T, M)
        x = x.reshape(batch_size * n_frames, 1, self.n_mels)  # (B*T, 1, M)

        cnn_out = self.cnn(x).squeeze(-1)  # (B*T, C)
        cnn_out = cnn_out.reshape(batch_size, n_frames, self.cnn_out_dim)  # (B, T, C)

        lstm_out, _ = self.lstm(cnn_out)  # (B, T, H*2)
        last_out = lstm_out[:, -1, :]  # (B, H*2)

        return self.classifier(last_out)


class WideConvLSTMClassifier(nn.Module):
    """
    宽通道 ConvLSTM 分类器 —— 增强版模型。

    与 ConvLSTMClassifier 的区别：
    - CNN 通道数加倍: [32, 64, 128] 替代 [16, 32, 64]
    - 更大的 FC 隐藏层: 256 替代 128
    - 更强的空间特征提取能力，但参数量更大 (~300K)

    适用于数据量充足时追求更高准确率。
    """

    def __init__(
        self,
        input_channels: int = 1,
        n_mels: int = 64,
        lstm_hidden_size: int = 128,
        lstm_num_layers: int = 2,
        lstm_dropout: float = 0.3,
        fc_hidden_size: int = 256,
        num_classes: int = 8,
        classifier_dropout: float = 0.3,
    ):
        super().__init__()

        cnn_channels = [32, 64, 128]  # 宽通道
        cnn_kernel_sizes = [7, 5, 3]

        self.n_mels = n_mels
        self.cnn_out_dim = cnn_channels[-1]  # 128

        # 输入投影
        self.input_proj = nn.Sequential(
            nn.Conv2d(input_channels, 1, kernel_size=1),
            nn.BatchNorm2d(1),
            nn.ReLU(),
        )

        # 宽通道 1D CNN
        cnn_layers = []
        in_ch = 1
        for out_ch, ks in zip(cnn_channels, cnn_kernel_sizes):
            cnn_layers.extend([
                nn.Conv1d(in_ch, out_ch, kernel_size=ks, padding=ks // 2),
                nn.BatchNorm1d(out_ch),
                nn.ReLU(),
                nn.MaxPool1d(kernel_size=2),
            ])
            in_ch = out_ch
        cnn_layers.append(nn.AdaptiveAvgPool1d(1))
        self.cnn = nn.Sequential(*cnn_layers)

        # LSTM
        self.lstm = nn.LSTM(
            input_size=self.cnn_out_dim,
            hidden_size=lstm_hidden_size,
            num_layers=lstm_num_layers,
            batch_first=True,
            dropout=lstm_dropout if lstm_num_layers > 1 else 0.0,
            bidirectional=False,
        )

        # 大容量分类器
        self.classifier = nn.Sequential(
            nn.Linear(lstm_hidden_size, fc_hidden_size),
            nn.ReLU(),
            nn.Dropout(classifier_dropout),
            nn.Linear(fc_hidden_size, fc_hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(classifier_dropout * 0.5),
            nn.Linear(fc_hidden_size // 2, num_classes),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv1d, nn.Conv2d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, _, _, n_frames = x.shape

        x = self.input_proj(x)
        x = x.squeeze(1).permute(0, 2, 1)
        x = x.reshape(batch_size * n_frames, 1, self.n_mels)

        cnn_out = self.cnn(x).squeeze(-1)
        cnn_out = cnn_out.reshape(batch_size, n_frames, self.cnn_out_dim)

        lstm_out, _ = self.lstm(cnn_out)
        last_out = lstm_out[:, -1, :]

        return self.classifier(last_out)


class CNNClassifier(nn.Module):
    """
    纯 CNN 分类器 —— 用于消融实验对比。

    直接将频谱图视为 2D 图像，用 2D 卷积提取空间特征，
    不使用 LSTM 时序建模。
    """

    def __init__(self, input_channels=16, n_mels=128, num_classes=6):
        super().__init__()
        self.features = nn.Sequential(
            # Block 1: (B, 16, 128, T) → (B, 32, 64, T/2)
            nn.Conv2d(input_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2, 2)),
            # Block 2: → (B, 64, 32, T/4)
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2, 2)),
            # Block 3: → (B, 128, 16, T/8)
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2, 2)),
            # Block 4: → (B, 256, 8, T/16)
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),  # → (B, 256, 1, 1)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


class LSTMClassifier(nn.Module):
    """
    纯 LSTM 分类器 —— 用于消融实验对比。

    跳过 CNN 空间特征提取，直接将频谱图按时间帧展平后输入 LSTM。
    """

    def __init__(self, input_channels=16, n_mels=128, lstm_hidden=128, num_layers=2, num_classes=6):
        super().__init__()
        # 将多通道 mel 频谱压缩为特征向量
        self.input_fc = nn.Linear(input_channels * n_mels, 64)

        self.lstm = nn.LSTM(
            input_size=64,
            hidden_size=lstm_hidden,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.3 if num_layers > 1 else 0.0,
        )

        self.classifier = nn.Sequential(
            nn.Linear(lstm_hidden, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        batch, channels, mels, frames = x.shape
        # (B, C, M, T) → (B, T, C*M)
        x = x.permute(0, 3, 1, 2).reshape(batch, frames, -1)
        # (B, T, C*M) → (B, T, 64)
        x = F.relu(self.input_fc(x))
        # LSTM
        lstm_out, _ = self.lstm(x)
        last = lstm_out[:, -1, :]
        return self.classifier(last)
