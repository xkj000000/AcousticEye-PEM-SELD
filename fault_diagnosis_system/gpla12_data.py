"""
GPLA-12 燃气管道泄漏声学数据集加载器
=====================================
GPLA-12 (Gas Pipeline Leakage Acoustic) — 12 类气体管道泄漏声学信号。

数据来源: GitHub - Deep-AI-Application-DAIP/acoustic-leakage-dataset-GPLA-12
论文: "GPLA-12: An Acoustic Signal Dataset of Gas Pipeline Leakage" (arXiv:2106.10277)

数据格式:
  - data_v1: CSV 格式 (684 rows × 1460 columns), 12 类各 57 样本
  - 时间序列数据 (原始声学信号采样点或特征)
  - 类标签 1-12 对应不同泄漏/正常状态

PEM 应用: 用于模拟 PEM 氢气管道泄漏声学特征。
"""

from config import DATASET_ROOT
import random
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader, random_split


class GPLA12Dataset(Dataset):
    """
    GPLA-12 气体管道泄漏数据集。

    将 CSV 时间序列数据转换为 Mel 频谱图。
    12 分类：不同气体压力/泄漏类型组合。
    """

    CLASS_NAMES = [
        "Class_01", "Class_02", "Class_03", "Class_04",
        "Class_05", "Class_06", "Class_07", "Class_08",
        "Class_09", "Class_10", "Class_11", "Class_12",
    ]

    # 12 类说明 (来自论文)
    CLASS_DESC = {
        0:  "No Leak (Normal)",
        1:  "Leak Type A (Low Pressure)",
        2:  "Leak Type B (Low Pressure)",
        3:  "Leak Type C (Low Pressure)",
        4:  "No Leak (Normal) - Noisy",
        5:  "Leak Type A - Noisy",
        6:  "Leak Type B - Noisy",
        7:  "Leak Type C - Noisy",
        8:  "Leak Type A (High Pressure)",
        9:  "Leak Type B (High Pressure)",
        10: "Leak Type C (High Pressure)",
        11: "Leak Type D (High Pressure)",
    }

    def __init__(
        self,
        data_dir: str,
        version: str = "v1",
        augment: bool = False,
        n_mels: int = 64,
        hop_length: int = 8,
        random_seed: int = 42,
    ):
        """
        参数:
            data_dir: GPLA-12 数据目录 (包含 data/data_v1 子目录)
            version: 数据版本 ("v1", "v2", "v3")
            augment: 是否启用数据增强
            n_mels: Mel 频带数
            hop_length: 用于频谱图计算的 hop_length (小数据集使用较小值)
            random_seed: 随机种子
        """
        self.data_dir = Path(data_dir)
        self.augment = augment
        self.n_mels = n_mels
        self.hop_length = hop_length

        random.seed(random_seed)
        np.random.seed(random_seed)

        # 加载 CSV 数据
        print(f"[GPLA-12] Loading {version} data from: {data_dir}")

        data_path = self.data_dir / "data" / f"data_{version}" / "data.csv"
        label_path = self.data_dir / "data" / f"data_{version}" / "label.csv"

        if not data_path.exists():
            # Try alternative paths (extracted zip structure)
            alt_data = self.data_dir / f"acoustic-leakage-dataset-GPLA-12-main" / "data" / f"data_{version}" / "data.csv"
            alt_label = self.data_dir / f"acoustic-leakage-dataset-GPLA-12-main" / "data" / f"data_{version}" / "label.csv"
            if alt_data.exists():
                data_path = alt_data
                label_path = alt_label

        if not data_path.exists():
            raise FileNotFoundError(f"Data file not found: {data_path}")

        raw_data = pd.read_csv(str(data_path), header=None).values.astype(np.float32)
        raw_labels = pd.read_csv(str(label_path), header=None).values.flatten().astype(np.int64) - 1

        print(f"  Data shape: {raw_data.shape}")
        print(f"  Labels: {len(raw_labels)} ({len(np.unique(raw_labels))} classes)")

        # 转换为 Mel 频谱图
        self.spectrograms = []
        self.labels = []

        for i in range(len(raw_data)):
            row = raw_data[i]
            label = raw_labels[i]

            # 将 1D 时间序列 reshape 为 2D 频谱图样输入
            spec = self._timeseries_to_spec(row)
            self.spectrograms.append(spec)
            self.labels.append(label)

        if len(self.spectrograms) > 0:
            self.spectrograms = np.stack(self.spectrograms, axis=0)
            self.labels = np.array(self.labels, dtype=np.int64)
            all_data = self.spectrograms.reshape(len(self.spectrograms), -1)
            self.mean = float(all_data.mean())
            self.std = float(all_data.std())
            if self.std < 1e-6:
                self.std = 1.0
        else:
            self.spectrograms = np.array([])
            self.labels = np.array([])
            self.mean = 0.0
            self.std = 1.0

        print(f"[GPLA-12 OK] {len(self)} samples, {len(np.unique(self.labels))} classes")

    def _timeseries_to_spec(self, row: np.ndarray) -> np.ndarray:
        """
        将 1D 时间序列 (1460 点) 转换为类频谱图表示。

        方法: 使用短时傅里叶变换 (STFT) 将信号分解为时频表示。
        如果信号太短，使用 reshape + 插值构建伪频谱图。
        """
        n_fft = 64
        hop_len = self.hop_length
        n_samples = len(row)

        # 如果信号足够长，使用真实的 STFT
        if n_samples >= n_fft:
            n_frames = (n_samples - n_fft) // hop_len + 1
            if n_frames > 1:
                spec = np.zeros((n_fft // 2, n_frames), dtype=np.float32)
                window = np.hanning(n_fft)
                for frame_idx in range(n_frames):
                    start = frame_idx * hop_len
                    frame = row[start:start + n_fft] * window
                    fft = np.abs(np.fft.rfft(frame))
                    spec[:, frame_idx] = fft[:n_fft // 2]

                # 映射到 Mel 尺度 (简化: 使用对数频率轴插值)
                spec_db = 20 * np.log10(np.maximum(spec, 1e-10))

                # 插值到目标 n_mels
                if spec_db.shape[0] != self.n_mels:
                    from scipy import interpolate
                    y_old = np.linspace(0, 1, spec_db.shape[0])
                    y_new = np.linspace(0, 1, self.n_mels)
                    spec_db = np.array([
                        np.interp(y_new, y_old, spec_db[:, t])
                        for t in range(spec_db.shape[1])
                    ]).T

                return spec_db[np.newaxis, :, :]

        # Fallback: reshape to pseudo-spectrogram
        target_frames = 32
        seg_len = n_samples // target_frames
        if seg_len < 2:
            seg_len = 2
        n_segments = n_samples // seg_len
        pseudo_spec = np.zeros((self.n_mels, n_segments), dtype=np.float32)
        for i in range(n_segments):
            seg = row[i * seg_len:(i + 1) * seg_len]
            # 上采样到 n_mels
            x_old = np.linspace(0, 1, len(seg))
            x_new = np.linspace(0, 1, self.n_mels)
            pseudo_spec[:, i] = np.interp(x_new, x_old, seg)

        pseudo_spec = (pseudo_spec - pseudo_spec.mean()) / (pseudo_spec.std() + 1e-8)
        return pseudo_spec[np.newaxis, :, :].astype(np.float32)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        spec = self.spectrograms[idx].copy().astype(np.float32)
        label = int(self.labels[idx])

        if self.augment:
            spec = self._augment(spec)

        spec = (spec.astype(np.float32) - np.float32(self.mean)) / np.float32(self.std)

        return torch.as_tensor(spec, dtype=torch.float32), torch.tensor(label, dtype=torch.long)

    def _augment(self, spec: np.ndarray) -> np.ndarray:
        """数据增强"""
        if random.random() < 0.3:
            noise_level = 0.02 * random.random()
            spec += noise_level * np.random.randn(*spec.shape).astype(np.float32)

        if random.random() < 0.2:
            shift = random.randint(-4, 4)
            if shift > 0:
                spec = np.pad(spec, ((0, 0), (0, 0), (shift, 0)),
                              mode="edge")[:, :, :spec.shape[2]]
            elif shift < 0:
                spec = np.pad(spec, ((0, 0), (0, 0), (0, -shift)),
                              mode="edge")[:, :, -shift:]

        return spec

    def get_class_weights(self) -> torch.Tensor:
        """类别权重"""
        labels_list = self.labels.tolist() if isinstance(self.labels, np.ndarray) else self.labels
        count = Counter(labels_list)
        total = len(labels_list)
        weights = torch.zeros(len(self.CLASS_NAMES))
        for i in range(len(self.CLASS_NAMES)):
            weights[i] = total / (len(self.CLASS_NAMES) * max(count.get(i, 1), 1))
        return weights

    def get_class_distribution(self) -> Dict[str, int]:
        """各类别样本数"""
        labels_list = self.labels.tolist() if isinstance(self.labels, np.ndarray) else self.labels
        count = Counter(labels_list)
        return {self.CLASS_NAMES[i]: count.get(i, 0) for i in range(len(self.CLASS_NAMES))}


def create_gpla12_dataloaders(
    dataset: GPLA12Dataset,
    batch_size: int = 16,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_seed: int = 42,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """划分数据集并创建 DataLoader"""
    total = len(dataset)
    n_train = int(total * train_ratio)
    n_val = int(total * val_ratio)
    n_test = total - n_train - n_val

    generator = torch.Generator().manual_seed(random_seed)
    train_ds, val_ds, test_ds = random_split(
        dataset, [n_train, n_val, n_test], generator=generator
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=0, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                             num_workers=0, pin_memory=True)

    print(f"[GPLA-12] Split: train={n_train} | val={n_val} | test={n_test}")
    return train_loader, val_loader, test_loader


# ======================== 快速测试 ========================

if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).parent))

    GPLA12_DIR = Path(
        str(DATASET_ROOT / "GPLA-12")
    )

    print("=== GPLA-12 Dataset Quick Test ===\n")

    dataset = GPLA12Dataset(
        data_dir=str(GPLA12_DIR),
        version="v1",
        augment=True,
        n_mels=64,
    )

    print(f"\nClass distribution:")
    for name, count in dataset.get_class_distribution().items():
        print(f"  {name}: {count}")

    x, y = dataset[0]
    print(f"\nSample shape: {x.shape}  (channels, mel_bands, time_frames)")
    print(f"Label: {dataset.CLASS_NAMES[y]} ({y})")
    print(f"Value range: [{x.min():.2f}, {x.max():.2f}]")

    train_loader, val_loader, test_loader = create_gpla12_dataloaders(
        dataset, batch_size=16
    )
    batch_x, batch_y = next(iter(train_loader))
    print(f"\nBatch shape: {batch_x.shape}")
