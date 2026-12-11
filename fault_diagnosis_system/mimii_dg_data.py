"""
MIMII DG 工业设备声学故障数据集加载器
======================================
MIMII DG (Malfunctioning Industrial Machine Investigation and Inspection
for Domain Generalization) — DCASE 2022 Challenge Task 2 数据集。

设备类型:
  - Valve (阀门)     → PEM 氢气阀门故障
  - Fan (风扇)       → PEM 鼓风机故障
  - Bearing (轴承)   → PEM 旋转机械轴承故障
  - Gearbox (齿轮箱) → PEM 传动齿轮故障

数据格式: .wav, 16kHz, 单声道, 10s/文件
数据集特点:
  - 训练集: 仅正常样本 (unsupervised anomaly detection 标准格式)
  - 测试集: 正常 + 异常样本 (各300个/设备类型)
  - 多 domain section (section_00, 01, 02)

处理策略:
  使用测试集构建多分类数据集 (训练集仅含正常样本,不适合多分类):
  - Class 0: Normal (所有设备的正常样本)
  - Class 1: Valve Fault
  - Class 2: Fan Fault
  - Class 3: Bearing Fault
  - Class 4: Gearbox Fault
"""

from config import DATASET_ROOT
import os
import random
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, random_split

try:
    import librosa
    LIBROSA_AVAILABLE = True
except ImportError:
    LIBROSA_AVAILABLE = False


class MIMIIDGDataset(Dataset):
    """
    MIMII DG 工业设备故障声学数据集。

    将 10 秒音频分段为 1 秒窗口，生成 Mel 频谱图。
    合并 4 种设备的正常/异常样本为 5 分类数据集。
    """

    # 设备名称映射
    MACHINE_TYPES = ["valve", "fan", "bearing", "gearbox"]

    # PEM 故障类别 (5 分类)
    CLASS_NAMES = [
        "Normal",          # 正常 (所有设备)
        "Valve_Fault",     # 阀门故障 → PEM 氢气阀门
        "Fan_Fault",       # 风扇故障 → PEM 鼓风机
        "Bearing_Fault",   # 轴承故障 → PEM 旋转机械
        "Gearbox_Fault",   # 齿轮箱故障 → PEM 传动系统
    ]

    def __init__(
        self,
        data_dir: str,
        machine_types: Optional[List[str]] = None,
        sample_rate: int = 16000,
        segment_duration: float = 1.0,
        hop_duration: float = 0.5,
        n_fft: int = 512,
        hop_length: int = 256,
        n_mels: int = 64,
        augment: bool = False,
        noise_data: Optional[Dict[str, np.ndarray]] = None,
        noise_mix_ratio: float = 0.85,
        random_seed: int = 42,
    ):
        """
        参数:
            data_dir: MIMII DG 数据根目录 (包含 valve/fan/bearing/gearbox 子目录)
            machine_types: 要加载的设备类型列表，默认全部
            sample_rate: 目标采样率
            segment_duration: 每段时长（秒）
            hop_duration: 滑动步长（秒）
            n_fft, hop_length, n_mels: Mel 频谱图参数
            augment: 是否启用数据增强
            noise_data: 工业噪声字典 (可选)
            noise_mix_ratio: 噪声混合信号比例
            random_seed: 随机种子
        """
        self.data_dir = Path(data_dir)
        self.sample_rate = sample_rate
        self.segment_duration = segment_duration
        self.hop_duration = hop_duration
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.n_mels = n_mels
        self.augment = augment
        self.noise_data = noise_data
        self.noise_mix_ratio = noise_mix_ratio

        if machine_types is None:
            machine_types = self.MACHINE_TYPES
        self.machine_types = [m for m in machine_types if (self.data_dir / m / m).exists()]

        random.seed(random_seed)
        np.random.seed(random_seed)

        print(f"[MIMII DG] Scanning: {data_dir}")
        print(f"[MIMII DG] Machine types: {self.machine_types}")

        # 加载并处理所有数据
        self.spectrograms = []
        self.labels = []
        self._load_and_process()

        # 标准化统计量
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

        print(f"\n[MIMII DG OK] {len(self)} samples, "
              f"mean={self.mean:.4f}, std={self.std:.4f}")

    def _load_and_process(self):
        """加载所有设备类型的测试集数据（正常+异常）"""
        segment_len = int(self.segment_duration * self.sample_rate)
        hop_len = int(self.hop_duration * self.sample_rate)

        specs_list = []
        labels_list = []

        # Class 0: Normal (from all machine types)
        for machine in self.machine_types:
            test_dir = self.data_dir / machine / machine / "test"
            if not test_dir.exists():
                print(f"  [!] {machine}/test not found")
                continue

            wavs = sorted(test_dir.glob("*.wav"))
            normal_wavs = [w for w in wavs if "normal" in w.name]
            anomaly_wavs = [w for w in wavs if "anomaly" in w.name]

            fault_class_idx = self.MACHINE_TYPES.index(machine) + 1  # 1-4

            # 正常样本 → Class 0
            for wav_path in normal_wavs:
                segs = self._load_and_segment(wav_path, segment_len, hop_len)
                for seg in segs:
                    mel = self._compute_mel(seg)
                    specs_list.append(mel)
                    labels_list.append(0)  # Normal

            # 异常样本 → Class 1/2/3/4
            for wav_path in anomaly_wavs:
                segs = self._load_and_segment(wav_path, segment_len, hop_len)
                for seg in segs:
                    mel = self._compute_mel(seg)
                    specs_list.append(mel)
                    labels_list.append(fault_class_idx)

            print(f"  {machine}: {len(normal_wavs)} normal + {len(anomaly_wavs)} anomaly wavs")

        self.spectrograms = specs_list
        self.labels = labels_list

    def _load_and_segment(self, wav_path: Path, seg_len: int, hop_len: int) -> List[np.ndarray]:
        """加载 WAV 文件并切分为定长片段"""
        try:
            if LIBROSA_AVAILABLE:
                sig, _ = librosa.load(str(wav_path), sr=self.sample_rate, mono=True)
            else:
                import soundfile as sf
                sig, sr = sf.read(str(wav_path))
                sig = sig.astype(np.float64)
                if sig.ndim > 1:
                    sig = sig.mean(axis=1)

            segments = []
            for start in range(0, len(sig) - seg_len + 1, hop_len):
                segments.append(sig[start:start + seg_len])
            return segments

        except Exception as e:
            print(f"  [!] Error loading {wav_path}: {e}")
            return []

    def _compute_mel(self, waveform: np.ndarray) -> np.ndarray:
        """单通道波形 → Mel 频谱图 (dB 尺度), shape=(1, n_mels, n_frames)"""
        if LIBROSA_AVAILABLE:
            mel = librosa.feature.melspectrogram(
                y=waveform, sr=self.sample_rate,
                n_fft=self.n_fft, hop_length=self.hop_length,
                n_mels=self.n_mels, power=1,
            )
            mel_db = librosa.power_to_db(mel, ref=np.max, top_db=80)
            return mel_db[np.newaxis, :, :]
        else:
            from scipy.signal import stft
            f, t, Zxx = stft(waveform, fs=self.sample_rate,
                             nperseg=self.n_fft, noverlap=self.n_fft - self.hop_length)
            mag = np.abs(Zxx)
            mag_db = 20 * np.log10(np.maximum(mag, 1e-10))
            return mag_db[np.newaxis, :self.n_mels, :]

    def _add_noise_to_spec(self, spec: np.ndarray, noise_type: str) -> np.ndarray:
        """在频谱域混合工业噪声"""
        if self.noise_data is None or noise_type not in self.noise_data:
            return spec

        noise_sig = self.noise_data[noise_type]
        seg_len = int(self.segment_duration * self.sample_rate)

        if len(noise_sig) > seg_len:
            start = random.randint(0, len(noise_sig) - seg_len - 1)
            noise_seg = noise_sig[start:start + seg_len]
        else:
            repeats = seg_len // len(noise_sig) + 1
            noise_seg = np.tile(noise_sig, repeats)[:seg_len]

        noise_spec = self._compute_mel(noise_seg)
        min_frames = min(spec.shape[2], noise_spec.shape[2])
        return (self.noise_mix_ratio * spec[:, :, :min_frames] +
                (1 - self.noise_mix_ratio) * noise_spec[:, :, :min_frames])

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        spec = self.spectrograms[idx].copy().astype(np.float32)
        label = int(self.labels[idx])

        if self.augment:
            spec = self._augment(spec)

        # Z-score 标准化
        spec = (spec.astype(np.float32) - np.float32(self.mean)) / np.float32(self.std)

        return torch.as_tensor(spec, dtype=torch.float32), torch.tensor(label, dtype=torch.long)

    def _augment(self, spec: np.ndarray) -> np.ndarray:
        """数据增强: 高斯噪声 + 时间偏移 + 频率掩蔽 + 工业噪声混合"""
        # 1. 加性高斯噪声
        if random.random() < 0.3:
            noise_level = 0.02 * random.random()
            spec += noise_level * np.random.randn(*spec.shape).astype(np.float32)

        # 2. 时间偏移
        if random.random() < 0.3:
            shift = random.randint(-8, 8)
            if shift > 0:
                spec = np.pad(spec, ((0, 0), (0, 0), (shift, 0)),
                              mode="edge")[:, :, :spec.shape[2]]
            elif shift < 0:
                spec = np.pad(spec, ((0, 0), (0, 0), (0, -shift)),
                              mode="edge")[:, :, -shift:]

        # 3. 频率掩蔽
        if random.random() < 0.2:
            mask_start = random.randint(0, max(1, spec.shape[1] - 8))
            mask_len = random.randint(1, 8)
            spec[:, mask_start:mask_start + mask_len, :] *= random.uniform(0.3, 0.7)

        # 4. 工业噪声混合
        if self.noise_data and random.random() < 0.4:
            noise_type = random.choice(list(self.noise_data.keys()))
            spec = self._add_noise_to_spec(spec, noise_type)

        return spec

    def get_class_weights(self) -> torch.Tensor:
        """计算类别权重 (用于处理类别不平衡)"""
        labels_list = self.labels.tolist() if isinstance(self.labels, np.ndarray) else self.labels
        count = Counter(labels_list)
        total = len(labels_list)
        weights = torch.zeros(len(self.CLASS_NAMES))
        for i in range(len(self.CLASS_NAMES)):
            weights[i] = total / (len(self.CLASS_NAMES) * max(count.get(i, 1), 1))
        return weights

    def get_class_distribution(self) -> Dict[str, int]:
        """返回各类别样本数"""
        labels_list = self.labels.tolist() if isinstance(self.labels, np.ndarray) else self.labels
        count = Counter(labels_list)
        return {self.CLASS_NAMES[i]: count.get(i, 0) for i in range(len(self.CLASS_NAMES))}


def create_mimii_dataloaders(
    dataset: MIMIIDGDataset,
    batch_size: int = 32,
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

    print(f"[MIMII DG] Split: train={n_train} | val={n_val} | test={n_test}")
    return train_loader, val_loader, test_loader


# ======================== 快速测试 ========================

if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).parent))

    from config import INDUSTRIAL_NOISE_DIR, NOISE_TYPES

    MIMII_DG_DIR = Path(
        str(DATASET_ROOT / "MIMII_DG")
    )

    print("=== MIMII DG Dataset Quick Test ===\n")

    # 加载工业噪声（可选）
    noise_data = None
    if INDUSTRIAL_NOISE_DIR.exists():
        from air_compressor_data import load_noise_signals
        noise_data = load_noise_signals(str(INDUSTRIAL_NOISE_DIR), 16000)

    dataset = MIMIIDGDataset(
        data_dir=str(MIMII_DG_DIR),
        sample_rate=16000,
        segment_duration=1.0,
        hop_duration=0.5,
        n_fft=512,
        hop_length=256,
        n_mels=64,
        augment=True,
        noise_data=noise_data,
    )

    print(f"\nClass distribution:")
    for name, count in dataset.get_class_distribution().items():
        print(f"  {name}: {count}")

    print(f"\nClass weights: {dataset.get_class_weights().tolist()}")

    x, y = dataset[0]
    print(f"\nSample shape: {x.shape}  (channels, mel_bands, time_frames)")
    print(f"Label: {dataset.CLASS_NAMES[y]} ({y})")
    print(f"Value range: [{x.min():.2f}, {x.max():.2f}]")

    train_loader, val_loader, test_loader = create_mimii_dataloaders(
        dataset, batch_size=16
    )
    batch_x, batch_y = next(iter(train_loader))
    print(f"\nBatch shape: {batch_x.shape}")
