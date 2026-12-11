"""
AirCompressor 声学故障数据集加载器
==================================
基于真实空压机故障音频数据集（1800 个 .wav 文件，8 类故障声音）。
这是与 PEM 电解水制氢设备最接近的真实声学数据集。

数据来源: MATLAB BiLSTM 故障检测系统 (使用深度学习分类进行故障检测)
参考系统: YAMNet 工业噪声检测系统（数据增强策略）、音频异常检测器（特征提取）

数据格式: .wav, 16kHz, 单声道, 3.125s/文件, 16-bit PCM
类别: Bearing, Flywheel, Healthy, LIV, LOV, NRV, Piston, Riderbelt (各225个)
噪声增强: 混入工业噪音（工厂/人声/粉红/白噪声）
"""

from config import DATASET_ROOT
import os
import random
from collections import defaultdict
from pathlib import Path
from typing import List, Tuple, Dict, Optional

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, random_split

try:
    import librosa
    LIBROSA_AVAILABLE = True
except ImportError:
    LIBROSA_AVAILABLE = False

try:
    import soundfile as sf
    SOUNDFILE_AVAILABLE = True
except ImportError:
    SOUNDFILE_AVAILABLE = False


# ======================== 噪声加载 ========================

def load_noise_signals(noise_dir: str, target_sr: int = 16000) -> Dict[str, np.ndarray]:
    """
    加载工业噪声 .mat 文件，重采样到目标采样率。

    返回:
        {"factory1": ndarray, "factory2": ndarray, "babble": ndarray, ...}
    """
    import scipy.io
    noise_dir = Path(noise_dir)
    noise_data = {}

    for nf in noise_dir.glob("*.mat"):
        name = nf.stem
        mat = scipy.io.loadmat(str(nf))
        data_key = [k for k in mat.keys() if not k.startswith("__")][0]
        sig = mat[data_key].flatten().astype(np.float64)

        # 归一化到 [-1, 1]
        max_abs = np.max(np.abs(sig))
        if max_abs > 0:
            sig = sig / max_abs

        # 假设原始采样率为 16kHz（与 AirCompressor 一致）
        assumed_sr = 16000
        if target_sr != assumed_sr and LIBROSA_AVAILABLE:
            sig = librosa.resample(sig, orig_sr=assumed_sr, target_sr=target_sr)

        noise_data[name] = sig

    return noise_data


# ======================== AirCompressor Dataset ========================

class AirCompressorDataset(Dataset):
    """
    空压机故障音频数据集 PyTorch Dataset。

    处理流程:
      .wav 音频 → 分段窗口 → Mel 频谱图 → Z-score 标准化 → Tensor

    可选噪声增强: 混入工业背景噪声模拟 PEM 制氢车间真实环境。
    """

    def __init__(
        self,
        data_dir: str,
        noise_dir: Optional[str] = None,
        class_names: Optional[List[str]] = None,
        sample_rate: int = 16000,
        segment_duration: float = 1.0,
        hop_duration: float = 0.5,
        n_fft: int = 512,
        hop_length: int = 256,
        n_mels: int = 64,
        augment: bool = False,
        noise_mix_ratio: float = 0.85,
        denoise_method: Optional[str] = None,
        random_seed: int = 42,
    ):
        """
        参数:
            data_dir: AirCompressor 数据根目录
            noise_dir: 工业噪声数据目录（可选）
            class_names: 类别名称列表
            sample_rate: 目标采样率
            segment_duration: 每段时长（秒）
            hop_duration: 滑动步长（秒）
            n_fft, hop_length, n_mels: Mel 频谱图参数
            augment: 是否启用数据增强
            noise_mix_ratio: 噪声混合时信号保留比例
            denoise_method: 噪声预过滤方法 ("wiener", "spectral_sub", None)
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
        self.noise_mix_ratio = noise_mix_ratio
        self.denoise_method = denoise_method

        # 自动发现类别
        if class_names is None:
            self.class_names = sorted([
                d.name for d in self.data_dir.iterdir()
                if d.is_dir() and not d.name.startswith('.')
            ])
        else:
            self.class_names = class_names

        random.seed(random_seed)
        np.random.seed(random_seed)

        # 扫描数据文件
        print(f"[=] Scanning AirCompressor dataset: {data_dir}")
        self.class_files = {}
        for cls_name in self.class_names:
            cls_dir = self.data_dir / cls_name
            if cls_dir.exists():
                wavs = sorted(cls_dir.glob("*.wav"))
                self.class_files[cls_name] = wavs
                print(f"  {cls_name}: {len(wavs)} wav files")
            else:
                print(f"  [!] {cls_name}: directory not found")
                self.class_files[cls_name] = []

        # 加载工业噪声
        self.noise_data = None
        if noise_dir and os.path.isdir(noise_dir):
            print(f"\n[=] Loading industrial noise...")
            self.noise_data = load_noise_signals(noise_dir, sample_rate)
            for name, sig in self.noise_data.items():
                print(f"  [Noise] {name}: {len(sig)/sample_rate:.1f}s")

        # 加载去噪模块
        self.denoiser = None
        if denoise_method and LIBROSA_AVAILABLE:
            try:
                from noise_filter import AudioDenoiser
                self.denoiser = AudioDenoiser(sample_rate)
                print(f"  [Filter] Denoise method: {denoise_method}")
            except ImportError:
                print(f"  [!] noise_filter module not available, skipping denoising")

        # 加载并处理所有数据
        self.spectrograms = []
        self.labels = []
        self._load_and_process()

        # 计算标准化统计量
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

        print(f"\n[OK] AirCompressor Dataset: {len(self)} samples, "
              f"mean={self.mean:.4f}, std={self.std:.4f}")

    def _load_and_process(self):
        """加载音频文件，分段并生成频谱图"""
        segment_len = int(self.segment_duration * self.sample_rate)
        hop_len = int(self.hop_duration * self.sample_rate)

        specs_list = []
        labels_list = []

        for cls_idx, cls_name in enumerate(self.class_names):
            for wav_path in self.class_files.get(cls_name, []):
                try:
                    # 加载音频
                    if LIBROSA_AVAILABLE:
                        sig, sr = librosa.load(str(wav_path), sr=self.sample_rate, mono=True)
                    elif SOUNDFILE_AVAILABLE:
                        sig, sr = sf.read(str(wav_path))
                        sig = sig.astype(np.float64)
                        if sig.ndim > 1:
                            sig = sig.mean(axis=1)  # 转单声道
                    else:
                        continue

                    # 去噪（可选）
                    if self.denoiser is not None:
                        sig = self.denoiser.denoise(sig, method=self.denoise_method)

                    # 滑动窗口分段
                    n_samples = len(sig)
                    for start in range(0, n_samples - segment_len + 1, hop_len):
                        seg = sig[start:start + segment_len]
                        mel_spec = self._compute_mel(seg)
                        specs_list.append(mel_spec)
                        labels_list.append(cls_idx)

                except Exception as e:
                    print(f"  [!] Error loading {wav_path}: {e}")

        self.spectrograms = specs_list
        self.labels = labels_list

    def _compute_mel(self, waveform: np.ndarray) -> np.ndarray:
        """
        将单通道波形转换为 Mel 频谱图 (dB 尺度)。

        返回: shape = (1, n_mels, n_frames)
        """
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
        """在频谱域混合工业噪声（模拟工厂环境）"""
        if self.noise_data is None or noise_type not in self.noise_data:
            return spec

        noise_sig = self.noise_data[noise_type]
        seg_len = int(self.segment_duration * self.sample_rate)

        # 随机选取噪声片段
        if len(noise_sig) > seg_len:
            start = random.randint(0, len(noise_sig) - seg_len - 1)
            noise_seg = noise_sig[start:start + seg_len]
        else:
            repeats = seg_len // len(noise_sig) + 1
            noise_seg = np.tile(noise_sig, repeats)[:seg_len]

        noise_spec = self._compute_mel(noise_seg)
        min_frames = min(spec.shape[2], noise_spec.shape[2])
        spec_aligned = spec[:, :, :min_frames]
        noise_aligned = noise_spec[:, :, :min_frames]

        return self.noise_mix_ratio * spec_aligned + (1 - self.noise_mix_ratio) * noise_aligned

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        spec = self.spectrograms[idx].copy().astype(np.float32)
        label = int(self.labels[idx])

        if self.augment:
            spec = self._augment(spec)

        # Z-score 标准化（确保 float32）
        spec = (spec.astype(np.float32) - np.float32(self.mean)) / np.float32(self.std)

        return torch.as_tensor(spec, dtype=torch.float32), torch.tensor(label, dtype=torch.long)

    def _augment(self, spec: np.ndarray) -> np.ndarray:
        """
        数据增强（参考 MATLAB 系统和 YAMNet 系统）:
          - 加性高斯噪声
          - 时间轴随机偏移
          - 频率掩蔽
          - 混入工业背景噪声
        """
        # 1. 高斯噪声（30% 概率，自适应强度）
        if random.random() < 0.3:
            noise_level = 0.02 * random.random()
            spec += noise_level * np.random.randn(*spec.shape).astype(np.float32)

        # 2. 时间偏移（30% 概率）
        if random.random() < 0.3:
            shift = random.randint(-8, 8)
            if shift > 0:
                spec = np.pad(spec, ((0, 0), (0, 0), (shift, 0)),
                              mode="edge")[:, :, :spec.shape[2]]
            elif shift < 0:
                spec = np.pad(spec, ((0, 0), (0, 0), (0, -shift)),
                              mode="edge")[:, :, -shift:]

        # 3. 频率掩蔽（20% 概率）
        if random.random() < 0.2:
            mask_start = random.randint(0, max(1, spec.shape[1] - 8))
            mask_len = random.randint(1, 8)
            spec[:, mask_start:mask_start + mask_len, :] *= random.uniform(0.3, 0.7)

        # 4. 混入工业背景噪声（40% 概率）
        if self.noise_data and random.random() < 0.4:
            noise_type = random.choice(list(self.noise_data.keys()))
            spec = self._add_noise_to_spec(spec, noise_type)

        return spec

    def get_class_weights(self) -> torch.Tensor:
        """计算类别权重"""
        from collections import Counter
        labels_list = self.labels.tolist() if isinstance(self.labels, np.ndarray) else self.labels
        count = Counter(labels_list)
        total = len(labels_list)
        weights = torch.zeros(len(self.class_names))
        for i in range(len(self.class_names)):
            weights[i] = total / (len(self.class_names) * max(count.get(i, 1), 1))
        return weights

    def get_class_distribution(self) -> Dict[str, int]:
        """返回各类别样本数"""
        labels_list = self.labels.tolist() if isinstance(self.labels, np.ndarray) else self.labels
        from collections import Counter
        count = Counter(labels_list)
        return {self.class_names[i]: count.get(i, 0) for i in range(len(self.class_names))}


# ======================== DataLoader ========================

def create_aircompressor_dataloaders(
    dataset: AirCompressorDataset,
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

    print(f"[=] Split: train={n_train} | val={n_val} | test={n_test}")
    return train_loader, val_loader, test_loader


# ======================== 快速测试 ========================

if __name__ == "__main__":
    print("=== AirCompressor Dataset Quick Test ===\n")

    AIRCOMPRESSOR_DIR = Path(
        str(DATASET_ROOT / "使用深度学习分类进行故障检测/faultDetection/AirCompressorDataset")
    )
    NOISE_DIR = Path(
        str(DATASET_ROOT / "工业噪音")
    )

    CLASS_NAMES = ["Bearing", "Flywheel", "Healthy", "LIV", "LOV", "NRV", "Piston", "Riderbelt"]

    dataset = AirCompressorDataset(
        data_dir=str(AIRCOMPRESSOR_DIR),
        noise_dir=str(NOISE_DIR) if NOISE_DIR.exists() else None,
        class_names=CLASS_NAMES,
        sample_rate=16000,
        segment_duration=1.0,
        hop_duration=0.5,
        n_fft=512,
        hop_length=256,
        n_mels=64,
        augment=True,
    )

    print(f"\nClass distribution:")
    for name, count in dataset.get_class_distribution().items():
        print(f"  {name}: {count}")

    x, y = dataset[0]
    print(f"\nSample shape: {x.shape}  (channels, mel_bands, time_frames)")
    print(f"Label: {CLASS_NAMES[y]} ({y})")
    print(f"Value range: [{x.min():.2f}, {x.max():.2f}]")

    train_loader, val_loader, test_loader = create_aircompressor_dataloaders(
        dataset, batch_size=16
    )
    batch_x, batch_y = next(iter(train_loader))
    print(f"\nBatch shape: {batch_x.shape}")
