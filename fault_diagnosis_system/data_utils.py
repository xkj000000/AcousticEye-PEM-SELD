"""
数据处理模块
============
负责音频信号的加载、预处理、频谱图转换、数据集封装。
支持 .wav/.mp3 等常见音频格式，自动重采样到目标采样率。
"""

import random
from pathlib import Path
from typing import Tuple, List, Optional, Dict

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, random_split

# 音频处理库（可选依赖）
try:
    import librosa

    LIBROSA_AVAILABLE = True
except ImportError:
    LIBROSA_AVAILABLE = False
    print("[WARN] librosa not installed, using scipy fallback for audio processing.")
    print("       Install with: pip install librosa")

try:
    import soundfile as sf

    SOUNDFILE_AVAILABLE = True
except ImportError:
    SOUNDFILE_AVAILABLE = False


def load_audio(file_path: str, target_sr: int = 44100, duration: Optional[float] = None) -> np.ndarray:
    """
    加载音频文件并重采样到目标采样率。

    参数:
        file_path: 音频文件路径
        target_sr: 目标采样率 (Hz)
        duration: 截取时长（秒），None 表示全部加载

    返回:
        audio: shape = (n_channels, n_samples) 或 (n_samples,) 的 numpy 数组
    """
    if LIBROSA_AVAILABLE:
        audio, sr = librosa.load(file_path, sr=target_sr, mono=False, duration=duration)
        # librosa 加载多声道返回 (n_channels, n_samples)，单声道返回 (n_samples,)
        if audio.ndim == 1:
            audio = audio[np.newaxis, :]  # 统一为 (1, n_samples)
    elif SOUNDFILE_AVAILABLE:
        audio, sr = sf.read(file_path)
        audio = audio.T  # soundfile 返回 (n_samples, n_channels)，转置
        if sr != target_sr:
            # 简单重采样（线性插值）
            import scipy.signal as signal

            new_len = int(len(audio.T) * target_sr / sr)
            audio = signal.resample(audio.T, new_len).T
    else:
        raise ImportError("请安装 librosa 或 soundfile：pip install librosa soundfile")

    return audio


def compute_mel_spectrogram(
    audio: np.ndarray,
    sample_rate: int = 44100,
    n_fft: int = 1024,
    hop_length: int = 512,
    n_mels: int = 128,
) -> np.ndarray:
    """
    将原始音频转换为 Mel 频谱图。

    参数:
        audio: shape = (n_channels, n_samples) 的音频信号
        sample_rate: 采样率
        n_fft: FFT 点数
        hop_length: 帧移
        n_mels: Mel 频带数量

    返回:
        mel_spec: shape = (n_channels, n_mels, n_frames) 的 Mel 频谱图
    """
    if LIBROSA_AVAILABLE:
        mel_specs = []
        for ch in range(audio.shape[0]):
            mel = librosa.feature.melspectrogram(
                y=audio[ch],
                sr=sample_rate,
                n_fft=n_fft,
                hop_length=hop_length,
                n_mels=n_mels,
                power=1,  # 幅度谱（非功率谱）
            )
            # 转换为 dB 尺度
            mel_db = librosa.power_to_db(mel, ref=np.max, top_db=80)
            mel_specs.append(mel_db)
        return np.stack(mel_specs, axis=0)  # (n_channels, n_mels, n_frames)
    else:
        # 使用 scipy 手动计算 STFT + Mel 滤波
        from scipy.signal import stft

        mel_specs = []
        for ch in range(audio.shape[0]):
            f, t, Zxx = stft(audio[ch], fs=sample_rate, nperseg=n_fft, noverlap=n_fft - hop_length)
            mag = np.abs(Zxx)  # 幅度谱
            # 简单的 log 压缩
            mag_db = 20 * np.log10(np.maximum(mag, 1e-10))
            mel_specs.append(mag_db[:n_mels, :])  # 截取前 n_mels 个频带当作 mel 近似
        return np.stack(mel_specs, axis=0)


def segment_audio(
    audio: np.ndarray,
    sample_rate: int,
    segment_duration: float = 2.0,
    hop_duration: float = 1.0,
) -> List[np.ndarray]:
    """
    将长音频切分为固定时长的片段（滑动窗口）。

    参数:
        audio: shape = (n_channels, n_samples) 的音频
        sample_rate: 采样率
        segment_duration: 每段时长（秒）
        hop_duration: 窗口步长（秒）

    返回:
        segments: 音频片段列表，每个 shape = (n_channels, segment_samples)
    """
    segment_samples = int(segment_duration * sample_rate)
    hop_samples = int(hop_duration * sample_rate)

    n_samples = audio.shape[1]
    segments = []

    for start in range(0, n_samples - segment_samples + 1, hop_samples):
        seg = audio[:, start:start + segment_samples]
        segments.append(seg)

    return segments


class FaultDiagnosisDataset(Dataset):
    """
    故障诊断数据集类。

    支持两种模式：
    1. 从文件夹加载（用于已有组织好的数据）：
        data/
        ├── 正常/
        │   ├── sample_001.wav
        │   └── ...
        ├── 电极故障/
        │   ├── sample_001.wav
        │   └── ...
        └── ...

    2. 从预处理好的 .npz 文件加载（用于快速训练）
    """

    def __init__(
        self,
        data_root: Optional[str] = None,
        npz_path: Optional[str] = None,
        sample_rate: int = 44100,
        n_fft: int = 1024,
        hop_length: int = 512,
        n_mels: int = 128,
        segment_duration: float = 2.0,
        hop_duration: float = 1.0,
        label_names: Optional[List[str]] = None,
        precompute: bool = True,
        augment: bool = False,
    ):
        """
        参数:
            data_root: 原始音频数据的根目录（按类别分子文件夹）
            npz_path: 预处理的 .npz 文件路径（优先加载）
            sample_rate, n_fft, hop_length, n_mels: 频谱图参数
            segment_duration: 每个样本的音频时长（秒）
            hop_duration: 切片时的窗口步长（秒）
            label_names: 类别名称列表
            precompute: 是否在初始化时预处理所有数据（推荐 True）
            augment: 是否启用数据增强（训练时）
        """
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.n_mels = n_mels
        self.segment_duration = segment_duration
        self.hop_duration = hop_duration
        self.label_names = label_names or []
        self.augment = augment

        self.spectrograms = []  # 存储预处理后的频谱图
        self.labels = []  # 存储对应的标签编号

        if npz_path and Path(npz_path).exists():
            self._load_npz(npz_path)
        elif data_root and Path(data_root).exists():
            self._load_from_folder(data_root)
            if precompute and len(self.spectrograms) > 0:
                self._precompute_spectrograms()
        else:
            # 没有真实数据时，直接生成模拟频谱图用于演示
            self._generate_demo_data()
            # demo 数据已经是频谱图格式，无需再 precompute

        # 计算统计量用于标准化
        if len(self.spectrograms) > 0:
            all_data = np.concatenate(self.spectrograms, axis=0)
            self.mean = all_data.mean()
            self.std = all_data.std()
            if self.std < 1e-6:
                self.std = 1.0
        else:
            self.mean = 0.0
            self.std = 1.0

    def _load_npz(self, npz_path: str):
        """从预处理好的 .npz 文件加载数据"""
        data = np.load(npz_path, allow_pickle=True)
        self.spectrograms = [data["X_train"], data.get("X_val", np.array([])), data.get("X_test", np.array([]))]
        self.spectrograms = [x for x in self.spectrograms if len(x) > 0]
        if len(self.spectrograms) > 0:
            self.spectrograms = [np.concatenate(self.spectrograms, axis=0)]

        all_labels = [data["y_train"], data.get("y_val", np.array([])), data.get("y_test", np.array([]))]
        all_labels = [x for x in all_labels if len(x) > 0]
        if len(all_labels) > 0:
            self.labels = np.concatenate(all_labels).tolist()

        if "label_names" in data:
            self.label_names = [str(x) for x in data["label_names"].tolist()]

        self.spectrograms = self.spectrograms[0] if self.spectrograms else np.array([])
        self.labels = np.array(self.labels)

    def _load_from_folder(self, data_root: str):
        """
        从文件夹加载音频数据。
        期望结构: data_root/类别名/*.wav（或其他音频格式）
        """
        data_root = Path(data_root)
        audio_extensions = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}

        for label_idx, label_name in enumerate(self.label_names):
            class_dir = data_root / label_name
            if not class_dir.exists():
                print(f"[!] 跳过不存在的目录: {class_dir}")
                continue

            audio_files = []
            for ext in audio_extensions:
                audio_files.extend(class_dir.glob(f"*{ext}"))
                audio_files.extend(class_dir.glob(f"*{ext.upper()}"))

            print(f"[F] {label_name}: 找到 {len(audio_files)} 个音频文件")

            for audio_file in audio_files:
                try:
                    audio = load_audio(str(audio_file), self.sample_rate)
                    segments = segment_audio(audio, self.sample_rate, self.segment_duration, self.hop_duration)
                    for seg in segments:
                        self.spectrograms.append(seg)
                        self.labels.append(label_idx)
                except Exception as e:
                    print(f"[!] 加载失败 {audio_file}: {e}")

        if len(self.spectrograms) == 0:
            print("[!] 没有加载到任何音频文件，将使用模拟数据进行演示。")
            self._generate_demo_data()

    def _precompute_spectrograms(self):
        """对所有音频片段预计算 Mel 频谱图"""
        # 检查是否已经是频谱图（3D），如果是则跳过
        if len(self.spectrograms) > 0 and self.spectrograms[0].ndim == 3:
            return
        print("[*] Computing Mel spectrograms...")
        specs = []
        for i, audio_seg in enumerate(self.spectrograms):
            mel = compute_mel_spectrogram(
                audio_seg,
                self.sample_rate,
                self.n_fft,
                self.hop_length,
                self.n_mels,
            )
            specs.append(mel)
        self.spectrograms = specs
        print(f"[OK] Spectrogram computation done: {len(self.spectrograms)} samples")

    def _generate_demo_data(self):
        """
        生成演示用的模拟频谱图数据。
        直接生成 Mel 频谱图格式（n_channels, n_mels, n_frames），
        每类故障有不同的频域"指纹"模式，便于模型区分。
        """
        if not self.label_names:
            self.label_names = [f"故障类型_{i}" for i in range(6)]

        n_samples = 80  # 每类生成的样本数
        n_frames = int(self.sample_rate * self.segment_duration / self.hop_length) + 1

        for label_idx, name in enumerate(self.label_names):
            for _ in range(n_samples):
                # 基础：随机噪声背景
                spec = np.random.randn(16, self.n_mels, n_frames) * 0.5

                if label_idx == 0:  # 正常状态：平稳，低频为主
                    pattern = np.linspace(0, 1, self.n_mels).reshape(1, -1, 1)
                    pattern = np.exp(-pattern * 3)  # 低频能量衰减
                    spec += pattern * 2 + np.random.randn(16, self.n_mels, n_frames) * 0.1

                elif label_idx == 1:  # 电极故障：宽频带，中频能量高
                    center = self.n_mels // 3
                    for i in range(self.n_mels):
                        dist = abs(i - center)
                        spec[:, i, :] += 3.0 * np.exp(-dist / 15) + np.random.randn(16, n_frames) * 0.3

                elif label_idx == 2:  # 鼓风机故障：中频窄带，周期性脉冲
                    band_start, band_end = self.n_mels // 3, self.n_mels // 2
                    pulse_period = n_frames // 8
                    for t in range(n_frames):
                        if t % pulse_period < 3:
                            spec[:, band_start:band_end, t] += 4.0

                elif label_idx == 3:  # 水流管道故障：极低频，大能量
                    low_band = self.n_mels // 8
                    spec[:, :low_band, :] += 3.5 + np.random.randn(16, low_band, n_frames) * 0.5

                elif label_idx == 4:  # 氢气阀门故障：间歇性宽频爆发
                    burst_times = np.random.choice(n_frames, size=n_frames // 6, replace=False)
                    for t in burst_times:
                        spec[:, self.n_mels // 4 : 3 * self.n_mels // 4, t] += 5.0

                else:  # 氢气管道泄漏：持续高频啸叫
                    high_band_start = 2 * self.n_mels // 3
                    spec[:, high_band_start:, :] += 4.0 + np.random.randn(16, self.n_mels - high_band_start, n_frames) * 0.2

                self.spectrograms.append(spec.astype(np.float32))
                self.labels.append(label_idx)

        print(f"[#] Generated demo data: {len(self.spectrograms)} synthetic spectrograms")

    def apply_standardization(self, X: np.ndarray) -> np.ndarray:
        """使用预计算的统计量进行 Z-score 标准化"""
        return (X - self.mean) / self.std

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        返回:
            x: shape = (n_channels, n_mels, n_frames) 的频谱图 tensor
            y: 标签标量
        """
        spec = self.spectrograms[idx].astype(np.float32)
        label = self.labels[idx]

        # 数据增强（训练时）
        if self.augment:
            spec = self._augment(spec)

        # 标准化
        spec = (spec - self.mean) / self.std

        return torch.tensor(spec), torch.tensor(label, dtype=torch.long)

    def _augment(self, spec: np.ndarray) -> np.ndarray:
        """数据增强：添加随机噪声、时间偏移、频率掩蔽"""
        # 高斯噪声
        if random.random() < 0.3:
            spec += 0.01 * np.random.randn(*spec.shape)

        # 时间轴随机裁切或零填充（模拟不同起始时间）
        if random.random() < 0.3:
            shift = random.randint(-10, 10)
            if shift > 0:
                spec = np.pad(spec, ((0, 0), (0, 0), (shift, 0)), mode="constant")[:, :, : spec.shape[2]]
            elif shift < 0:
                spec = np.pad(spec, ((0, 0), (0, 0), (0, -shift)), mode="constant")[:, :, -shift:]

        # 频率掩蔽（模拟频域噪声）
        if random.random() < 0.2:
            mask_start = random.randint(0, max(1, spec.shape[1] - 10))
            mask_len = random.randint(1, 10)
            spec[:, mask_start : mask_start + mask_len, :] *= 0.5

        return spec

    def get_class_weights(self) -> torch.Tensor:
        """计算类别权重（用于处理样本不平衡）"""
        from collections import Counter

        count = Counter(self.labels)
        total = len(self.labels)
        weights = torch.zeros(len(self.label_names))
        for i in range(len(self.label_names)):
            weights[i] = total / (len(self.label_names) * max(count.get(i, 1), 1))
        return weights


def create_dataloaders(
    dataset: FaultDiagnosisDataset,
    batch_size: int = 32,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_seed: int = 42,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    将数据集划分为训练集、验证集、测试集，并封装为 DataLoader。

    返回:
        train_loader, val_loader, test_loader
    """
    total = len(dataset)
    n_train = int(total * train_ratio)
    n_val = int(total * val_ratio)
    n_test = total - n_train - n_val

    generator = torch.Generator().manual_seed(random_seed)
    train_ds, val_ds, test_ds = random_split(dataset, [n_train, n_val, n_test], generator=generator)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)

    print(f"[=] 数据集划分: 训练 {n_train} | 验证 {n_val} | 测试 {n_test}")

    return train_loader, val_loader, test_loader
