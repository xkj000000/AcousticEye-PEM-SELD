"""
MIMII 工业设备声学数据集加载器 (完整版)
=======================================
MIMII (Malfunctioning Industrial Machine Investigation and Inspection)
— 日立公司发布的真实工厂设备声音数据集。

设备类型:
  - Valve (阀门)  : 污染/泄漏故障
  - Pump (水泵)   : 异常运行
  - Fan (风扇)    : 旋转不平衡
  - Slide Rail (滑轨): 轨道损坏

数据格式: .wav, 16kHz, 8通道麦克风阵列 (TAMAGO-03), 10s/文件
SNR 级别: 6dB, 0dB, -6dB (我们使用 6dB = 最清晰)

多通道特性: 8 通道同步录音 → 可用于波束成形声源定位!

下载的 6dB 文件: valve (6.9GB), pump (7.7GB), fan (10.2GB)
"""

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


class MIMIIDataset(Dataset):
    """
    MIMII 完整数据集加载器。

    支持:
      - 多通道 (8ch) → 单通道 (取平均或指定通道)
      - 10s 音频 → 1s 滑动窗口 → Mel 频谱图
      - 多分类: Normal + 各设备故障类型
    """

    MACHINE_TYPES = ["valve", "pump", "fan"]

    CLASS_NAMES = [
        "Normal",        # 正常 (所有设备)
        "Valve_Fault",   # 阀门故障
        "Pump_Fault",    # 水泵故障
        "Fan_Fault",     # 风扇故障
    ]

    def __init__(
        self,
        data_dir: str,
        machine_types: Optional[List[str]] = None,
        channel_mode: str = "mean",  # "mean", "first", "all"
        sample_rate: int = 16000,
        segment_duration: float = 1.0,
        hop_duration: float = 0.5,
        n_fft: int = 512,
        hop_length: int = 256,
        n_mels: int = 64,
        augment: bool = False,
        noise_data: Optional[Dict[str, np.ndarray]] = None,
        random_seed: int = 42,
    ):
        """
        参数:
            data_dir: MIMII 数据根目录 (解压后，包含 valve/pump/fan 子目录)
            machine_types: 要加载的设备类型，默认全部
            channel_mode: 多通道处理方式
                - "mean": 取 8 通道平均值 (推荐)
                - "first": 仅使用第一个通道
                - "all": 保留所有通道 (shape: [8, n_mels, n_frames])
            sample_rate: 采样率
            segment_duration: 窗口时长 (秒)
            hop_duration: 滑动步长 (秒)
            n_fft, hop_length, n_mels: Mel 频谱图参数
            augment: 是否启用数据增强
            noise_data: 额外噪声数据
            random_seed: 随机种子
        """
        self.data_dir = Path(data_dir)
        self.channel_mode = channel_mode
        self.sample_rate = sample_rate
        self.segment_duration = segment_duration
        self.hop_duration = hop_duration
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.n_mels = n_mels
        self.augment = augment
        self.noise_data = noise_data

        if machine_types is None:
            machine_types = self.MACHINE_TYPES
        self.machine_types = machine_types

        random.seed(random_seed)
        np.random.seed(random_seed)

        print(f"[MIMII] Scanning: {data_dir}")
        print(f"[MIMII] Machines: {self.machine_types}, Channel mode: {channel_mode}")

        # 加载并处理
        self.spectrograms = []
        self.labels = []
        self._load_and_process()

        # 标准化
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

        print(f"\n[MIMII OK] {len(self)} samples, mean={self.mean:.4f}, std={self.std:.4f}")

    def _load_and_process(self):
        """加载所有设备类型的数据 (normal + anomaly)"""
        segment_len = int(self.segment_duration * self.sample_rate)
        hop_len = int(self.hop_duration * self.sample_rate)

        specs_list = []
        labels_list = []

        for machine in self.machine_types:
            machine_dir = self.data_dir / machine
            if not machine_dir.exists():
                print(f"  [!] {machine} directory not found")
                continue

            # MIMII 结构: machine/model_id/condition/snr_level/*.wav
            # 例: valve/00/normal/6_dB/xxxx.wav
            normal_count = 0
            anomaly_count = 0
            fault_class_idx = self.MACHINE_TYPES.index(machine) + 1  # 1-3

            for model_dir in sorted(machine_dir.iterdir()):
                if not model_dir.is_dir():
                    continue

                for condition in ["normal", "abnormal"]:
                    condition_dir = model_dir / condition
                    if not condition_dir.exists():
                        continue

                    # 查找 SNR 目录 (6_dB, 0_dB, -6_dB 等)
                    for snr_dir in sorted(condition_dir.iterdir()):
                        if not snr_dir.is_dir():
                            continue

                        wav_files = sorted(snr_dir.glob("*.wav"))
                        for wav_path in wav_files:
                            segs = self._load_and_segment(wav_path, segment_len, hop_len)
                            for seg in segs:
                                mel = self._compute_mel(seg)
                                specs_list.append(mel)
                                if condition == "normal":
                                    labels_list.append(0)  # Normal
                                    normal_count += 1
                                else:
                                    labels_list.append(fault_class_idx)
                                    anomaly_count += 1

            print(f"  {machine}: {normal_count} normal + {anomaly_count} anomaly segments")

        self.spectrograms = specs_list
        self.labels = labels_list

    def _load_and_segment(self, wav_path: Path, seg_len: int, hop_len: int) -> List[np.ndarray]:
        """加载 WAV (8ch) 并切分为单通道片段"""
        try:
            if LIBROSA_AVAILABLE:
                sig, _ = librosa.load(str(wav_path), sr=self.sample_rate, mono=False)
            else:
                import soundfile as sf
                sig, _ = sf.read(str(wav_path))
                sig = sig.T.astype(np.float64)  # (channels, samples)

            if sig.ndim == 1:
                # 单通道
                channels = [sig]
            else:
                n_channels = sig.shape[0]

            # 通道处理
            if self.channel_mode == "mean":
                sig_mono = sig.mean(axis=0) if sig.ndim > 1 else sig
            elif self.channel_mode == "first":
                sig_mono = sig[0] if sig.ndim > 1 else sig
            else:
                sig_mono = sig  # 保留所有通道

            # 切分
            segments = []
            n_samples = sig_mono.shape[-1] if sig_mono.ndim > 1 else len(sig_mono)
            for start in range(0, n_samples - seg_len + 1, hop_len):
                if sig_mono.ndim > 1:
                    seg = sig_mono[:, start:start + seg_len]
                else:
                    seg = sig_mono[start:start + seg_len]
                segments.append(seg)

            return segments

        except Exception as e:
            return []

    def _compute_mel(self, waveform: np.ndarray) -> np.ndarray:
        """波形 → Mel 频谱图"""
        if LIBROSA_AVAILABLE:
            if waveform.ndim > 1:
                # 多通道: 逐通道计算后取平均
                mels = []
                for ch in range(waveform.shape[0]):
                    mel = librosa.feature.melspectrogram(
                        y=waveform[ch], sr=self.sample_rate,
                        n_fft=self.n_fft, hop_length=self.hop_length,
                        n_mels=self.n_mels, power=1,
                    )
                    mels.append(librosa.power_to_db(mel, ref=np.max, top_db=80))
                mel_db = np.mean(mels, axis=0)
            else:
                mel = librosa.feature.melspectrogram(
                    y=waveform, sr=self.sample_rate,
                    n_fft=self.n_fft, hop_length=self.hop_length,
                    n_mels=self.n_mels, power=1,
                )
                mel_db = librosa.power_to_db(mel, ref=np.max, top_db=80)
            return mel_db[np.newaxis, :, :]
        else:
            # 简化 fallback
            window = np.hanning(self.n_fft)
            n_frames = (len(waveform) - self.n_fft) // self.hop_length + 1
            spec = np.zeros((self.n_fft // 2, n_frames))
            for i in range(n_frames):
                frame = waveform[i * self.hop_length:i * self.hop_length + self.n_fft] * window
                fft = np.abs(np.fft.rfft(frame))
                spec[:, i] = fft[:self.n_fft // 2]
            spec_db = 20 * np.log10(np.maximum(spec[:self.n_mels, :], 1e-10))
            return spec_db[np.newaxis, :, :]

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
        if random.random() < 0.3:
            spec += 0.02 * random.random() * np.random.randn(*spec.shape).astype(np.float32)
        if random.random() < 0.3:
            shift = random.randint(-8, 8)
            if shift > 0:
                spec = np.pad(spec, ((0, 0), (0, 0), (shift, 0)), mode="edge")[:, :, :spec.shape[2]]
            elif shift < 0:
                spec = np.pad(spec, ((0, 0), (0, 0), (0, -shift)), mode="edge")[:, :, -shift:]
        if random.random() < 0.2:
            s, l = random.randint(0, max(1, spec.shape[1] - 8)), random.randint(1, 8)
            spec[:, s:s + l, :] *= random.uniform(0.3, 0.7)
        return spec

    def get_class_weights(self) -> torch.Tensor:
        labels_list = self.labels.tolist() if isinstance(self.labels, np.ndarray) else self.labels
        count = Counter(labels_list)
        total = len(labels_list)
        weights = torch.zeros(len(self.CLASS_NAMES))
        for i in range(len(self.CLASS_NAMES)):
            weights[i] = total / (len(self.CLASS_NAMES) * max(count.get(i, 1), 1))
        return weights

    def get_class_distribution(self) -> Dict[str, int]:
        labels_list = self.labels.tolist() if isinstance(self.labels, np.ndarray) else self.labels
        count = Counter(labels_list)
        return {self.CLASS_NAMES[i]: count.get(i, 0) for i in range(len(self.CLASS_NAMES))}


if __name__ == "__main__":
    print("=== MIMII Dataset Loader Ready ===")
    print("Run after extracting the downloaded 6_dB_*.zip files.")
    print("Usage:")
    print("  dataset = MIMIIDataset(data_dir='path/to/extracted/MIMII')")
    print("  Supports: 8-channel → beamforming, 4-class classification")
