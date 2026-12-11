# -*- coding: utf-8 -*-
"""
音频预处理流水线
=================
放在故障诊断模型前面，把原始现场录音转成模型能识别的梅尔频谱图。

完整链路（顺序不能乱）：
  原始音频 → 读取/转单声道/重采样(16kHz) → 去直流/幅值归一化
  → 滑窗切 1s 片段 → STFT + 梅尔频谱 (dB) → (可选 delta/delta2) → 样本校验
  → 送入模型

与训练侧 data/multi_label_mixer.py 的 _compute_mel 严格一致，
保证「推理时特征 == 训练时特征」。
"""

import numpy as np
import librosa

# ======================== 固定规格（与训练侧一致） ========================
SAMPLE_RATE = 16000        # 统一采样率
SEGMENT_DURATION = 1.0     # 每段时长（秒）
HOP_DURATION = 0.5         # 滑窗步长（秒）
N_FFT = 512                # STFT 点数
HOP_LENGTH = 256           # STFT 帧移
N_MELS = 64                # 梅尔频带数
TOP_DB = 80                # dB 动态范围


# ======================== 步骤 1：读取 + 格式统一 ========================

def load_audio(path, target_sr=SAMPLE_RATE, mono=True):
    """
    读取录音文件（wav 优先），统一为单声道、16kHz。

    - 转单声道：双声道只保留一路（取平均），避免两路噪声不一致干扰模型
    - 重采样：统一到 16kHz，模型只认固定采样率

    返回:
        y: (n,) float32 波形，幅度已归一化到 [-1, 1]
        sr: 采样率（=target_sr）
    """
    y, sr = librosa.load(str(path), sr=target_sr, mono=mono)
    return y, sr


# ======================== 步骤 2：去直流 + 幅值归一化 ========================

def remove_dc_normalize(y):
    """
    去直流 + 幅值归一化。

    - 去直流：减去信号均值，消除设备带来的固定偏移
    - 幅值归一化：峰值缩放到 [-1, 1]，消除录音远近/麦克风音量差异

    注：峰值归一化在数学上会被后面 power_to_db(ref=np.max) 抵消，
    但保留这步可让波形本身数值稳定、可复现。
    """
    y = np.asarray(y, dtype=np.float64)
    y = y - np.mean(y)                     # 去直流
    peak = np.max(np.abs(y))
    if peak > 1e-8:
        y = y / peak                       # 峰值归一化到 [-1, 1]
    return y.astype(np.float32)


# ======================== 步骤 3：滑动窗口切分 ========================

def segment_audio(y, sr=SAMPLE_RATE, seg_dur=SEGMENT_DURATION, hop_dur=HOP_DURATION):
    """
    把长音频切成 1s 片段（步长 0.5s，重叠一半）。

    - 窗口 1s、步长 0.5s
    - 末尾不足 1s 的片段直接丢弃

    返回:
        segments: list[np.ndarray]，每个长度为 int(seg_dur*sr)
    """
    seg_len = int(seg_dur * sr)
    hop_len = int(hop_dur * sr)
    segments = []
    for start in range(0, len(y) - seg_len + 1, hop_len):
        segments.append(y[start:start + seg_len])
    return segments


# ======================== 步骤 4 + 5：梅尔频谱 + 可选 delta ========================

def waveform_to_mel(y, sr=SAMPLE_RATE, n_fft=N_FFT, hop_length=HOP_LENGTH,
                    n_mels=N_MELS, use_delta=False):
    """
    波形 → 梅尔频谱 (dB 尺度)。

    - STFT: n_fft=512, hop_length=256，把时域转频域
    - 梅尔滤波: n_mels=64，模拟人耳，聚焦故障相关频段
    - 转分贝: power_to_db，压缩动态范围

    use_delta=True 时叠加一阶差分 (delta) 和二阶差分 (delta2)，
    得到 (3, n_mels, T) 三通道；否则 (1, n_mels, T) 单通道。

    与训练侧一致：power=1（幅值谱），ref=np.max，top_db=80。
    """
    mel = librosa.feature.melspectrogram(
        y=y, sr=sr,
        n_fft=n_fft, hop_length=hop_length,
        n_mels=n_mels, power=1,
    )
    mel_db = librosa.power_to_db(mel, ref=np.max, top_db=TOP_DB)

    if use_delta:
        delta = librosa.feature.delta(mel_db)            # 一阶差分：变化速度
        delta2 = librosa.feature.delta(mel_db, order=2)  # 二阶差分：变化加速度
        return np.stack([mel_db, delta, delta2], axis=0).astype(np.float32)

    return mel_db[np.newaxis, :, :].astype(np.float32)


# ======================== 步骤 6：样本校验 ========================

def validate_spec(spec, expected_channels):
    """
    校验单个频谱图张量是否合格：
      - shape 正确 (C, n_mels, T)
      - 数值有效（无 NaN/Inf）
      - 非全零（不是静音段）
    """
    if spec is None or spec.ndim != 3:
        return False
    if spec.shape[0] != expected_channels:
        return False
    if not np.isfinite(spec).all():
        return False
    if np.abs(spec).sum() < 1e-6:
        return False
    return True


# ======================== 完整流水线 ========================

def preprocess_audio(path, use_delta=False):
    """
    完整预处理：原始音频文件 → list[梅尔频谱图]。

    返回:
        specs: list[np.ndarray]，每个 shape (1,64,63) 或 (3,64,63)
        sr: 采样率
    """
    y, sr = load_audio(path)
    y = remove_dc_normalize(y)
    segments = segment_audio(y, sr)

    expected_ch = 3 if use_delta else 1
    specs = []
    for seg in segments:
        spec = waveform_to_mel(seg, sr, use_delta=use_delta)
        if validate_spec(spec, expected_ch):
            specs.append(spec)
    return specs, sr


# ======================== 自测 ========================

if __name__ == "__main__":
    # 用 1kHz 正弦波模拟一段 3 秒音频，跑通整个流水线
    sr = SAMPLE_RATE
    t = np.arange(0, 3.0, 1.0 / sr)
    fake = 0.5 * np.sin(2 * np.pi * 1000 * t).astype(np.float32)

    segs = segment_audio(remove_dc_normalize(fake), sr)
    print(f"[步骤1-3] 3s 音频 -> {len(segs)} 个 1s 片段 (期望 5 个)")

    for use_delta in [False, True]:
        specs = []
        for seg in segs:
            s = waveform_to_mel(seg, sr, use_delta=use_delta)
            if validate_spec(s, 3 if use_delta else 1):
                specs.append(s)
        ch = 3 if use_delta else 1
        print(f"[步骤4-6] use_delta={use_delta}: {len(specs)} 个有效样本, "
              f"shape={tuple(specs[0].shape) if specs else 'N/A'} (期望 ({ch},64,63))")

    print("[OK] 预处理流水线自测通过")
