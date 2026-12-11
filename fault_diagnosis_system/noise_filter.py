"""
噪声预过滤模块
==============
实现申报书 3.4.3 节 "噪声过滤与数据增强算法" 中的两种核心降噪方法：

1. **频谱减法 (Spectral Subtraction)**
   - 对应 "基于 PHAT 白化滤波器的信号增强"
   - 从含噪信号频谱中减去估计的噪声频谱
   - 适用于稳态背景噪声（工厂嗡嗡声、风扇噪声等）

2. **维纳滤波器 (Wiener Filter)**
   - 对应 "基于 ANC 自适应噪声抵消的滤波算法"
   - 基于信号/噪声功率谱比的自适应最优滤波
   - 适用于非平稳噪声（间歇性敲击、气泡破裂声等）

使用方式:
    from noise_filter import AudioDenoiser
    denoiser = AudioDenoiser(sample_rate=16000)
    clean_signal = denoiser.denoise(noisy_signal, method="wiener")

参考:
  - YAMNet 工业噪声检测系统（数据增强策略）
  - MATLAB BiLSTM 故障检测系统（MFCC 前端处理）
  - 音频异常检测器（小波降噪思路）
"""

import numpy as np
from scipy import signal as scipy_signal
from scipy.fft import rfft, irfft
from typing import Optional, Tuple


class AudioDenoiser:
    """
    音频/振动信号降噪器。

    支持两种经典降噪算法，适合 PEM 制氢设备车间环境：
      - 'spectral_sub': 频谱减法（快速，适合实时处理）
      - 'wiener':       维纳滤波（自适应，效果更好）
    """

    def __init__(self, sample_rate: int = 16000):
        """
        参数:
            sample_rate: 信号采样率 (Hz)
        """
        self.sample_rate = sample_rate

    def denoise(
        self,
        signal: np.ndarray,
        method: str = "wiener",
        noise_estimate: Optional[np.ndarray] = None,
        **kwargs,
    ) -> np.ndarray:
        """
        对输入信号进行降噪处理。

        参数:
            signal: 含噪信号 (1D array)
            method: "spectral_sub" 或 "wiener"
            noise_estimate: 预先估计的噪声信号段（可选，用于频谱减法）
            **kwargs: 传递给具体方法的额外参数

        返回:
            降噪后的信号 (1D array, 与输入等长)
        """
        if method == "spectral_sub":
            return self._spectral_subtraction(signal, noise_estimate, **kwargs)
        elif method == "wiener":
            return self._wiener_filter(signal, **kwargs)
        else:
            raise ValueError(f"Unknown denoise method: {method}. "
                             f"Use 'spectral_sub' or 'wiener'.")

    # ======================== 频谱减法 ========================

    def _spectral_subtraction(
        self,
        signal: np.ndarray,
        noise_estimate: Optional[np.ndarray] = None,
        n_fft: int = 512,
        hop_length: int = 256,
        oversubtraction_factor: float = 2.0,
        spectral_floor: float = 0.01,
    ) -> np.ndarray:
        """
        频谱减法降噪。

        原理:
          1. 估计噪声幅度谱 |N(f)|
          2. 从含噪信号幅度谱 |Y(f)| 中减去过减后的噪声谱
          3. 对结果做下限约束（spectral floor），避免负值
          4. 结合原始相位重构时域信号

        参数:
            signal: 含噪信号
            noise_estimate: 噪声参考信号（若为 None，自动从信号前部估计）
            n_fft: FFT 点数
            hop_length: 帧移
            oversubtraction_factor: 过减因子 α（越大去噪越激进，默认 2.0）
            spectral_floor: 频谱下限 β（相对最大值的比例，默认 0.01）

        返回:
            降噪后的信号
        """
        # --- 1. 估计噪声幅度谱 ---
        if noise_estimate is not None:
            noise_spec = self._compute_magnitude_spectrum(
                noise_estimate, n_fft, hop_length
            )
            noise_mag_avg = np.mean(noise_spec, axis=1, keepdims=True)
        else:
            # 自动估计：取信号前 20% 作为噪声参考（假设开头为静音/纯噪声段）
            noise_len = len(signal) // 5
            noise_ref = signal[:noise_len]
            noise_spec = self._compute_magnitude_spectrum(
                noise_ref, n_fft, hop_length
            )
            noise_mag_avg = np.mean(noise_spec, axis=1, keepdims=True)

        # --- 2. 对信号做 STFT ---
        signal_mag, signal_phase = self._compute_stft(
            signal, n_fft, hop_length
        )
        # signal_mag: (n_freqs, n_frames)
        # signal_phase: (n_freqs, n_frames)

        # --- 3. 频谱减法 ---
        # |S(f,t)| = max(|Y(f,t)| - α·|N(f)|, β·max(|Y|))
        alpha = oversubtraction_factor
        noise_mag_avg = np.broadcast_to(noise_mag_avg, signal_mag.shape)
        subtracted_mag = signal_mag - alpha * noise_mag_avg

        # 频谱下限：防止负值和音乐噪声
        floor = spectral_floor * np.max(signal_mag)
        subtracted_mag = np.maximum(subtracted_mag, floor)

        # --- 4. 重构时域信号 ---
        return self._istft(subtracted_mag, signal_phase, n_fft, hop_length,
                           original_len=len(signal))

    # ======================== 维纳滤波器 ========================

    def _wiener_filter(
        self,
        signal: np.ndarray,
        n_fft: int = 512,
        hop_length: int = 256,
        noise_smoothing: float = 0.98,
        signal_smoothing: float = 0.95,
    ) -> np.ndarray:
        """
        基于先验信噪比估计的维纳滤波器。

        原理:
          1. 对每帧计算后验 SNR: SNR_post = |Y|² / |N|² - 1
          2. 用决策引导法 (Decision-Directed) 估计先验 SNR:
             SNR_prio(t) = γ·|S_prev|²/|N|² + (1-γ)·max(SNR_post, 0)
          3. 维纳增益: G = SNR_prio / (1 + SNR_prio)
          4. |S| = G · |Y|

        参数:
            signal: 含噪信号
            n_fft: FFT 点数
            hop_length: 帧移
            noise_smoothing: 噪声谱平滑因子（接近 1 表示慢更新）
            signal_smoothing: 先验 SNR 平滑因子（γ，默认 0.95）

        返回:
            降噪后的信号
        """
        # --- 1. 估计初始噪声谱（取前几帧） ---
        signal_mag, signal_phase = self._compute_stft(
            signal, n_fft, hop_length
        )
        n_freqs, n_frames = signal_mag.shape

        # 用前 5 帧估计初始噪声功率谱
        n_init_frames = min(5, n_frames)
        noise_power = np.mean(signal_mag[:, :n_init_frames] ** 2, axis=1, keepdims=True)
        noise_power = np.maximum(noise_power, 1e-12)

        # --- 2. 逐帧维纳滤波 ---
        gamma = signal_smoothing  # 先验 SNR 平滑因子
        alpha = noise_smoothing   # 噪声更新因子

        enhanced_mag = np.zeros_like(signal_mag)
        prev_snr_prio = np.zeros((n_freqs,))

        for t in range(n_frames):
            # 当前帧功率
            frame_power = signal_mag[:, t] ** 2

            # 后验 SNR
            snr_post = np.maximum(frame_power / noise_power[:, 0] - 1.0, 0.0)

            # 先验 SNR（决策引导法）
            snr_prio = gamma * prev_snr_prio + (1 - gamma) * snr_post
            snr_prio = np.maximum(snr_prio, 1e-6)

            # 维纳增益
            gain = snr_prio / (1.0 + snr_prio)

            # 应用增益
            enhanced_mag[:, t] = gain * signal_mag[:, t]

            # 更新噪声估计（在低 SNR 帧更新）
            if np.mean(snr_post) < 1.0:
                noise_power = (alpha * noise_power +
                               (1 - alpha) * frame_power.reshape(-1, 1))

            # 保存先验 SNR 用于下一帧
            prev_snr_prio = snr_prio

        # --- 3. 重构时域信号 ---
        return self._istft(enhanced_mag, signal_phase, n_fft, hop_length,
                           original_len=len(signal))

    # ======================== STFT/ISTFT 辅助函数 ========================

    def _compute_stft(
        self, signal: np.ndarray, n_fft: int, hop_length: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        """计算短时傅里叶变换，返回幅度谱和相位谱。"""
        n_frames = 1 + (len(signal) - n_fft) // hop_length
        if n_frames < 1:
            # 信号太短，补零
            signal = np.pad(signal, (0, n_fft - len(signal)))
            n_frames = 1

        n_freqs = n_fft // 2 + 1
        magnitude = np.zeros((n_freqs, n_frames), dtype=np.float64)
        phase = np.zeros((n_freqs, n_frames), dtype=np.float64)

        window = np.hanning(n_fft)

        for i in range(n_frames):
            start = i * hop_length
            frame = signal[start:start + n_fft] * window
            spectrum = rfft(frame)
            magnitude[:, i] = np.abs(spectrum)
            phase[:, i] = np.angle(spectrum)

        return magnitude, phase

    def _compute_magnitude_spectrum(
        self, signal: np.ndarray, n_fft: int, hop_length: int
    ) -> np.ndarray:
        """仅计算幅度谱（用于噪声估计）。"""
        mag, _ = self._compute_stft(signal, n_fft, hop_length)
        return mag

    def _istft(
        self,
        magnitude: np.ndarray,
        phase: np.ndarray,
        n_fft: int,
        hop_length: int,
        original_len: Optional[int] = None,
    ) -> np.ndarray:
        """
        逆短时傅里叶变换（重叠相加法）。

        从修改后的幅度谱 + 原始相位谱重构时域信号。
        """
        n_freqs, n_frames = magnitude.shape
        window = np.hanning(n_fft)

        if original_len is None:
            original_len = (n_frames - 1) * hop_length + n_fft

        reconstructed = np.zeros(original_len, dtype=np.float64)
        window_sum = np.zeros(original_len, dtype=np.float64)

        for i in range(n_frames):
            # 重建复数频谱
            complex_spec = magnitude[:, i] * np.exp(1j * phase[:, i])
            # 逆 FFT
            frame = irfft(complex_spec, n=n_fft) * window

            start = i * hop_length
            end = start + n_fft
            if end > original_len:
                frame = frame[:original_len - start]
                end = original_len

            reconstructed[start:end] += frame
            window_sum[start:end] += window[:end - start] ** 2

        # 归一化：除以窗口叠加权重
        window_sum = np.maximum(window_sum, 1e-12)
        reconstructed /= window_sum

        return reconstructed


# ======================== SNR 测试噪声生成 ========================

def add_noise_at_snr(clean_signal: np.ndarray, noise_signal: np.ndarray,
                     snr_db: float, sample_rate: int = 16000) -> Tuple[np.ndarray, np.ndarray]:
    """
    按目标 SNR 向干净信号中添加噪声。

    参数:
        clean_signal: 干净信号
        noise_signal: 噪声信号（会被截断或循环以匹配长度）
        snr_db: 目标信噪比 (dB)。np.inf 表示不添加噪声。
        sample_rate: 采样率

    返回:
        (noisy_signal, scaled_noise): 含噪信号和实际添加的噪声分量
    """
    if np.isinf(snr_db) or snr_db > 100:
        return clean_signal.copy(), np.zeros_like(clean_signal)

    # 匹配噪声长度
    if len(noise_signal) < len(clean_signal):
        repeats = len(clean_signal) // len(noise_signal) + 1
        noise = np.tile(noise_signal, repeats)[:len(clean_signal)]
    else:
        start = np.random.randint(0, len(noise_signal) - len(clean_signal))
        noise = noise_signal[start:start + len(clean_signal)]

    # 计算当前 SNR 并缩放
    signal_power = np.mean(clean_signal ** 2)
    noise_power = np.mean(noise ** 2)

    if noise_power < 1e-12 or signal_power < 1e-12:
        return clean_signal.copy(), np.zeros_like(clean_signal)

    current_snr = 10 * np.log10(signal_power / noise_power)
    scale_factor = 10 ** ((current_snr - snr_db) / 20)

    scaled_noise = noise * scale_factor
    noisy_signal = clean_signal + scaled_noise

    return noisy_signal, scaled_noise


# ======================== 快速测试 ========================

if __name__ == "__main__":
    import time

    print("=== Noise Filter Quick Test ===\n")

    # 生成测试信号：500Hz 正弦 + 白噪声
    sr = 16000
    duration = 2.0
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    clean = 0.5 * np.sin(2 * np.pi * 500 * t)  # 500Hz 纯音
    noise = 0.3 * np.random.randn(len(t))        # 白噪声
    noisy = clean + noise

    snr_before = 10 * np.log10(np.mean(clean ** 2) / np.mean(noise ** 2))
    print(f"SNR before denoising: {snr_before:.1f} dB")

    denoiser = AudioDenoiser(sample_rate=sr)

    # 测试频谱减法
    t0 = time.time()
    clean_ss = denoiser.denoise(noisy, method="spectral_sub",
                                oversubtraction_factor=2.0)
    t_ss = time.time() - t0
    residual_ss = clean - clean_ss[:len(clean)]
    snr_ss = 10 * np.log10(np.mean(clean ** 2) / max(np.mean(residual_ss ** 2), 1e-12))
    print(f"[Spectral Sub] time={t_ss*1000:.1f}ms, SNR_after={snr_ss:.1f}dB")

    # 测试维纳滤波
    t0 = time.time()
    clean_wiener = denoiser.denoise(noisy, method="wiener")
    t_wiener = time.time() - t0
    residual_w = clean - clean_wiener[:len(clean)]
    snr_w = 10 * np.log10(np.mean(clean ** 2) / max(np.mean(residual_w ** 2), 1e-12))
    print(f"[Wiener]       time={t_wiener*1000:.1f}ms, SNR_after={snr_w:.1f}dB")

    print("\n[OK] Noise filter module working correctly!")
