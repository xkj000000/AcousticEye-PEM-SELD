# -*- coding: utf-8 -*-
"""
去噪前后对比图
==============
展示「谱减法 / 维纳滤波」对故障声音的影响，用于申报书插图。

复用 noise_filter.AudioDenoiser（频谱减法 + 维纳滤波），
梅尔参数与训练侧严格一致（16kHz / n_fft=512 / hop=256 / n_mels=64 / power=1 / top_db=80），
保证图里看到的频谱就是模型实际吃到的特征。

用法:
    python visualize_denoise.py --audio 现场录音.wav
    python visualize_denoise.py --audio a.wav --method spectral_sub
    python visualize_denoise.py --audio a.wav --add-noise 5   # 先叠加 5dB 白噪声再对比
"""

import argparse
import os

import librosa
import librosa.display
import matplotlib
matplotlib.use("Agg")  # 无界面环境也能出图
import matplotlib.pyplot as plt
import numpy as np

from config import FIGURE_SAVE_DIR
from noise_filter import AudioDenoiser, add_noise_at_snr

# 与训练侧 _compute_mel 一致
SR = 16000
N_FFT = 512
HOP_LENGTH = 256
N_MELS = 64
TOP_DB = 80

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def _logmel(signal, sr=SR):
    """波形 → log-mel 频谱 (dB)，参数与训练侧一致。"""
    mel = librosa.feature.melspectrogram(
        y=signal, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH,
        n_mels=N_MELS, power=1,
    )
    return librosa.power_to_db(mel, ref=np.max, top_db=TOP_DB)


def plot_denoise_compare(before, after, sr, out_path,
                         before_label="Original", after_label="Denoised",
                         suptitle="Denoising"):
    """2 行 × 2 列：上=去噪前（波形 + log-mel），下=去噪后（波形 + log-mel）。"""
    fig, axes = plt.subplots(2, 2, figsize=(12, 7))

    for row, (name, sig) in enumerate([(before_label, before),
                                       (after_label, after)]):
        ax_w, ax_s = axes[row]
        librosa.display.waveshow(sig, sr=sr, ax=ax_w)
        ax_w.set_title(f"{name} - Waveform")

        mel_db = _logmel(sig, sr)
        img = librosa.display.specshow(
            mel_db, sr=sr, hop_length=HOP_LENGTH,
            x_axis="time", y_axis="mel", ax=ax_s,
        )
        ax_s.set_title(f"{name} - Log-Mel Spectrogram")
        fig.colorbar(img, ax=ax_s, format="%+2.0f dB")

    fig.suptitle(suptitle, fontweight="bold", fontsize=14)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] 去噪前后对比图已保存: {out_path}")


def main():
    parser = argparse.ArgumentParser(description="去噪前后对比图（申报书插图）")
    parser.add_argument("--audio", required=True, help="输入音频 (wav)")
    parser.add_argument("--method", default="wiener",
                        choices=["wiener", "spectral_sub"], help="去噪算法")
    parser.add_argument("--add-noise", type=float, default=None,
                        help="先叠加白噪声到指定 SNR(dB) 再对比（无则直接用原文件）")
    parser.add_argument("--out", default=None, help="输出图片路径")
    args = parser.parse_args()

    y, sr = librosa.load(args.audio, sr=SR, mono=True)

    denoiser = AudioDenoiser(sample_rate=sr)

    if args.add_noise is not None:
        noise = np.random.default_rng(0).standard_normal(len(y))
        before, _ = add_noise_at_snr(y, noise, args.add_noise, sr)
        before_label = f"Noisy ({args.add_noise} dB)"
    else:
        before = y
        before_label = "Original"

    after = denoiser.denoise(before, method=args.method)
    after_label = f"Denoised ({args.method})"

    if args.out is None:
        base = os.path.splitext(os.path.basename(args.audio))[0]
        args.out = os.path.join(FIGURE_SAVE_DIR,
                                f"denoise_{args.method}_{base}.png")

    plot_denoise_compare(before, after, sr, args.out,
                         before_label=before_label, after_label=after_label,
                         suptitle=f"Denoising Effect ({args.method})")


if __name__ == "__main__":
    main()
