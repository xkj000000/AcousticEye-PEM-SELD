"""Single-condition AirCompressor candidate with acoustic-transfer augmentation."""
from functools import lru_cache
import json
from pathlib import Path
import time

import numpy as np
from scipy import ndimage, special

import preprocess


FS = 16000
SAMPLES = 2 * FS
CLASSES = ("Healthy", "Bearing", "Flywheel", "LIV", "LOV", "NRV", "Piston", "Riderbelt")
FEATURE_COUNT = 224
WINDOW = np.hanning(512)
SCHEMA = "acousticeye.aircompressor-robust.v1"
MODEL_FILE = Path(__file__).with_name("aircompressor_robust_v1.json")
MIN_SCORE = .60
MIN_MARGIN = .25


@lru_cache(maxsize=1)
def mel_kernel():
    return preprocess.librosa.filters.mel(sr=FS, n_fft=512, n_mels=48, fmin=70, fmax=7650)


def features(audio):
    audio = np.asarray(audio, dtype=np.float32)
    if audio.shape != (SAMPLES,) or not np.isfinite(audio).all():
        raise ValueError("稳健模型需要两秒、16 kHz 的有限单声道采样")
    frames = np.lib.stride_tricks.sliding_window_view(audio, 512)[::160] * WINDOW
    spectrum = np.abs(np.fft.rfft(frames, axis=1))
    log = np.log(np.maximum(spectrum @ mel_kernel().T, 1e-6))
    response = np.median(log - np.median(log), axis=0)
    equalized = response - ndimage.gaussian_filter1d(response, 2)
    dynamics = np.percentile(log, 80, axis=0) - np.percentile(log, 20, axis=0)
    temporal = np.mean(abs(np.diff(log, axis=0)), axis=0)
    bands = log.reshape(len(log), 8, 6).mean(axis=2)
    centered = (bands - np.mean(bands, axis=0)) * np.hanning(len(bands))[:, None]
    modulation = abs(np.fft.rfft(centered, axis=0))**2
    modulation_bands = ((1, 6), (6, 15), (15, 31), (31, 56))
    energy = np.stack([np.log1p(modulation[a:b].mean(axis=0)) for a, b in modulation_bands])
    return np.r_[response, equalized, dynamics, temporal, energy.ravel()].astype(np.float32)


class RobustAirCompressor:
    model_name = "public-dataset/AirCompressor/RobustAirCompressor-v1"

    def __init__(self, path=MODEL_FILE):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        self.classes = tuple(data['classes'])
        self.mean = np.asarray(data["mean"], dtype=float)
        self.scale = np.asarray(data["scale"], dtype=float)
        self.weight = np.asarray(data["weight"], dtype=float)
        self.bias = np.asarray(data["bias"], dtype=float)
        arrays = self.mean, self.scale, self.weight, self.bias
        expected = (FEATURE_COUNT,), (FEATURE_COUNT,), (len(self.classes), FEATURE_COUNT), (len(self.classes),)
        if (data.get("schema") != SCHEMA or self.classes not in (CLASSES, (*CLASSES, 'Other'))
                or any(a.shape != shape or not np.isfinite(a).all() for a, shape in zip(arrays, expected))
                or np.any(self.scale <= 0)):
            raise ValueError("空压机稳健模型文件的类别或权重参数不匹配")

    def scores(self, rows):
        standardized = (np.asarray(rows, dtype=float) - self.mean) / self.scale
        return special.softmax(standardized @ self.weight.T + self.bias, axis=-1)

    def classify(self, path):
        sound, _ = preprocess.load_audio(path, target_sr=FS)
        return self.classify_samples(sound)

    def classify_samples(self, sound):
        started = time.perf_counter()
        windows = [sound[start:start+SAMPLES] for start in range(0, len(sound)-SAMPLES+1, FS)]
        rows = [features(window) for window in windows
                if np.isfinite(window).all() and np.std(window) > 1e-5]
        if not rows:
            raise ValueError("稳健空压机模型需要至少两秒有效声音")
        scores = self.scores(rows)
        average = scores.mean(axis=0)
        second, first = np.argsort(average)[-2:]
        margin = average[first] - average[second]
        agreed = np.count_nonzero(np.argmax(scores, axis=1) == first)
        accepted = average[first] >= MIN_SCORE and margin >= MIN_MARGIN and 2 * agreed > len(rows)
        candidate = {'Healthy':'normal', 'Other':'background'}.get(self.classes[first],self.classes[first])
        return dict(label=candidate if accepted else "unknown",
                    is_fault=bool(accepted and candidate not in ('normal','background')),
                    score=float(average[first]), model_name=self.model_name,
                    details=dict(decision="background" if accepted and candidate=='background' else 'candidate' if accepted else 'abstained',
                                 candidate=candidate, score_margin=float(margin),
                                 minimum_score=MIN_SCORE, minimum_margin=MIN_MARGIN,
                                 windows=len(rows), agreeing_windows=int(agreed),
                                 scores={name: float(value) for name, value in zip(self.classes, average)},
                                 seconds=round(time.perf_counter() - started, 4)))
