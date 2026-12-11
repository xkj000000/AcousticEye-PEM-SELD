"""Train and compare the optional single-condition AirCompressor model."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re

import numpy as np
from scipy import io, signal
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from config import AIRCOMPRESSOR_DATA_DIR, INDUSTRIAL_NOISE_DIR
from models.robust_aircompressor import (CLASSES, FS, MIN_MARGIN, MIN_SCORE, SCHEMA, SAMPLES,
                                         RobustAirCompressor, features)
import preprocess


TRAIN = range(1, 126)
VALIDATION = range(136, 161)
TEST = range(171, 226)
TRANSFERS = {
    "narrow": (3100, 360, (5.2, 11.4, 18.1), (.22, -.15, .12), 27, 4),
    "reflections": (6200, 130, (2.3, 8.1, 26.2), (.42, -.27, .19), 32, 2),
    "noise": (4900, 250, (3.8, 13.9, 24.3), (-.26, .31, -.11), 17, 3),
}


def transfer(audio, variant, rng, factory=None):
    if variant == "clean":
        return audio
    if variant == "train":
        cutoff, highpass = rng.uniform(2900, 7600), rng.uniform(40, 380)
        delays, taps = rng.uniform(2, 24, 3), rng.uniform(-.30, .33, 3)
        snr, order = rng.uniform(18, 36), int(rng.integers(1, 4))
    elif variant == "factory":
        cutoff, highpass = 4600, 170
        delays, taps, snr, order = (5.9, 14.3, 29.1), (.34, .28, -.22), 15, 3
    else:
        cutoff, highpass, delays, taps, snr, order = TRANSFERS[variant]
    filtered = signal.sosfilt(signal.butter(order, (highpass, cutoff), fs=FS,
                                            btype="bandpass", output="sos"), audio)
    echoed = filtered.copy()
    for delay, gain in zip(delays, taps):
        shift = round(delay * FS / 1000)
        echoed[shift:] += gain * filtered[:-shift]
    if variant == "factory":
        start = rng.integers(len(factory) - len(audio) + 1)
        noise = factory[start:start+len(audio)]
    else:
        noise = signal.lfilter([1], [1, -.89], rng.standard_normal(echoed.size))
    noise = noise - np.mean(noise) if variant == "factory" else noise
    echoed += np.std(echoed) * 10**(-snr/20) * noise / max(np.std(noise), 1e-12)
    return echoed.astype(np.float32)


def dataset(root):
    by_split = {name: [] for name in ("train", "validation", "test")}
    seen = {}
    for label, name in enumerate(CLASSES):
        directory = root / name
        if not directory.is_dir():
            raise ValueError(f"缺少空压机类别目录：{directory}")
        for path in directory.glob("*.wav"):
            match = re.fullmatch(r"preprocess_Reading([0-9]+)[.]wav", path.name)
            if match is None:
                continue
            index = int(match[1])
            if index in TRAIN:
                split = "train"
            elif index in VALIDATION:
                split = "validation"
            elif index in TEST:
                split = "test"
            else:
                continue
            audio, _ = preprocess.load_audio(path)
            if len(audio) < SAMPLES + 12000 or not np.isfinite(audio).all():
                raise ValueError(f"录音不足或采样无效：{path}")
            digest = hashlib.sha256(audio.tobytes()).hexdigest()
            previous = seen.setdefault(digest, (split, label))
            if previous != (split, label):
                raise ValueError(f"相同音频出现在不同分组或类别：{path}")
            by_split[split].append((label, index, audio))
    for name, ids in (("train", TRAIN), ("validation", VALIDATION), ("test", TEST)):
        actual = {(label, i) for label, i, _ in by_split[name]}
        expected = {(label, i) for label in range(len(CLASSES)) for i in ids}
        if actual != expected or len(by_split[name]) != len(expected):
            raise ValueError(f"空压机数据集的 {name} 文件编号缺失或重复")
        by_split[name].sort(key=lambda row: row[:2])
    return by_split


def train(rows, augment):
    rng = np.random.default_rng(5644)
    vectors = []
    expected = []
    variants = ("clean", "train", "train", "train") if augment else ("clean",)
    for label, _, audio in rows:
        for start in (0, 12000):
            window = audio[start:start+SAMPLES]
            for variant in variants:
                vectors.append(features(transfer(window, variant, rng)))
                expected.append(label)
    scaler = StandardScaler().fit(vectors)
    classifier = LogisticRegression(C=.5, max_iter=500)
    classifier.fit(scaler.transform(vectors), expected)
    return dict(schema=SCHEMA, classes=CLASSES, mean=scaler.mean_.tolist(),
                scale=scaler.scale_.tolist(), weight=classifier.coef_.tolist(),
                bias=classifier.intercept_.tolist())


def counts(expected, predictions):
    pairs = list(zip(expected, predictions))
    healthy = [value for label,value in pairs if label == 0]
    bearing = [value for label,value in pairs if label == 1]
    return dict(total=len(pairs), exact=sum(value == {label} for label,value in pairs),
                wrong=sum(bool(value - {label}) for label,value in pairs),
                unknown=sum(not value for _,value in pairs),
                healthy=len(healthy), healthy_false_alarms=sum(bool(value - {0}) for value in healthy),
                bearing=len(bearing), bearing_exact=sum(value == {1} for value in bearing))


def compare(rows, augmented, clean, factory=None):
    import torch
    from predict import Predictor

    torch.set_num_threads(3)
    original = Predictor("AirCompressor", "Ensemble")
    keys = {name: index for index, name in enumerate(CLASSES)}
    expected = [label for label, _, _ in rows]
    variants = ["clean", *TRANSFERS] + (["factory"] if factory is not None else [])
    summary = {}
    for variant in variants:
        windows = [transfer(audio[4000:36000], variant, np.random.default_rng(600_000+index*13+label), factory)
                   for label, index, audio in rows]
        feature_rows = [features(audio) for audio in windows]
        scores = augmented.scores(feature_rows)
        ranked = np.argsort(scores, axis=1)
        votes = []
        for score, (second, first) in zip(scores, ranked[:, -2:]):
            votes.append({int(first)} if score[first] >= MIN_SCORE and score[first]-score[second] >= MIN_MARGIN
                         else set())
        clean_only = [{int(value)} for value in np.argmax(clean.scores(feature_rows), axis=1)]
        originals = []
        top_only = []
        for start in range(0, len(windows), 16):
            specs = [preprocess.waveform_to_mel(piece, use_delta=original.use_delta)
                     for audio in windows[start:start+16]
                     for piece in preprocess.segment_audio(preprocess.remove_dc_normalize(audio))]
            probabilities = original.probabilities(specs).reshape(-1, 3, len(original.class_names))
            peak = probabilities.max(axis=1) - original.thresholds
            for row in peak:
                originals.append({keys[name] for name, value in zip(original.class_names,row) if value >= 0} or {0})
                top_only.append({keys[original.class_names[int(np.argmax(row))]]} if row.max() >= 0 else {0})
        summary[variant] = dict(ensemble=counts(expected, originals), ensemble_top1=counts(expected,top_only),
                                clean_training=counts(expected,clean_only), robust=counts(expected,votes))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=AIRCOMPRESSOR_DATA_DIR)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--compare", action="store_true")
    parser.add_argument("--factory-noise", type=Path, default=INDUSTRIAL_NOISE_DIR/"factory1.mat")
    args = parser.parse_args()
    with threadpool_limits(4):
        groups = dataset(args.data)
        checkpoint = train(groups["train"], augment=True)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.output.with_suffix(args.output.suffix+".tmp")
        temporary.write_text(json.dumps(checkpoint, separators=(",",":"), allow_nan=False)+"\n", encoding="utf-8")
        os.replace(temporary, args.output)
        print(f"Saved {args.output}")
        if args.compare:
            # The clean-only control uses the same feature extractor, split and
            # logistic model. It differs only by acoustic-transfer augmentation.
            clean_data = train(groups["train"], augment=False)
            clean_file = args.output.with_suffix(".clean-control.tmp")
            try:
                clean_file.write_text(json.dumps(clean_data), encoding="utf-8")
                factory = None
                if args.factory_noise.is_file():
                    signals = io.loadmat(args.factory_noise)
                    factory = next(np.asarray(value).reshape(-1) for name,value in signals.items()
                                   if not name.startswith("__"))
                trained = RobustAirCompressor(args.output)
                clean = RobustAirCompressor(clean_file)
                for split in ("validation","test"):
                    print(split, json.dumps(compare(groups[split], trained, clean,
                                                    factory if split == "test" else None)), flush=True)
            finally:
                clean_file.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
