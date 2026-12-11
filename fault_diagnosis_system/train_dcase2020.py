"""
DCASE 2020 Task 2 数据加载器 + 组合训练
========================================
DCASE 2020: fan, pump, slider, valve, ToyCar, ToyConveyor (6 设备)
MIMII DG:  valve, fan, bearing, gearbox (4 设备)

组合后 PEM 覆盖:
  - Valve (DCASE + MIMII DG) → 氢气阀门
  - Pump (DCASE only)        → 水泵 (新增!)
  - Fan (DCASE + MIMII DG)   → 鼓风机
  - Bearing (MIMII DG only)  → 旋转轴承
  - Gearbox (MIMII DG only)  → 传动齿轮
"""

import sys, os, time, random
from pathlib import Path
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset, Dataset

sys.path.insert(0, str(Path(__file__).parent))

from config import MODEL_SAVE_DIR, RANDOM_SEED
from config import DATASET_ROOT
from models.cnn_lstm import ConvLSTMClassifier, CNNClassifier
from train import train_model, evaluate, predict
from mimii_dg_data import MIMIIDGDataset

try:
    import librosa
    LIBROSA_AVAILABLE = True
except ImportError:
    LIBROSA_AVAILABLE = False


class DCASE2020Dataset(Dataset):
    """DCASE 2020 Task 2 数据集加载器 — 与 MIMII DG 格式相同"""

    PEM_MACHINES = ["valve", "pump", "fan"]  # PEM 相关设备

    def __init__(self, data_dir: str, machine_types=None,
                 sample_rate=16000, segment_duration=1.0, hop_duration=0.5,
                 n_fft=512, hop_length=256, n_mels=64, augment=False, seed=42):
        self.data_dir = Path(data_dir)
        self.sample_rate = sample_rate
        self.segment_duration = segment_duration
        self.hop_duration = hop_duration
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.n_mels = n_mels
        self.augment = augment

        if machine_types is None:
            machine_types = self.PEM_MACHINES
        self.machine_types = machine_types

        random.seed(seed)
        np.random.seed(seed)

        print(f"[DCASE2020] Machines: {self.machine_types}")

        self.spectrograms = []
        self.labels = []
        self._load()

        if len(self.spectrograms) > 0:
            self.spectrograms = np.stack(self.spectrograms, axis=0)
            self.labels = np.array(self.labels, dtype=np.int64)
            all_data = self.spectrograms.reshape(len(self.spectrograms), -1)
            self.mean = float(all_data.mean())
            self.std = float(all_data.std()) or 1.0
        print(f"[DCASE2020 OK] {len(self)} samples")

    def _mel(self, wav):
        if LIBROSA_AVAILABLE:
            mel = librosa.feature.melspectrogram(y=wav, sr=self.sample_rate,
                n_fft=self.n_fft, hop_length=self.hop_length,
                n_mels=self.n_mels, power=1)
            return librosa.power_to_db(mel, ref=np.max, top_db=80)[np.newaxis, :, :]
        return np.zeros((1, self.n_mels, 32), dtype=np.float32)

    def _load(self):
        seg_len = int(self.segment_duration * self.sample_rate)
        hop_len = int(self.hop_duration * self.sample_rate)
        specs, labels = [], []

        for machine in self.machine_types:
            test_dir = self.data_dir / f"dev_data_{machine}" / machine / "test"
            if not test_dir.exists():
                # Try alternate naming
                alt = self.data_dir / f"dev_data_{machine.capitalize()}" / machine.capitalize() / "test"
                if alt.exists():
                    test_dir = alt

            if not test_dir.exists():
                print(f"  [!] {machine} test dir not found")
                continue

            wavs = sorted(test_dir.glob("*.wav"))
            normal_wavs = [w for w in wavs if "normal" in w.name]
            anomaly_wavs = [w for w in wavs if "anomaly" in w.name]

            cls_idx = self.machine_types.index(machine) + 1

            for wav_path in normal_wavs:
                try:
                    sig, _ = librosa.load(str(wav_path), sr=self.sample_rate, mono=True)
                    for start in range(0, len(sig) - seg_len + 1, hop_len):
                        specs.append(self._mel(sig[start:start + seg_len]))
                        labels.append(0)  # Normal
                except: pass

            for wav_path in anomaly_wavs:
                try:
                    sig, _ = librosa.load(str(wav_path), sr=self.sample_rate, mono=True)
                    for start in range(0, len(sig) - seg_len + 1, hop_len):
                        specs.append(self._mel(sig[start:start + seg_len]))
                        labels.append(cls_idx)
                except: pass

            print(f"  {machine}: {len(normal_wavs)} normal + {len(anomaly_wavs)} anomaly files")

        self.spectrograms = specs
        self.labels = labels

    def __len__(self): return len(self.labels)
    def __getitem__(self, idx):
        spec = self.spectrograms[idx].copy().astype(np.float32)
        spec = (spec - np.float32(self.mean)) / np.float32(self.std)
        if self.augment:
            if random.random() < 0.3:
                spec += 0.02 * np.random.randn(*spec.shape).astype(np.float32)
        return torch.as_tensor(spec), torch.tensor(int(self.labels[idx]))

    def get_class_weights(self):
        count = Counter(self.labels.tolist())
        total = len(self.labels)
        n = len(self.PEM_MACHINES) + 1
        w = torch.zeros(n)
        for i in range(n):
            w[i] = total / (n * max(count.get(i, 1), 1))
        return w


def balanced_subset_fast(dataset, per_class=2000, seed=42):
    """快速平衡子集"""
    labels = dataset.labels
    indices = []
    rng = np.random.RandomState(seed)
    for c in np.unique(labels):
        c_idx = np.where(labels == c)[0]
        n = min(per_class, len(c_idx))
        indices.extend(rng.choice(c_idx, n, replace=False).tolist())
    rng.shuffle(indices)
    return Subset(dataset, indices)


def main():
    os.environ['PYTHONUNBUFFERED'] = '1'
    device = torch.device("cpu")
    print(f"Device: {device}\n")

    DCASE_DIR = str(DATASET_ROOT / "This dataset is the development dataset for the DCASE 2020 Challenge Task 2 Unsupervised Detection of Anomalous Sounds for Machine Condition Monitoring")
    MIMII_DG_DIR = str(DATASET_ROOT / "MIMII_DG")

    # ===== DCASE 2020: valve + pump + fan =====
    print("=" * 60)
    print("DCASE 2020: Valve + Pump + Fan (PEM Core)")
    print("=" * 60)

    dcase_ds = DCASE2020Dataset(DCASE_DIR, machine_types=["valve", "pump", "fan"],
                                augment=True)
    dcase_classes = ["Normal", "Valve_Fault", "Pump_Fault", "Fan_Fault"]
    dcase_n = len(dcase_classes)

    # 平衡子集
    dcase_sub = balanced_subset_fast(dcase_ds, per_class=2000, seed=RANDOM_SEED)
    total = len(dcase_sub)
    n_tr = int(total * 0.7)
    n_vl = int(total * 0.15)
    idx = list(range(total))
    np.random.RandomState(RANDOM_SEED).shuffle(idx)

    tr_ds = Subset(dcase_sub, idx[:n_tr])
    vl_ds = Subset(dcase_sub, idx[n_tr:n_tr + n_vl])
    te_ds = Subset(dcase_sub, idx[n_tr + n_vl:])

    print(f"Split: {len(tr_ds)} train | {len(vl_ds)} val | {len(te_ds)} test")

    tr_ld = DataLoader(tr_ds, batch_size=32, shuffle=True)
    vl_ld = DataLoader(vl_ds, batch_size=32, shuffle=False)
    te_ld = DataLoader(te_ds, batch_size=32, shuffle=False)

    # 训练 ConvLSTM
    print("\n--- ConvLSTM ---")
    m1 = ConvLSTMClassifier(input_channels=1, n_mels=dcase_ds.n_mels,
        cnn_channels=[16, 32, 64], cnn_kernel_sizes=[7, 5, 3],
        lstm_hidden_size=64, lstm_num_layers=2,
        fc_hidden_size=128, num_classes=dcase_n)
    w1 = dcase_ds.get_class_weights()

    t0 = time.time()
    h1 = train_model(m1, tr_ld, vl_ld, num_epochs=40, learning_rate=1e-3,
        weight_decay=1e-4, early_stopping_patience=10,
        lr_scheduler_factor=0.5, lr_scheduler_patience=5,
        device=device, class_weights=w1,
        model_save_path=str(MODEL_SAVE_DIR / "dcase2020_convlstm.pt"), verbose=True)
    t1 = time.time() - t0

    loss1, acc1 = evaluate(m1, te_ld, nn.CrossEntropyLoss(), device)
    yt1, yp1, _ = predict(m1, te_ld, device)
    print(f"\n[DCASE2020 ConvLSTM] Test Acc: {acc1:.2%} | Time: {t1:.0f}s")
    for i, name in enumerate(dcase_classes):
        mask = yt1 == i
        if mask.any():
            print(f"  {name:<20}: {(yp1[mask]==i).mean():.2%} ({mask.sum()} samples)")

    # 训练 Deep-CNN
    print("\n--- Deep-CNN ---")
    m2 = CNNClassifier(input_channels=1, n_mels=dcase_ds.n_mels, num_classes=dcase_n)
    t0 = time.time()
    h2 = train_model(m2, tr_ld, vl_ld, num_epochs=40, learning_rate=1e-3,
        weight_decay=1e-4, early_stopping_patience=10,
        lr_scheduler_factor=0.5, lr_scheduler_patience=5,
        device=device, class_weights=w1,
        model_save_path=str(MODEL_SAVE_DIR / "dcase2020_deepcnn.pt"), verbose=True)
    t2 = time.time() - t0

    loss2, acc2 = evaluate(m2, te_ld, nn.CrossEntropyLoss(), device)
    yt2, yp2, _ = predict(m2, te_ld, device)
    print(f"\n[DCASE2020 Deep-CNN] Test Acc: {acc2:.2%} | Time: {t2:.0f}s")
    for i, name in enumerate(dcase_classes):
        mask = yt2 == i
        if mask.any():
            print(f"  {name:<20}: {(yp2[mask]==i).mean():.2%} ({mask.sum()} samples)")

    # ===== 汇总 =====
    print(f"\n{'=' * 60}")
    print("DCASE 2020 — Results")
    print(f"{'=' * 60}")
    print(f"{'Model':<15} {'Test Acc':>10} {'Valve':>8} {'Pump':>8} {'Fan':>8}")
    print("-" * 55)
    for name, acc, yt, yp in [("ConvLSTM", acc1, yt1, yp1), ("Deep-CNN", acc2, yt2, yp2)]:
        parts = [f"{name:<15} {acc:>9.2%}"]
        for i in range(1, 4):
            mask = yt == i
            parts.append(f"{(yp[mask]==i).mean():>7.1%}" if mask.any() else "   N/A")
        print(" ".join(parts))

    print(f"\n[OK] Models saved to {MODEL_SAVE_DIR}")
    return {"ConvLSTM": acc1, "Deep-CNN": acc2}


if __name__ == "__main__":
    main()
