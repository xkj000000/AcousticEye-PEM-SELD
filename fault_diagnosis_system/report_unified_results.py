"""
Generate final PEM coverage report from unified training results.
Reads saved checkpoints and prints the summary table.
"""
import sys, os, json
from pathlib import Path
import torch
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from config import MODEL_SAVE_DIR, AIRCOMPRESSOR_CLASS_NAMES
from config import DATASET_ROOT
from models.cnn_lstm import ConvLSTMClassifier, CNNClassifier
from mimii_dg_data import MIMIIDGDataset
from air_compressor_data import AirCompressorDataset
from gpla12_data import GPLA12Dataset
from train_dcase2020 import DCASE2020Dataset
from train import evaluate
from torch.utils.data import DataLoader, Subset
import torch.nn as nn

os.environ['PYTHONUNBUFFERED'] = '1'
device = torch.device("cpu")
RANDOM_SEED = 42

# ======================== Dataset configs (same as train_unified.py) ========================

DATASET_CONFIGS = {
    "AirCompressor": {
        "num_classes": 8,
        "class_names": AIRCOMPRESSOR_CLASS_NAMES,
        "samples_per_class": 1500,
        "batch_size": 32,
        "pem_mapping": "AirCompressor -> PEM valve/bearing/piston/belt",
    },
    "MIMII_DG": {
        "num_classes": 5,
        "class_names": ["Normal", "Valve_Fault", "Fan_Fault", "Bearing_Fault", "Gearbox_Fault"],
        "samples_per_class": 2000,
        "batch_size": 32,
        "pem_mapping": "MIMII DG -> PEM valve/fan/bearing/gearbox",
    },
    "DCASE2020": {
        "num_classes": 4,
        "class_names": ["Normal", "Valve_Fault", "Pump_Fault", "Fan_Fault"],
        "samples_per_class": 2000,
        "batch_size": 32,
        "pem_mapping": "DCASE 2020 -> PEM valve/pump/fan",
    },
    "GPLA12": {
        "num_classes": 12,
        "class_names": [f"Leak_{i+1:02d}" for i in range(12)],
        "samples_per_class": 40,
        "batch_size": 16,
        "pem_mapping": "GPLA-12 -> PEM hydrogen pipe leakage",
    },
}

MODELS = ["ConvLSTM", "Deep-CNN"]


def load_test_data(ds_name, cfg):
    """Recreate the test split matching training"""
    if ds_name == "AirCompressor":
        from config import (
            AIRCOMPRESSOR_DATA_DIR, AIRCOMPRESSOR_SAMPLE_RATE, AIRCOMPRESSOR_DURATION,
            AIRCOMPRESSOR_HOP_DURATION, AIRCOMPRESSOR_N_FFT, AIRCOMPRESSOR_HOP_LENGTH,
            AIRCOMPRESSOR_N_MELS, INDUSTRIAL_NOISE_DIR,
        )
        ds = AirCompressorDataset(
            data_dir=str(AIRCOMPRESSOR_DATA_DIR), class_names=AIRCOMPRESSOR_CLASS_NAMES,
            sample_rate=AIRCOMPRESSOR_SAMPLE_RATE, segment_duration=AIRCOMPRESSOR_DURATION,
            hop_duration=AIRCOMPRESSOR_HOP_DURATION, n_fft=AIRCOMPRESSOR_N_FFT,
            hop_length=AIRCOMPRESSOR_HOP_LENGTH, n_mels=AIRCOMPRESSOR_N_MELS,
            augment=False, noise_dir=str(INDUSTRIAL_NOISE_DIR) if INDUSTRIAL_NOISE_DIR.exists() else None,
        )
        n_mels = AIRCOMPRESSOR_N_MELS
    elif ds_name == "MIMII_DG":
        MIMII_DG_DIR = str(DATASET_ROOT / "MIMII_DG")
        ds = MIMIIDGDataset(data_dir=MIMII_DG_DIR, sample_rate=16000, segment_duration=1.0,
            hop_duration=0.5, n_fft=512, hop_length=256, n_mels=64, augment=False)
        n_mels = 64
    elif ds_name == "DCASE2020":
        DCASE_DIR = str(DATASET_ROOT / "This dataset is the development dataset for the DCASE 2020 Challenge Task 2 Unsupervised Detection of Anomalous Sounds for Machine Condition Monitoring")
        ds = DCASE2020Dataset(DCASE_DIR, machine_types=["valve", "pump", "fan"], augment=False)
        n_mels = 64
    elif ds_name == "GPLA12":
        GPLA12_DIR = str(DATASET_ROOT / "GPLA-12")
        ds = GPLA12Dataset(data_dir=GPLA12_DIR, version="v1", augment=False, n_mels=64)
        n_mels = 64
    else:
        raise ValueError(f"Unknown: {ds_name}")

    # Same balanced split as training
    labels = ds.labels
    indices = []
    rng = np.random.RandomState(RANDOM_SEED)
    for c in np.unique(labels):
        c_idx = np.where(labels == c)[0]
        n = min(cfg["samples_per_class"], len(c_idx))
        indices.extend(rng.choice(c_idx, n, replace=False).tolist())
    rng.shuffle(indices)

    subset = Subset(ds, indices)
    total = len(indices)
    n_tr = int(total * 0.7)
    n_vl = int(total * 0.15)
    idx = list(range(total))
    rng.shuffle(idx)
    te_ds = Subset(subset, idx[n_tr + n_vl:])
    te_ld = DataLoader(te_ds, batch_size=cfg["batch_size"], shuffle=False)

    return ds, te_ld, n_mels


def predict_all(model, loader, device):
    """Collect y_true, y_pred from model"""
    model.eval()
    y_true, y_pred = [], []
    for bx, by in loader:
        bx = bx.to(device)
        with torch.no_grad():
            logits = model(bx)
        y_pred.append(logits.argmax(dim=1).cpu().numpy())
        y_true.append(by.numpy())
    return np.concatenate(y_true), np.concatenate(y_pred)


def main():
    print("=" * 70)
    print("PEM Fault Diagnosis — Final Unified Report")
    print("=" * 70)

    all_results = {}

    for ds_name, cfg in DATASET_CONFIGS.items():
        print(f"\n[Loading test data] {ds_name}...")
        ds, te_ld, n_mels = load_test_data(ds_name, cfg)

        ds_results = {}

        for model_name in MODELS:
            ckpt_name = f"unified_{ds_name.lower().replace(' ','_')}_{model_name.lower().replace('-','_')}.pt"
            ckpt_path = MODEL_SAVE_DIR / ckpt_name

            if not ckpt_path.exists():
                print(f"  [!] No checkpoint: {ckpt_path}")
                continue

            if model_name == "ConvLSTM":
                model = ConvLSTMClassifier(input_channels=1, n_mels=n_mels,
                    cnn_channels=[16, 32, 64], cnn_kernel_sizes=[7, 5, 3],
                    lstm_hidden_size=64, lstm_num_layers=2,
                    fc_hidden_size=128, num_classes=cfg["num_classes"])
            else:
                model = CNNClassifier(input_channels=1, n_mels=n_mels,
                    num_classes=cfg["num_classes"])

            ckpt = torch.load(ckpt_path, map_location="cpu")
            if "model_state_dict" in ckpt:
                model.load_state_dict(ckpt["model_state_dict"])
            else:
                model.load_state_dict(ckpt)
            model.to(device)

            y_true, y_pred = predict_all(model, te_ld, device)
            test_acc = float((y_pred == y_true).mean())

            per_class = {}
            for i, name in enumerate(cfg["class_names"]):
                mask = y_true == i
                if mask.any():
                    per_class[name] = float((y_pred[mask] == i).mean())

            result = {
                "model": model_name,
                "test_acc": test_acc,
                "per_class_acc": per_class,
            }
            ds_results[model_name] = result

            print(f"  [{model_name}] Test Acc: {test_acc:.2%}")
            for cls_name, acc in per_class.items():
                bar = "#" * int(acc * 20) + "-" * (20 - int(acc * 20))
                print(f"    {cls_name:<20}: {acc:.2%}  {bar}")

        all_results[ds_name] = ds_results

    # ======================== Summary Table ========================
    print(f"\n{'='*70}")
    print("FINAL REPORT — PEM Fault Diagnosis System")
    print(f"{'='*70}")
    print(f"\n{'Dataset':<18} {'Model':<12} {'Test Acc':>10}")
    print("-" * 42)
    for ds_name, results in all_results.items():
        for model_name, r in results.items():
            print(f"{ds_name:<18} {model_name:<12} {r['test_acc']:>9.2%}")

    # ======================== PEM Coverage Matrix ========================
    print(f"\n{'='*70}")
    print("PEM Fault Coverage Matrix")
    print(f"{'='*70}")

    pem_faults = {
        "氢气阀门故障": [
            ("AirCompressor", "LIV"), ("AirCompressor", "LOV"), ("AirCompressor", "NRV"),
            ("MIMII_DG", "Valve_Fault"), ("DCASE2020", "Valve_Fault"),
        ],
        "鼓风机/风扇故障": [
            ("MIMII_DG", "Fan_Fault"), ("DCASE2020", "Fan_Fault"),
        ],
        "水泵/流体管道故障": [
            ("DCASE2020", "Pump_Fault"), ("AirCompressor", "Flywheel"),
        ],
        "旋转机械轴承故障": [
            ("MIMII_DG", "Bearing_Fault"), ("AirCompressor", "Bearing"),
        ],
        "传动/齿轮箱故障": [
            ("MIMII_DG", "Gearbox_Fault"), ("AirCompressor", "Riderbelt"),
        ],
        "活塞/压缩机故障": [
            ("AirCompressor", "Piston"),
        ],
        "氢气管道泄漏": [
            ("GPLA12", "*"),
        ],
        "空压机综合正常": [
            ("AirCompressor", "Healthy"),
        ],
    }

    print(f"\n{'PEM Fault Type':<22} {'Best Source':<35} {'Accuracy':>10}")
    print("-" * 69)

    for pem_name, sources in pem_faults.items():
        best_acc, best_src = 0.0, ""
        for ds_name, cls_name in sources:
            if ds_name in all_results:
                for model_name, r in all_results[ds_name].items():
                    acc = r["test_acc"] if cls_name == "*" else r["per_class_acc"].get(cls_name, 0.0)
                    if acc > best_acc:
                        best_acc = acc
                        best_src = f"{ds_name}/{cls_name} ({model_name})"
        bar = "#" * int(best_acc * 20) + "-" * (20 - int(best_acc * 20))
        print(f"{pem_name:<22} {best_src:<35} {best_acc:>8.1%}  {bar}")

    # Save JSON
    results_path = MODEL_SAVE_DIR / "unified_training_results.json"
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"\n[OK] Results saved to: {results_path}")
    print("[Done] Report complete!")


if __name__ == "__main__":
    main()
