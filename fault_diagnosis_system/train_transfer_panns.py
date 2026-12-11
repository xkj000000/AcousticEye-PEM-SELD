"""
迁移学习：PANNs CNN14 (AudioSet 预训练) 冻结主干 + 多标签故障头
================================================================

用 AudioSet 预训练的 CNN14 作为冻结特征提取器（32kHz / log-mel 64 bins），
在其 2048 维 embedding 上训练多标签 Sigmoid 头，复用现有多标签混合、
课程学习、每类阈值搜索逻辑。目标：把 DCASE2020 的 Macro F1 从 0.836 再往上推，
并与 AirCompressor (0.983) / MIMII_DG (0.903) 对比。

与 train_multi_label.py 的关键区别：
  - 输入是 32kHz 原始波形（CNN14 内部自算 log-mel），而非预计算的 16kHz Mel。
  - 复用 RawDataCache / MultiLabelDataset 的样本构建与物理混合逻辑，
    但 __getitem__ 返回波形而非频谱图。

用法：
    python train_transfer_panns.py --datasets DCASE2020
    python train_transfer_panns.py --datasets DCASE2020 MIMII_DG AirCompressor
    python train_transfer_panns.py --datasets DCASE2020 --unfreeze   # 微调全主干

依赖：panns-inference 提供的 Cnn14 权重（checkpoints/pretrained/Cnn14_mAP=0.431.pth）
      torchlibrosa（已 pip 安装）
"""

import sys
import os
import time
import copy
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, str(Path(__file__).parent))

from train_multi_label import (
    DATASET_CONFIGS, RANDOM_SEED, MODEL_SAVE_DIR,
    find_best_thresholds, evaluate_multi_label, predict_multi_label,
    train_model_multi_label, train_multi_label_epoch, val_multi_label_epoch,
)
from data.multi_label_mixer import (
    RawDataCache, MultiLabelDataset, rms_normalize,
)

os.environ['PYTHONUNBUFFERED'] = '1'

PRETRAINED_PATH = MODEL_SAVE_DIR / "pretrained" / "Cnn14_mAP=0.431.pth"
PANNS_SAMPLE_RATE = 32000

# ======================== PANNs CNN14 架构（自含，避免 panns_inference 的 config wget 失败） ========================
# 复制自 https://github.com/qiuqiangkong/audioset_tagging_cnn/blob/master/pytorch/models.py
from torchlibrosa.stft import Spectrogram, LogmelFilterBank
from torchlibrosa.augmentation import SpecAugmentation


def init_layer(layer):
    nn.init.xavier_uniform_(layer.weight)
    if hasattr(layer, 'bias') and layer.bias is not None:
        layer.bias.data.fill_(0.)


def init_bn(bn):
    bn.bias.data.fill_(0.)
    bn.weight.data.fill_(1.)


class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(ConvBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=(3, 3),
                               stride=(1, 1), padding=(1, 1), bias=False)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=(3, 3),
                               stride=(1, 1), padding=(1, 1), bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.init_weight()

    def init_weight(self):
        init_layer(self.conv1)
        init_layer(self.conv2)
        init_bn(self.bn1)
        init_bn(self.bn2)

    def forward(self, input, pool_size=(2, 2), pool_type='avg'):
        x = input
        x = F.relu_(self.bn1(self.conv1(x)))
        x = F.relu_(self.bn2(self.conv2(x)))
        if pool_type == 'avg':
            x = F.avg_pool2d(x, kernel_size=pool_size)
        elif pool_type == 'max':
            x = F.max_pool2d(x, kernel_size=pool_size)
        elif pool_type == 'avg+max':
            x = F.avg_pool2d(x, kernel_size=pool_size) + F.max_pool2d(x, kernel_size=pool_size)
        return x


class Cnn14(nn.Module):
    """PANNs Cnn14 主干（返回 2048 维 embedding）。"""

    def __init__(self, sample_rate=32000, window_size=1024, hop_size=320,
                 mel_bins=64, fmin=50, fmax=14000, classes_num=527):
        super(Cnn14, self).__init__()

        self.spectrogram_extractor = Spectrogram(
            n_fft=window_size, hop_length=hop_size, win_length=window_size,
            window='hann', center=True, pad_mode='reflect', freeze_parameters=True)
        self.logmel_extractor = LogmelFilterBank(
            sr=sample_rate, n_fft=window_size, n_mels=mel_bins, fmin=fmin, fmax=fmax,
            ref=1.0, amin=1e-10, top_db=None, freeze_parameters=True)
        self.spec_augmenter = SpecAugmentation(
            time_drop_width=64, time_stripes_num=2, freq_drop_width=8, freq_stripes_num=2)

        self.bn0 = nn.BatchNorm2d(64)
        self.conv_block1 = ConvBlock(1, 64)
        self.conv_block2 = ConvBlock(64, 128)
        self.conv_block3 = ConvBlock(128, 256)
        self.conv_block4 = ConvBlock(256, 512)
        self.conv_block5 = ConvBlock(512, 1024)
        self.conv_block6 = ConvBlock(1024, 2048)
        self.fc1 = nn.Linear(2048, 2048, bias=True)
        self.fc_audioset = nn.Linear(2048, classes_num, bias=True)

        self.init_weight()

    def init_weight(self):
        init_bn(self.bn0)
        init_layer(self.fc1)
        init_layer(self.fc_audioset)

    def forward(self, input):
        """input: (batch, data_length) 原始波形"""
        x = self.spectrogram_extractor(input)   # (B, 1, T, F)
        x = self.logmel_extractor(x)            # (B, 1, T, 64)
        x = x.transpose(1, 3)
        x = self.bn0(x)
        x = x.transpose(1, 3)

        if self.training:
            x = self.spec_augmenter(x)

        x = self.conv_block1(x, pool_size=(2, 2), pool_type='avg')
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.conv_block2(x, pool_size=(2, 2), pool_type='avg')
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.conv_block3(x, pool_size=(2, 2), pool_type='avg')
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.conv_block4(x, pool_size=(2, 2), pool_type='avg')
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.conv_block5(x, pool_size=(2, 2), pool_type='avg')
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.conv_block6(x, pool_size=(1, 1), pool_type='avg')
        x = F.dropout(x, p=0.2, training=self.training)
        x = torch.mean(x, dim=3)

        (x1, _) = torch.max(x, dim=2)
        x2 = torch.mean(x, dim=2)
        x = x1 + x2
        x = F.dropout(x, p=0.5, training=self.training)
        x = F.relu_(self.fc1(x))
        embedding = F.dropout(x, p=0.5, training=self.training)

        return embedding


class Cnn14Transfer(nn.Module):
    """冻结 Cnn14 主干 + 可训练多标签头。

    Args:
        num_classes: 故障类别数（输出头维度）
        unfreeze: 是否解冻主干（微调）。默认 False（线性探测）。
    """

    def __init__(self, num_classes, pretrained_path, unfreeze=False,
                 head_hidden=None):
        super().__init__()
        self.backbone = Cnn14(classes_num=527)
        ckpt = torch.load(pretrained_path, map_location='cpu')
        self.backbone.load_state_dict(ckpt['model'])
        print(f"  [CNN14] pretrained loaded from {pretrained_path}")

        # 主干冻结
        for p in self.backbone.parameters():
            p.requires_grad = False
        if unfreeze:
            # 仅解冻最后两个 conv block（conv_block5/6 + fc1），低学习率微调
            for m in [self.backbone.conv_block5, self.backbone.conv_block6,
                      self.backbone.fc1, self.backbone.bn0]:
                for p in m.parameters():
                    p.requires_grad = True

        # 多标签头（logits，无 sigmoid —— 阈值搜索阶段自算）
        if head_hidden:
            self.head = nn.Sequential(
                nn.Linear(2048, head_hidden), nn.ReLU(), nn.Dropout(0.3),
                nn.Linear(head_hidden, num_classes),
            )
        else:
            self.head = nn.Linear(2048, num_classes)
        nn.init.xavier_uniform_(self.head[-1].weight if head_hidden else self.head.weight)
        self.head[-1].bias.data.fill_(0.) if head_hidden else self.head.bias.data.fill_(0.)

    def forward(self, x):
        emb = self.backbone(x)
        return self.head(emb)


# ======================== 波形数据集（32kHz 原始波形） ========================


class WaveformTransferDataset(MultiLabelDataset):
    """复用 MultiLabelDataset 的样本构建 + 物理混合，但返回 32kHz 原始波形。

    CNN14 内部自算 log-mel，因此 __getitem__ 直接返回波形（而非 Mel 频谱图）。
    波形做逐片段 peak 归一化到 [-1, 1]，匹配 AudioSet 预训练的输入约定，
    并消除"多标签样本 RMS 混合更响"的幅度伪特征。
    """

    def _compute_mel(self, waveform):
        w = np.asarray(waveform, dtype=np.float32)
        peak = np.max(np.abs(w))
        if peak > 1e-6:
            w = w / peak
        return w


def create_transfer_loaders(dataset_name, class_names, data_dir, batch_size,
                            max_samples_per_class, multi_label_ratio,
                            negative_classes=None, seed=RANDOM_SEED):
    """创建 32kHz 波形多标签数据加载器（train/val/test 划分与主流程一致）。"""
    cache = RawDataCache(dataset_name, class_names)

    if dataset_name == "AirCompressor":
        cache.load_air_compressor(data_dir, sample_rate=PANNS_SAMPLE_RATE,
                                  negative_classes=negative_classes)
    elif dataset_name == "MIMII_DG":
        cache.load_mimii_dg(data_dir, sample_rate=PANNS_SAMPLE_RATE)
    elif dataset_name == "DCASE2020":
        cache.load_dcase2020(data_dir, machine_types=["valve", "pump", "fan"],
                             sample_rate=PANNS_SAMPLE_RATE)
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    full_dataset = WaveformTransferDataset(
        dataset_name=dataset_name,
        class_names=class_names,
        raw_cache=cache,
        n_mels=64, n_fft=1024, hop_length=320,
        sample_rate=PANNS_SAMPLE_RATE,
        multi_label_ratio=multi_label_ratio,
        max_samples_per_class=max_samples_per_class,
        seed=seed,
        negative_classes=negative_classes,
        use_delta=False,
        spec_augment=False,
    )

    total = len(full_dataset)
    indices = list(range(total))
    rng = np.random.RandomState(seed)
    rng.shuffle(indices)
    n_train = int(total * 0.7)
    n_val = int(total * 0.15)

    train_loader = DataLoader(Subset(full_dataset, indices[:n_train]),
                              batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(Subset(full_dataset, indices[n_train:n_train + n_val]),
                            batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(Subset(full_dataset, indices[n_train + n_val:]),
                             batch_size=batch_size, shuffle=False, num_workers=0)

    print(f"  Split: {n_train} train | {n_val} val | {total - n_train - n_val} test")
    return full_dataset, train_loader, val_loader, test_loader


# ======================== 差分学习率训练 ========================


def train_transfer_model(model, train_loader, val_loader, full_dataset,
                         num_epochs, num_classes, device,
                         head_lr=1e-3, backbone_lr=1e-4,
                         weight_decay=1e-4, early_stopping_patience=15,
                         curriculum_epochs=10, model_save_path=None, verbose=True):
    """冻结/微调 CNN14 的多标签训练。

    与 train_model_multi_label 的区别：差分学习率 —— 头用 head_lr（随机初始化需
    较大 LR），解冻的主干用 backbone_lr（低 10 倍，避免破坏预训练特征）。
    """
    label_sum = np.zeros(num_classes, dtype=np.float64)
    for s in full_dataset.samples:
        label_sum += np.asarray(s["label"], dtype=np.float64)
    num_pos = label_sum
    num_neg = max(len(full_dataset.samples), 1) - num_pos
    pos_weight = torch.tensor(
        np.sqrt(num_neg / np.maximum(num_pos, 1.0)),
        dtype=torch.float32, device=device,
    )
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    head_params = list(model.head.parameters())
    backbone_params = [p for p in model.backbone.parameters() if p.requires_grad]
    param_groups = [{"params": head_params, "lr": head_lr}]
    if backbone_params:
        param_groups.append({"params": backbone_params, "lr": backbone_lr})
    optimizer = torch.optim.Adam(param_groups, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5)

    if verbose:
        print(f"  pos_weight(sqrt): {[f'{w:.2f}' for w in pos_weight.cpu().numpy()]}")
        print(f"  LR: head={head_lr:.0e}, backbone={backbone_lr:.0e} "
              f"({'None' if not backbone_params else len(backbone_params)} backbone groups)")

    best_val_loss = float("inf")
    best_state = None
    wait = 0
    for epoch in range(1, num_epochs + 1):
        in_curriculum = epoch <= curriculum_epochs
        if in_curriculum and not full_dataset.curriculum:
            full_dataset.set_curriculum(True)
        elif not in_curriculum and full_dataset.curriculum:
            full_dataset.set_curriculum(False)

        train_loss = train_multi_label_epoch(model, train_loader, criterion, optimizer, device)
        val_loss = val_multi_label_epoch(model, val_loader, criterion, device)
        scheduler.step(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            wait = 0
            if model_save_path:
                torch.save({"model_state_dict": best_state, "val_loss": val_loss}, model_save_path)
        else:
            wait += 1

        current_lr = optimizer.param_groups[0]["lr"]
        marker = " *" if val_loss == best_val_loss else ""
        if verbose:
            print(f"Epoch {epoch:>4}/{num_epochs} | train_loss: {train_loss:.4f} | "
                  f"val_loss: {val_loss:.4f}{marker} | lr(head): {current_lr:.2e}"
                  f"{' [C]' if in_curriculum else ''}")

        if wait >= early_stopping_patience:
            if verbose:
                print(f"[T] Early stopping at epoch {epoch}. Best val_loss: {best_val_loss:.4f}")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    return best_val_loss


# ======================== 主流程 ========================


def run_transfer(cfg_name, cfg, device, unfreeze=False, head_hidden=None, lr=None):
    print(f"\n{'#'*70}")
    print(f"#  [{cfg_name}] PANNs CNN14 Transfer Learning")
    print(f"{'#'*70}")

    print(f"\n[Loading] {cfg_name} 32kHz waveform data...")
    full_ds, train_loader, val_loader, test_loader = create_transfer_loaders(
        dataset_name=cfg_name,
        class_names=cfg["class_names"],
        data_dir=cfg["data_dir"],
        batch_size=cfg["batch_size"],
        max_samples_per_class=cfg["max_samples_per_class"],
        multi_label_ratio=cfg["multi_label_ratio"],
        negative_classes=cfg.get("negative_classes"),
    )

    print(f"\n[Model] Cnn14Transfer (unfreeze={unfreeze}, head_hidden={head_hidden})...")
    model = Cnn14Transfer(
        num_classes=cfg["num_classes"],
        pretrained_path=str(PRETRAINED_PATH),
        unfreeze=unfreeze,
        head_hidden=head_hidden,
    ).to(device)
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    print(f"  [Cnn14Transfer] {n_trainable:,}/{n_total:,} trainable params")

    save_path = str(MODEL_SAVE_DIR / f"multilabel_{cfg_name.lower().replace(' ', '_')}_panns.pt")
    train_transfer_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        full_dataset=full_ds,
        num_epochs=cfg["epochs"],
        num_classes=cfg["num_classes"],
        device=device,
        head_lr=lr if lr is not None else 1e-3,
        backbone_lr=1e-4 if unfreeze else 0.0,
        curriculum_epochs=cfg["curriculum_epochs"],
        model_save_path=save_path,
        verbose=True,
    )

    print(f"\n[Threshold Search] ...")
    val_logits, val_labels = predict_multi_label(model, val_loader, device)
    thresholds, val_f1s = find_best_thresholds(val_logits, val_labels, cfg["num_classes"])

    print(f"\n[Evaluation] Test set...")
    test_logits, test_labels = predict_multi_label(model, test_loader, device)
    res = evaluate_multi_label(test_logits, test_labels, thresholds)

    print(f"  Macro F1:  {res['macro_f1']:.4f}")
    print(f"  Micro F1:  {res['micro_f1']:.4f}")
    print(f"  Weighted F1: {res['weighted_f1']:.4f}")
    print(f"  Hamming Loss: {res['hamming_loss']:.4f}")
    print(f"  Subset Accuracy: {res['subset_accuracy']:.2%}")
    print(f"\n  Per-class F1:")
    for i, name in enumerate(cfg["class_names"]):
        print(f"    {name:<25}: F1={res['per_class_f1'][i]:.3f}  "
              f"(P={res['per_class_precision'][i]:.3f}, "
              f"R={res['per_class_recall'][i]:.3f})")

    return res


def main():
    import argparse
    parser = argparse.ArgumentParser(description="PANNs CNN14 transfer learning for multi-label fault diagnosis")
    parser.add_argument("--datasets", nargs="*", default=None)
    parser.add_argument("--unfreeze", action="store_true",
                        help="解冻 CNN14 最后两个 conv block + fc1 做微调（低学习率）")
    parser.add_argument("--head-hidden", type=int, default=None,
                        help="多标签头隐藏层维度（默认单线性层）")
    parser.add_argument("--lr", type=float, default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"{'='*70}")
    print(f"PANNs CNN14 Transfer Learning — Multi-label Concurrent Fault Detection")
    print(f"Device: {device} | Pretrained: {PRETRAINED_PATH}")
    print(f"{'='*70}")

    if not PRETRAINED_PATH.exists():
        print(f"[FATAL] pretrained weights not found: {PRETRAINED_PATH}")
        sys.exit(1)

    all_results = {}
    run_configs = args.datasets if args.datasets else list(DATASET_CONFIGS.keys())
    for cfg_name in run_configs:
        if cfg_name not in DATASET_CONFIGS:
            print(f"[WARN] Unknown dataset '{cfg_name}', skipped.")
            continue
        res = run_transfer(cfg_name, DATASET_CONFIGS[cfg_name], device,
                           unfreeze=args.unfreeze, head_hidden=args.head_hidden,
                           lr=args.lr)
        all_results[cfg_name] = res

    print(f"\n{'='*80}")
    print(f"TRANSFER FINAL SUMMARY")
    print(f"{'='*80}")
    print(f"\n{'Dataset':<18} {'Macro F1':>10} {'Micro F1':>10} {'Subset Acc':>12}")
    print("-" * 55)
    for cfg_name, r in all_results.items():
        print(f"{cfg_name:<18} {r['macro_f1']:>9.2%} {r['micro_f1']:>9.2%} {r['subset_accuracy']:>11.2%}")

    out_path = MODEL_SAVE_DIR / "multilabel_results_transfer.json"
    clean = {k: {kk: vv for kk, vv in v.items()
                 if isinstance(vv, (str, int, float, list, bool, type(None)))}
             for k, v in all_results.items()}
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(clean, f, indent=2, ensure_ascii=False)
    print(f"\n[OK] Results saved to {out_path}")


if __name__ == "__main__":
    main()
