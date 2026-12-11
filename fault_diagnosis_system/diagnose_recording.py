# -*- coding: utf-8 -*-
"""
diagnose_recording.py — 录音 → 诊断 桥接脚本
=============================================
把「声音收集与定位」系统录出来的 WAV，喂进故障诊断模型，输出诊断结论。

两套系统的对接点（数据流）：

  声音收集与定位/tools/record_wav.py   →  recordings/*.wav  (48kHz / 16bit 单声道)
                          ↓  (本脚本)
  fault_diagnosis_system/predict.py    →  故障类别（多标签）

record_wav.py 录出的是 48kHz 单声道，诊断前 preprocess.py 会自动重采样到
16kHz，无需手动转换。

用法：
  python diagnose_recording.py                          # 诊断默认录音目录里的所有 WAV
  python diagnose_recording.py --audio xxx.wav          # 诊断单个文件（显示完整分段结果）
  python diagnose_recording.py --dir 某目录             # 诊断某个目录下所有 WAV
  python diagnose_recording.py --dataset MIMII_DG --model Ensemble
  python diagnose_recording.py --verbose                # 批量时也打印每个文件的分段明细
"""

import argparse
import contextlib
import io
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

import predict  # 复用其 checkpoint 定位 / 模型构建 / 阈值加载逻辑

DEFAULT_DATASET = "AirCompressor"   # 占位模型；中期答辩换成微调后的模型
DEFAULT_MODEL = "Ensemble"          # ImprovedConvLSTM + Deep-CNN 集成，精度最高


def default_recording_dir():
    """默认读取合并项目按声源保存的事件录音。"""
    root = Path(__file__).resolve().parent.parent
    return root / "acousticeye" / "recordings" / "managed"


def diagnose_one(audio_path, dataset, model, verbose=False):
    """
    诊断单个音频文件。

    - verbose=True：原样打印 predict.run_inference 的完整分段结果；
    - verbose=False：抑制内部打印，只返回结果字典，由调用方做简洁汇总。
    """
    audio_path = Path(audio_path)
    if verbose:
        print(f"\n===== {audio_path.name} =====")
        return predict.run_inference(str(audio_path), dataset, model)

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        result = predict.run_inference(str(audio_path), dataset, model)
    return result


def clean_summary(audio_path, result):
    """把单个文件的诊断结果压成一行结论。"""
    name = Path(audio_path).name
    if result is None:
        return f"  {name:<34} ⚠ 无有效片段（太短或静音）"

    class_names = result["class_names"]
    probs = result["probs"]       # (N, C)
    preds = result["preds"]       # (N, C)

    detected = [j for j in range(len(class_names)) if preds[:, j].sum() > 0]
    if not detected:
        return f"  {name:<34} → 正常 / 无故障"

    conf = "、".join(
        f"{class_names[j]} {float(probs[:, j].mean()) * 100:.0f}%"
        for j in detected
    )
    return f"  {name:<34} → 故障: {conf}"


def main():
    ap = argparse.ArgumentParser(description="录音 WAV → 多标签故障诊断（两套系统桥接）")
    ap.add_argument("--audio", default=None, help="单个音频文件路径")
    ap.add_argument("--dir", default=None, help="音频目录（默认扫描联合项目的逐声源事件）")
    ap.add_argument("--dataset", default=DEFAULT_DATASET,
                    choices=["AirCompressor", "MIMII_DG", "DCASE2020"])
    ap.add_argument("--model", default=DEFAULT_MODEL,
                    choices=["ImprovedConvLSTM", "Deep-CNN", "Ensemble"])
    ap.add_argument("--verbose", action="store_true", help="打印每个文件的分段明细")
    args = ap.parse_args()

    # ---- 收集要诊断的音频列表 ----
    if args.audio:
        files = [Path(args.audio)]
        if not files[0].exists():
            print(f"[!] 文件不存在: {files[0]}")
            return
        verbose = True  # 单文件默认打印完整结果
    else:
        folder = Path(args.dir) if args.dir else default_recording_dir()
        if not folder.exists():
            print(f"[!] 录音目录不存在: {folder}")
            print("    先启动联合监测，或加 --dir 指定已有音频目录。")
            return
        # 用 suffix.lower() 判断，避免 Windows 大小写不敏感文件系统下 *.wav 与 *.WAV 重复匹配
        candidates = folder.iterdir() if args.dir else folder.glob("*/sound_events/*")
        files = sorted(p for p in candidates if p.is_file() and p.suffix.lower() == ".wav")
        if not files:
            print(f"[!] 目录里没有 WAV 文件: {folder}")
            return
        verbose = args.verbose

    # ---- 逐个诊断 ----
    print(f"数据集: {args.dataset} | 模型: {args.model} | 共 {len(files)} 个音频\n")
    for f in files:
        try:
            result = diagnose_one(f, args.dataset, args.model, verbose=verbose)
            if not verbose:
                print(clean_summary(f, result))
        except FileNotFoundError as e:
            print(f"  {f.name:<34} ✗ {e}")
        except Exception as e:
            print(f"  {f.name:<34} ✗ 诊断失败: {e}")

    print("\n提示：当前用的是公开数据集训练的占位模型；中期答辩前需换微调后的模型。")


if __name__ == "__main__":
    main()
