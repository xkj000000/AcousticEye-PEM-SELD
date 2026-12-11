"""Run AcousticEye with the team's trained acoustic classifier."""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import math
import msvcrt
from pathlib import Path
import subprocess
import sys
import threading
import time
import wave


ROOT = Path(__file__).resolve().parents[1]
ACOUSTIC = ROOT / "acousticeye"
sys.path[:0] = [str(ACOUSTIC / "tools"), str(ROOT / "fault_diagnosis_system")]

from submit_model_result import submit_result
from site_calibration import Confirmation, Profile, build_profile
from wifi_transport import wifi_config_path


class Unreviewable(ValueError):
    """The request does not contain a usable model input."""


class Detector:
    def __init__(self, dataset, model, profile=None):
        self.confirmation = Confirmation(profile) if profile else None
        self.robust = None
        self.background = None
        self.reference = None
        self.joint_trackers = {}
        self.industrial = None
        if model == 'Industrial':
            from models.industrial_support import IndustrialSupport
            self.industrial = IndustrialSupport()
            if dataset != 'AirCompressor':
                raise ValueError('当前工业识别参考为公开空压机数据，其他设备需建立正常参考')
            model = 'JointAirCompressor'
        if model == 'BearingPlayback':
            if dataset != 'AirCompressor' or profile:
                raise ValueError('轴承样本联调仅适用于空压机数据集，无需现场校准配置')
            from bearing_reference import BearingReference, SAMPLE_NAME
            from config import AIRCOMPRESSOR_DATA_DIR
            self.reference = BearingReference(AIRCOMPRESSOR_DATA_DIR/'Bearing'/SAMPLE_NAME)
            self.model_name = 'bearing-reference-playback/Reading171'
            return
        if model in ('RobustAirCompressor','JointAirCompressor'):
            if dataset != "AirCompressor":
                raise ValueError("RobustAirCompressor 仅适用于 AirCompressor")
            from models.robust_aircompressor import RobustAirCompressor, features
            import numpy as np
            import preprocess

            self.robust = RobustAirCompressor()
            if model == 'JointAirCompressor':
                self.background = RobustAirCompressor(ROOT/'fault_diagnosis_system/models/aircompressor_joint_v1.json')
                self.robust.model_name = self.background.model_name = 'public-dataset/AirCompressor/JointAirCompressor-v1'
            self.model_name = 'industrial/acoustic-support-v1' if self.industrial else self.robust.model_name
            warmup = preprocess.librosa.resample(np.zeros(96000,dtype=np.float32),orig_sr=48000,target_sr=16000)
            self.robust.scores(features(warmup))
            return
        import numpy as np
        import predict
        import preprocess
        import torch

        torch.set_num_threads(2)
        self.predictor = predict.Predictor(dataset, model)
        self.model_name = f"public-dataset/{dataset}/{model}"
        # Finish lazy feature loading before the capture process can publish requests.
        signal = np.zeros(48000, dtype=np.float32)
        signal[::160] = 0.5
        resampled = preprocess.librosa.resample(signal, orig_sr=48000, target_sr=16000)
        spec = preprocess.waveform_to_mel(resampled, use_delta=self.predictor.use_delta)
        self.predictor.probabilities([spec])

    def classify(self, audio):
        if self.reference:
            raise Unreviewable('轴承样本联调需要四麦原始音频')
        if self.background:
            from preprocess import load_audio
            return self.classify_joint_signal(load_audio(audio, target_sr=16000)[0])
        if self.robust:
            return self.robust.classify(audio)
        started = time.perf_counter()
        result = self.predictor.predict_file(audio)
        if result is None:
            raise Unreviewable("没有有效的模型子窗口")
        return self.summarize(result, started)

    def summarize(self, result, started):
        labels = []
        classes = {}
        for index, name in enumerate(result["class_names"]):
            hits = int(result["preds"][:, index].sum())
            if hits:
                labels.append(name)
            classes[name] = {
                "peak": float(result["probs"][:, index].max()),
                "threshold": result["thresholds"][index],
                "hits": hits,
            }
        score = max(classes[name]["peak"] for name in (labels or classes))
        return dict(
            is_fault=bool(labels), label=",".join(labels) or "normal",
            score=score, model_name=self.model_name,
            details=dict(labels=labels, classes=classes, subwindows=len(result["probs"]),
                         seconds=round(time.perf_counter() - started, 4)),
        )





    def industrial_verdict(self, y, verdict):
        from models.robust_aircompressor import features
        support=self.industrial.evaluate(features(y))
        details=dict(verdict['details'], industrial_support=support)
        label=verdict['label']
        accepted=(support['supported'] and support['agreement']>=.8 and
                  (support['label']==label or support['label']=='Healthy' and label=='normal'
                   or support['label']=='Other' and label=='background'))
        if not accepted:
            mechanical=(support['supported'] and support['agreement']>=.8
                        and support['label'] not in ('Healthy','Other','unknown')
                        and support['normal_distance_ratio']>1.)
            label='unknown_anomaly' if mechanical else 'unknown'
            details.update(decision='candidate' if mechanical else 'abstained',
                           candidate=label,uncertainty_reason='class_or_domain_unsupported')
        return dict(verdict,is_fault=label not in ('normal','background','unknown'),label=label,
                    model_name=self.model_name,details=details)

    def classify_joint_signal(self, y):
        import numpy as np
        from scipy.signal import welch

        adapted = self.background.classify_samples(y)
        freq, power = welch(y, 16000, nperseg=2730)
        band = power[(freq>=100)&(freq<5500)]
        concentrated = float(np.sort(band)[-18:].sum()/max(float(band.sum()),1e-12))
        tonal = concentrated >= .88
        if tonal or adapted["label"] == "background":
            adapted.update(is_fault=False,label="background", score=adapted['details']['scores']['Other'])
            adapted["details"].update(decision="background",
                background_gate="joint_tonal_background" if tonal else "joint_learned_background",
                spectral_concentration=round(concentrated,4))
            return self.industrial_verdict(y,adapted) if self.industrial else adapted
        reference = self.robust.classify_samples(y)
        verdict = reference if reference["label"] != "unknown" else adapted
        if reference['label'] != adapted['label']:
            verdict['details']['classifier_votes'] = dict(original=reference['label'], adapted=adapted['label'])
        return self.industrial_verdict(y,verdict) if self.industrial else verdict


    def track_joint(self, events, request):
        from joint_tracking import DirectionTracker
        session = request.get("session_id")
        if session is None:
            return
        tracker = self.joint_trackers.get(session)
        if tracker is None:
            if len(self.joint_trackers) >= 12:
                del self.joint_trackers[next(iter(self.joint_trackers))]
            tracker = self.joint_trackers[session] = DirectionTracker()
        tracker.update(events, request["end_sample"])

    def reference_verdict(self, audio, request, started):
        import numpy as np
        usable=(audio.ndim==2 and audio.shape[1]==4 and np.isfinite(audio).all()
                and len(audio)>=round(.65*48000) and np.min(np.std(audio[-31200:],axis=0))>=1/32768
                and np.mean(np.abs(audio[-31200:])>=.999)<.10)
        if not usable:
            self.reference.last_diagnostic=dict(direction_status='invalid_audio')
        matched = self.reference.locate(audio) if usable else None
        events = []
        if matched:
            angle, score = matched
            events.append(dict(angle=angle, label="Bearing", score=score, is_fault=True,
                classifier=self.model_name, location_valid=True, verified=False,
                details=dict(reference_match=True,reference_diagnostic=self.reference.last_diagnostic)))
        age=(self.reference.last_diagnostic or {}).get('direction_age_seconds')
        if age is not None:
            for row in events:
                row['direction_sample']=request['end_sample']-round(age*48000)
        self.track_joint(events, request)
        for row in events:
            row["verified"] = row["location_valid"]
            row["site_status"] = "reference_confirmed" if row["verified"] else "reference_direction_pending"
        diagnostic=self.reference.last_diagnostic or {}
        present=bool(events) or diagnostic.get('matched_candidates',0)>0
        possible=diagnostic.get('best_reference_match',0.)>=.39
        state='fault' if present and usable else 'normal' if usable and not possible else 'uncertain'
        label='Bearing' if state=='fault' else 'normal' if state=='normal' else 'unknown'
        return dict(is_fault=state=='fault', label=label,
            score=events[0]["score"] if events else diagnostic.get('best_reference_match',0.),
            model_name=self.model_name,
            details=dict(joint_events=events, model_input="raw_four_joint", reference_mode=True,
                         scene=dict(state=state,scope='bearing_reference',label=label,
                                    reason='direction_pending' if present and not events else 'reference_inconclusive' if state=='uncertain' else None),
                         reference_diagnostic=self.reference.last_diagnostic,
                         seconds=round(time.perf_counter()-started,4)))

    def classify_joint(self, wav_file, request):
        import numpy as np

        started = time.perf_counter()
        with wave.open(str(wav_file), "rb") as source:
            data = np.frombuffer(source.readframes(source.getnframes()), "<i2").reshape(-1,4).astype(np.float32)/32768
        if self.reference:
            return self.reference_verdict(data, request, started)
        import preprocess
        from scipy.signal import resample_poly
        from joint_localization import INPUT, JointSpatialFrontEnd, resolve_shared_faults

        if not hasattr(self, 'joint_front'):
            self.joint_front = JointSpatialFrontEnd()
        signals = self.joint_front.separate_evidence(data, request["joint_sources"])
        recent = self.joint_front.separate_evidence(data[-14400:], request['joint_sources'])
        available = set(range(len(recent)))
        events, sampled = [], []
        for angle, support, audio in signals:
            y = resample_poly(audio, 1, 3)
            if self.robust:
                try:
                    verdict = self.classify_joint_signal(y) if self.background else self.robust.classify_samples(y)
                except ValueError:
                    continue
                scores = {verdict["label"]: verdict["score"]} if verdict["is_fault"] else {}
            else:
                specs = [preprocess.waveform_to_mel(segment, use_delta=self.predictor.use_delta)
                         for segment in preprocess.segment_audio(preprocess.remove_dc_normalize(y), 16000)
                         if np.std(segment)>1e-5]
                if not specs:
                    continue
                probabilities = self.predictor.probabilities(specs)
                verdict = self.summarize(dict(class_names=self.predictor.class_names, probs=probabilities,
                    preds=(probabilities>=self.predictor.thresholds).astype(int), thresholds=self.predictor.thresholds.tolist()), started)
                scores = {label: row["peak"] for label, row in verdict["details"]["classes"].items() if row["hits"]}
            latest=min(available,key=lambda key:abs((recent[key][0]-angle+180)%360-180),default=None)
            localized=len(signals)<=4 and latest is not None and abs((recent[latest][0]-angle+180)%360-180)<=40
            if localized:
                available.remove(latest)
                angle=recent[latest][0]
            events.append(dict(angle=angle, recent_direction=localized, spatial_support=round(support, 5), fault_labels=list(scores),
                fault_scores=scores, label=verdict["label"], score=verdict["score"], is_fault=verdict["is_fault"],
                classifier=verdict["model_name"], details=verdict["details"], verified=False))
            sampled.append(y)
        resolve_shared_faults(events)
        for row in events:
            row['location_valid'] = row['location_valid'] and row['recent_direction']
        self.track_joint(events, request)
        for row, y in zip(events, sampled):
            row["site_status"] = "no_site_calibration"
            if self.confirmation and row["location_valid"]:
                slot = row.get('track_id', row['angle']//10+1)
                profile_request = dict(request, model_input=INPUT, source_id=slot, native_source_ids=[slot],
                    direction_valid=True, direction_deg=row["angle"],
                    active_fraction=float(np.mean(np.abs(y) > .0001) >= .1))
                field, state = self.confirmation.evaluate(profile_request, (y,16000))
                row["site_status"] = state["state"]
                if field and (field["label"] in row["located_labels"] or
                              field["label"] == "normal" and row["label"] == "normal"):
                    row["verified"] = True
                    row["label"] = field["label"]
        faults = [row for row in events if row["is_fault"]]
        strongest = max(faults or events, key=lambda row: (row["verified"], row["location_valid"], row["score"]), default=None)
        label = strongest["label"] if strongest else "unknown"
        state=('fault' if faults else 'normal' if events and
               all(row['label'] in ('normal','background') for row in events) else 'uncertain')
        return dict(is_fault=bool(faults), label=label, score=strongest["score"] if strongest else 0.,
                    model_name=self.model_name, details=dict(joint_events=events, model_input=INPUT,auto_sources=request['joint_sources']<0,
                    scene=dict(state=state,scope='industrial',label=label),
                    detected_directions=len(signals),crowded=len(signals)>4,seconds=round(time.perf_counter()-started,4)))


def request_audio(path):
    request = json.loads(path.read_text(encoding="utf-8"))
    handoff = path.parent.parent
    session = json.loads((handoff / "session.json").read_text(encoding="utf-8"))
    if (request["protocol"] != "acousticeye.file.v1" or
            request["segment_id"] != path.stem or request["session_id"] != session["session_id"] or
            type(request["source_id"]) is not int or request["source_id"] < 1):
        raise Unreviewable("请求身份或协议不匹配")
    if request.get("model_input", "enhanced_source") != session.get("model_input", "enhanced_source"):
        raise Unreviewable("识别输入与会话配置不匹配")
    joint = request.get('model_input') == 'raw_four_joint'
    if (request["missing_samples"] != 0 or not joint and request["active_fraction"] <= 0 or
            request["separation_ready_fraction"] < 1):
        raise Unreviewable("音频缺帧、无活动或分离尚未就绪")
    created = datetime.fromisoformat(request["created_at"])
    age = (datetime.now(timezone.utc) - created).total_seconds()
    # created_at is stamped before publication. Allow queued WAVs the same
    # freshness interval starting at the ready file's atomic publication.
    age = min(age, time.time() - path.stat().st_mtime)
    remaining = session["config"]["result_timeout_seconds"] - age
    if not math.isfinite(remaining) or remaining <= 0:
        raise Unreviewable("请求已超过结果等待时限")
    expected = f"audio/{path.stem}.wav"
    audio_root = (handoff / "audio").resolve()
    audio = (audio_root / f"{path.stem}.wav").resolve()
    if request["audio_path"] != expected or audio_root.parent != handoff.resolve() or audio.parent != audio_root:
        raise Unreviewable("音频路径与请求不匹配")
    with wave.open(str(audio), "rb") as wav:
        rate = wav.getframerate()
        frames = wav.getnframes()
        channels = 4 if joint else 1
        if (wav.getnchannels(), wav.getsampwidth(), rate) != (channels, 2, request["sample_rate"]) or joint and rate != 48000:
            raise Unreviewable("需要与请求一致的 PCM16 音频通道和采样率")
        capture_rate = request.get("capture_sample_rate", 48000)
        expected_frames = round((request["end_sample"] - request["start_sample"]) * rate / capture_rate)
        if frames != expected_frames or frames < rate or len(wav.readframes(frames)) != frames * 2 * channels:
            raise Unreviewable("音频时长不足或数据不完整")
    return request, audio, time.monotonic() + remaining


def consume(path, detector):
    handoff = path.parent.parent
    if any((handoff / directory / path.name).exists()
           for directory in ("results", "processed", "processed_requests", "expired")):
        return
    status = handoff / "status.json"
    if status.exists() and json.loads(status.read_text(encoding="utf-8")).get("detector_state") == "session_closed":
        return
    request, audio, deadline = request_audio(path)
    if request.get('model_input') == 'raw_four_joint':
        verdict = detector.classify_joint(audio, request)
        if time.monotonic() >= deadline or not path.is_file():
            raise Unreviewable('推理结束时请求已过期')
        events = verdict['details']['joint_events']
        submit_result(path, **verdict, review_only=not any(row['verified'] for row in events))
        flags = [f"{row['angle']}° {row['label']}" for row in events if row['is_fault']]
        print(f"[四麦联合定位] {path.stem} " + (' / '.join(flags) if flags else '暂无故障提示'), flush=True)
        return
    verdict = detector.classify(audio)
    verdict["details"]["model_input"] = request.get("model_input", "enhanced_source")
    review_only = True
    if detector.confirmation:
        field, reason = detector.confirmation.evaluate(request, audio)
        verdict["details"]["site_calibration"] = reason
        if field:
            candidate = {key: verdict[key] for key in ("label", "score", "model_name")}
            verdict["details"]["public_model_candidate"] = candidate
            verdict.update(is_fault=field["label"] != "normal", label=field["label"],
                           score=field["score"], model_name=detector.confirmation.profile.name)
            review_only = False
    if time.monotonic() >= deadline or not path.is_file():
        raise Unreviewable("推理结束时请求已过期")
    submit_result(path, **verdict, review_only=review_only)
    state = "模型候选·待复核" if review_only else "现场校准判定"
    print(f"[{state}] {path.stem} {verdict['label']} {verdict['score']:.3f} "
          f"({verdict['details']['seconds']:.3f}s)", flush=True)


def watch(session_root, detector, stop):
    ignored = set()
    while not stop.is_set():
        requests = sorted([*session_root.glob("*/handoff/requests/*.json"),*session_root.glob("managed/*/handoff/requests/*.json")])
        ignored.intersection_update(requests)
        for path in requests:
            if stop.is_set():
                return
            if path in ignored:
                continue
            try:
                consume(path, detector)
            except FileNotFoundError:
                continue
            except (Unreviewable, ValueError, KeyError, TypeError, wave.Error, OSError, RuntimeError) as error:
                ignored.add(path)
                print(f"[待复核] {path.stem} {error}", file=sys.stderr, flush=True)
        stop.wait(0.1)


@contextmanager
def exclusive_worker(recordings):
    recordings.mkdir(parents=True, exist_ok=True)
    with (recordings / ".diagnosis.lock").open("a+b") as handle:
        handle.seek(0)
        try:
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as error:
            raise RuntimeError("该录音目录已有一个诊断程序") from error
        yield


def run_monitor(args, detector):
    recordings = args.output.resolve() if args.mode == "replay" else ACOUSTIC / "recordings"
    joint = args.separation == 'joint'
    visual_sources = 3 if args.sources == 0 else args.sources
    visual_engine = ('single' if visual_sources == 1 else 'hybrid') if joint else args.separation
    pipeline_config = "bearing_fault_pipeline_config.json" if detector.reference else "learned_fault_pipeline_config.json"
    command = [sys.executable, "-B", "-u", "-X", "utf8", str(ACOUSTIC / "tools/record_sources.py"),
               "--engine", visual_engine,
               "--fault-pipeline", "--max-sources", str(visual_sources), "--monitor",
               "--dir", str(recordings), "--storage-config", "learned_storage_config.json",
               "--pipeline-config", pipeline_config]
    if joint:
        command += ['--joint-sources', str(args.sources or -1)]
    if args.learned_config:
        learned_config = args.learned_config
        if not learned_config.is_absolute() and not learned_config.is_file():
            learned_config = ACOUSTIC / learned_config
        command += ["--learned-config", str(learned_config.resolve())]
    if args.separation == "directional":
        print("用六对麦克风时差跟踪方向，同一采样窗口逐路识别。", flush=True)
    if not joint and args.sources == 1 and args.model == "RobustAirCompressor" and not args.calibration:
        command += ["--single-reference-mic", "1"]
        print("识别使用右侧参考麦，试听使用保守增强。", flush=True)
    if args.mode == "replay":
        command += ["--input", str(args.audio.resolve())]
    else:
        command.append("--wifi")
        command += ["--wifi-config", str((args.wifi_config or wifi_config_path(ACOUSTIC)).resolve())]
        if args.web_control:
            command.append("--web-control")

    session_root = recordings if args.mode == "replay" else recordings / "managed"
    with exclusive_worker(recordings):
        stop = threading.Event()
        worker = threading.Thread(target=watch, args=(session_root, detector, stop), daemon=True)
        action = "开始离线回放。" if args.mode == "replay" else "连接后用 BOOT 开始或停止。"
        print(f"诊断已就绪 {detector.model_name}。{action}", flush=True)
        web_control = args.mode == "run" and args.web_control
        stdin = sys.stdin if web_control else None
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if web_control else 0
        with subprocess.Popen(command, cwd=ACOUSTIC, stdin=stdin, creationflags=flags) as receiver:
            worker.start()
            try:
                return receiver.wait()
            except KeyboardInterrupt:
                # Both processes share the console. Let the receiver finish its
                # Ctrl+C shutdown while the worker still services tail requests.
                return receiver.wait()
            finally:
                stop.set()
                worker.join(timeout=5)


def choose_separation(sources, requested):
    if requested in (None, 'joint'):
        return 'joint'
    if requested == 'single' and sources == 1:
        return 'single'
    if sources == 1:
        if requested:
            raise ValueError("单设备模式由 --sources 1 启用，请省略 --separation")
        return "single"
    if requested == "learned" and sources != 2:
        raise ValueError("WPE+ILRMA 模式需要 --sources 2")
    if requested == "directional" and sources > 4:
        raise ValueError("Only hybrid separation supports five sources")
    return requested or "hybrid"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    live = sub.add_parser("run", help="启动诊断和 Wi-Fi 录音")
    live.add_argument("--wifi-config", type=Path)
    live.add_argument("--web-control", action="store_true", help=argparse.SUPPRESS)
    replay = sub.add_parser("replay", help="离线回放原始四麦录音并运行完整链路")
    replay.add_argument("audio", type=Path)
    replay.add_argument("--output", type=Path, default=ACOUSTIC / "recordings" / "replays")
    offline = sub.add_parser("diagnose", help="离线分析单个 WAV")
    offline.add_argument("audio", type=Path)
    calibration = sub.add_parser("calibrate", help="使用标注过的现场录音建立并验证设备校准文件")
    calibration.add_argument("--train", type=Path, required=True)
    calibration.add_argument("--validation", type=Path, required=True)
    calibration.add_argument("--output", type=Path, required=True)
    calibration.add_argument("--sources", type=int, choices=(1, 2, 3, 4, 5), required=True)
    for mode in (live, replay):
        mode.add_argument("--sources", type=int, choices=(0, 1, 2, 3, 4, 5))
        mode.add_argument("--calibration", type=Path, help="通过留出验证的现场校准 JSON")
    for mode in (live, replay, calibration):
        mode.add_argument("--learned-config", type=Path, help="WPE+ILRMA configuration JSON")
        mode.add_argument("--separation", choices=("joint", "hybrid", "directional", "learned"), help="多源提取方案")
    for mode in (live, replay, offline):
        mode.add_argument("--dataset", choices=("AirCompressor", "MIMII_DG", "DCASE2020"), default="AirCompressor")
        mode.add_argument("--model", choices=("Industrial", "JointAirCompressor", "BearingPlayback", "Ensemble", "ImprovedConvLSTM", "Deep-CNN", "RobustAirCompressor"))
    args = parser.parse_args()
    try:
        if args.mode == "calibrate":
            separation = choose_separation(args.sources, args.separation)
            print(json.dumps(build_profile(args.train, args.validation, args.output, args.sources, separation),
                             ensure_ascii=False, indent=2))
            return 0
        profile = None
        if args.mode in ("run", "replay"):
            if args.calibration:
                profile = Profile.load(args.calibration)
                if args.sources is not None and args.sources != profile.sources:
                    raise ValueError("声源模式与校准文件不一致")
            args.sources = args.sources if args.sources is not None else (profile.sources if profile else 2 if args.separation == 'learned' else 0)
            if args.sources == 0 and args.separation not in (None,'joint'):
                raise ValueError('自动声源仅适用于联合定位模式')
            requested = args.separation or 'joint'
            if args.learned_config and (args.sources == 1 or requested == "directional"):
                raise ValueError("--learned-config requires hybrid or learned separation")
            args.separation = choose_separation(args.sources, requested)
            if profile and args.separation != profile.separation:
                raise ValueError("声源提取方式与校准文件不一致")
            print(("声源模式：自动发现" if args.sources == 0 else f"声源模式：{args.sources} 路")
                  + (f"，校准：{profile.name}" if profile else "，故障候选留待复核。"), flush=True)
        if args.model is None:
            args.model = ('Industrial' if args.dataset == 'AirCompressor' and args.mode in ('run','replay')
                          and args.separation == 'joint' else 'Ensemble')
        if args.mode in ('run','replay'):
            print(f"正在加载 {args.dataset} / {args.model} 并预热音频特征。", flush=True)
        if args.model == 'BearingPlayback' and (args.mode not in ('replay', 'run') or args.separation != 'joint'):
            raise ValueError('轴承样本联调仅支持四麦联合定位与回放')
        detector = Detector(args.dataset, args.model, profile)
        if args.mode in ("run", "replay"):
            return run_monitor(args, detector)
        print(json.dumps(detector.classify(args.audio), ensure_ascii=False, indent=2, allow_nan=False))
        return 0
    except (Unreviewable, ImportError, ValueError, KeyError, TypeError, OSError, RuntimeError) as error:
        print(f"[诊断未完成] {error}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
