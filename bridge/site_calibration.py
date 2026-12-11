"""Calibrate and confirm repeatable fault signatures for one recording setup."""

from collections import Counter, OrderedDict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from fault_pipeline import atomic_json


SCHEMA = "acousticeye.site-calibration.v1"
FEATURES = 32
MIN_MARGIN = 0.15
REQUIRED_WINDOWS = 3


def signatures(path):
    from preprocess import load_audio, remove_dc_normalize, segment_audio, waveform_to_mel

    audio, rate = path if isinstance(path, tuple) else load_audio(path)
    if not len(audio) or not np.isfinite(audio).all():
        raise ValueError(f"无法读取有效音频：{path}")
    audio = remove_dc_normalize(audio)
    frames = []
    for window in segment_audio(audio, rate):
        if np.std(window) < 1e-6:
            frames.append(None)
            continue
        mel = waveform_to_mel(window, rate)[0].reshape(16, 4, -1)
        q10, median, q90 = np.percentile(mel, (10, 50, 90), axis=(1, 2))
        frames.append(np.concatenate((median, q90 - q10)))
    # Live requests are two seconds. Each is described by three overlapping
    # within-request one-second mel summaries.
    blocks = [np.median(frames[i:i+3], axis=0) for i in range(len(frames)-2)
              if all(frame is not None for frame in frames[i:i+3])]
    if not blocks:
        raise ValueError(f"需要至少两秒有效录音：{path}")
    return np.asarray(blocks)


class Profile:
    def __init__(self, data):
        self.sources = data["sources"]
        self.separation = data.get("separation", "single" if self.sources == 1 else "learned")
        self.labels = tuple(data["labels"])
        self.center = np.asarray(data["center"], dtype=float)
        self.scale = np.asarray(data["scale"], dtype=float)
        self.prototypes = np.asarray(data["prototypes"], dtype=float)
        self.radii = np.asarray(data["radii"], dtype=float)
        count = len(self.labels)
        valid_mode = (self.separation == "joint" and self.sources in (1, 2, 3, 4, 5) or
                      self.separation == "single" and self.sources == 1 or
                      self.separation == "learned" and self.sources == 2 or
                      self.separation == "directional" and self.sources in (2, 3, 4) or
                      self.separation == "hybrid" and self.sources in (2, 3, 4, 5))
        if (data.get("schema") != SCHEMA or type(self.sources) is not int or not valid_mode
                or len(set(self.labels)) != count or count < 2 or "normal" not in self.labels
                or any(not isinstance(label, str) or not label.strip() or len(label) > 128
                       for label in self.labels)
                or self.center.shape != (FEATURES,) or self.scale.shape != (FEATURES,)
                or self.prototypes.shape != (count, FEATURES) or self.radii.shape != (count,)
                or any(not np.isfinite(array).all() for array in
                       (self.center, self.scale, self.prototypes, self.radii))
                or np.any(self.scale <= 0) or np.any(self.radii <= 0)):
            raise ValueError("现场校准文件的类别或特征参数无效")
        digest = sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()[:12]
        self.name = f"site-calibrated/{digest}"

    @classmethod
    def load(cls, path):
        data = json.loads(path.read_text(encoding="utf-8"))
        profile = cls(data)
        counts = data.get("validation", {})
        if set(counts) != set(profile.labels) or any(
                item["files"] < 2 or item["passed"] != item["files"] for item in counts.values()):
            raise ValueError("现场校准文件缺少各类别通过的留出验证")
        return profile

    def predict(self, features):
        features = (np.asarray(features) - self.center) / self.scale
        distances = np.mean((self.prototypes - features)**2, axis=1)
        first, second = np.argsort(distances)[:2]
        margin = 1 - distances[first] / max(distances[second], 1e-12)
        if distances[second] <= 1e-12 or margin < MIN_MARGIN or distances[first] > self.radii[first]:
            return None
        return {"label": self.labels[first], "score": float(margin)}



def joint_signatures(path, sources):
    """Extract the training clip from the known physical angle on the raw four-mic capture."""
    import re
    import wave
    from scipy.signal import resample_poly
    from joint_localization import FS, JointSpatialFrontEnd, angle_distance

    match = re.search(r'@(\d{1,3})$', path.stem)
    if match is None or int(match[1]) >= 360:
        raise ValueError(f"四麦校准文件名须注明录音角度，例如 bearing@187.wav：{path}")
    angle = int(match[1])
    front = JointSpatialFrontEnd()
    rows = []
    with wave.open(str(path), 'rb') as reader:
        if (reader.getnchannels(),reader.getsampwidth(),reader.getframerate()) != (4, 2, FS):
            raise ValueError(f"需要 48 kHz、PCM16、四通道校准录音：{path}")
        while reader.tell()+2*FS <= reader.getnframes():
            audio = np.frombuffer(reader.readframes(2*FS), '<i2').reshape(-1,4).astype(np.float32)/32768
            if len(audio) != 2*FS:
                raise ValueError(f"校准文件数据不完整：{path}")
            candidates = front.separate_evidence(audio, sources)
            closest = min(candidates, key=lambda row: angle_distance(angle,row[0]),default=None)
            if closest is None or angle_distance(angle,closest[0])>20:
                continue
            try:
                rows.extend(signatures((resample_poly(closest[2],1,3),16000)))
            except ValueError:
                continue
    if not rows:
        raise ValueError(f"校准录音中没有定位到标注的 {angle}° 声源：{path}")
    return np.asarray(rows)


def labeled_samples(root, minimum, seen, *, joint_sources=None):
    samples = {}
    for folder in sorted(root.iterdir()):
        if not folder.is_dir():
            continue
        paths = sorted(file for file in folder.iterdir() if file.is_file() and file.suffix.lower() == ".wav")
        if len(paths) < minimum:
            raise ValueError(f"{folder.name} 至少需要 {minimum} 份独立标注的 WAV")
        clips = []
        for path in paths:
            digest = sha256(path.read_bytes()).digest()
            if digest in seen:
                raise ValueError(f"训练或验证录音重复：{path}")
            seen.add(digest)
            clips.append(joint_signatures(path,joint_sources) if joint_sources else signatures(path))
        samples[folder.name] = clips
    return samples


def build_profile(train, validation, output, sources, separation=None):
    seen = set()
    joint_sources = sources if separation == 'joint' else None
    fit = labeled_samples(train, 3, seen, joint_sources=joint_sources)
    holdout = labeled_samples(validation, 2, seen, joint_sources=joint_sources)
    labels = sorted(fit)
    if set(labels) != set(holdout) or "normal" not in fit or len(labels) < 2:
        raise ValueError("训练和验证须有同样的类别，包含 normal 和至少一种已确认故障")
    clip_centers = {label: np.array([np.median(clip, axis=0) for clip in clips])
                    for label, clips in fit.items()}
    reference = np.concatenate(list(clip_centers.values()))
    center = np.median(reference, axis=0)
    scale = np.maximum(np.percentile(reference, 75, axis=0) - np.percentile(reference, 25, axis=0), 3)
    prototypes = np.stack([(np.median(clip_centers[label], axis=0) - center) / scale for label in labels])
    radii = []
    for label, prototype in zip(labels, prototypes):
        samples = (np.concatenate(fit[label]) - center) / scale
        radii.append(max(0.05, float(np.quantile(np.mean((samples - prototype)**2, axis=1), .95)) * 2))
    data = dict(schema=SCHEMA, sources=sources, labels=labels, center=center.tolist(),
                scale=scale.tolist(), prototypes=prototypes.tolist(), radii=radii)
    if separation is not None:
        data["separation"] = separation
    profile = Profile(data)
    counts = {}
    for label, clips in holdout.items():
        passed = 0
        for clip in clips:
            decisions = [profile.predict(features) for features in clip]
            hits = Counter(value["label"] for value in decisions if value is not None)
            if hits[label] > len(clip)/2 and sum(hits.values()) == hits[label]:
                passed += 1
        counts[label] = {"files": len(clips), "passed": passed}
    if any(value["passed"] != value["files"] for value in counts.values()):
        raise ValueError(f"现场校准未通过留出验证，未生成校准文件：{counts}")
    data["validation"] = counts
    output.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(output, data)
    return {"output": str(output), "sources": sources, "validation": counts}


class Confirmation:
    """Require independent, contiguous judgments tied to one native track."""

    def __init__(self, profile):
        self.profile = profile
        self.history = OrderedDict()

    def evaluate(self, request, audio):
        key = (request["session_id"], request["source_id"])
        expected_input = {"directional": "directional_beam",
                          "hybrid": "hybrid_enhanced_source", "joint": "raw_four_joint"}.get(self.profile.separation, "enhanced_source")
        if request.get("model_input", "enhanced_source") != expected_input:
            self.history.pop(key, None)
            return None, {"state": "site_reference_input_mismatch"}
        identities = request.get("native_source_ids", ())
        if self.profile.sources == 1 and request.get("localization_method") == "multi_pair_gcc_phat":
            identities = (request["source_id"],)
        rate = request.get("capture_sample_rate", 48000)
        start, end = request["start_sample"], request["end_sample"]
        if (not request["direction_valid"] or len(identities) != 1 or request["active_fraction"] < .8
                or request.get("clipping_fraction", 0) > .01 or end - start != 2 * rate):
            self.history.pop(key, None)
            return None, {"state": "audio_or_direction_unconfirmed"}
        try:
            candidate = self.profile.predict(np.median(signatures(audio), axis=0))
        except ValueError:
            candidate = None
        if candidate is None:
            self.history.pop(key, None)
            return None, {"state": "outside_site_reference"}

        angle = request["direction_deg"]
        previous = self.history.get(key)
        if previous and start <= previous["last_start"]:
            return None, {"state": "out_of_order"}
        if (previous is None or previous["label"] != candidate["label"] or previous["id"] != identities[0]
                or start > previous["end"] + rate//4
                or abs((angle - previous["angle"] + 180) % 360 - 180) > 15):
            previous = dict(label=candidate["label"], id=identities[0], angle=angle, end=start, count=0)
        if start >= previous["end"]:
            previous["count"] = min(REQUIRED_WINDOWS, previous["count"] + 1)
            previous["end"] = end
        previous["last_start"] = start
        self.history[key] = previous
        self.history.move_to_end(key)
        if len(self.history) > 64:
            self.history.popitem(last=False)
        state = {"state": "confirmed" if previous["count"] >= REQUIRED_WINDOWS else "collecting_evidence",
                 "label": candidate["label"], "nonoverlapping_windows": previous["count"]}
        return candidate if state["state"] == "confirmed" else None, state
