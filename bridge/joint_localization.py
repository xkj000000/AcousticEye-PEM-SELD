"""Localize sound from the original, synchronized four microphone channels."""
from collections import defaultdict

import numpy as np
from scipy.signal import istft, stft

from localization_evidence import POSITIONS

FS = 48000
INPUT = "raw_four_joint"
FFT = 1024
HOP = 256
ANGLES = np.arange(0, 360, 4)
BAND = (450, 3500)
MIN_DIRECTION_SPACING = 40
SAME_CLASS_MARGIN = 0.10


def angle_distance(a, b):
    return abs((a - b + 180) % 360 - 180)


class JointSpatialFrontEnd:
    def __init__(self):
        radians = np.deg2rad(ANGLES)
        unit = np.column_stack((np.cos(radians), np.sin(radians)))
        delays = -(unit @ POSITIONS.T) / 343
        frequencies = np.fft.rfftfreq(FFT, 1 / FS)
        self.loading = .003 + .12*np.exp(-(frequencies/115)**2)
        self.reliable = np.flatnonzero((frequencies >= BAND[0]) & (frequencies <= BAND[1]))
        self.steering = np.exp(2j * np.pi * frequencies[:, None, None] * delays[None, :, :]).astype(np.complex64)
        self.extend = np.clip(np.arange(len(frequencies)) - self.reliable[0], 0, len(self.reliable) - 1)

    def separate_evidence(self, audio, max_sources, *, include_residual=False):
        """Attribute time-frequency cells before scoring the fault class."""
        if audio.ndim != 2 or audio.shape[1] != 4 or len(audio) < FFT or not np.isfinite(audio).all():
            raise ValueError("Joint localization requires synchronized four-channel audio")
        if np.sqrt(np.mean(audio ** 2)) < 1e-4:
            return []
        _, _, spectrum = stft(audio.astype(np.float32), fs=FS, nperseg=FFT, noverlap=FFT-HOP, axis=0)
        spectrum = spectrum.transpose(0, 2, 1)  # frequency, time, microphone
        spatial = spectrum[self.reliable]
        magnitude = np.abs(spatial)
        phase = spatial / np.maximum(magnitude, 1e-9)
        scan = np.abs(np.einsum("ftm,fam->fta", phase, self.steering[self.reliable], optimize=True)) ** 2 / 16
        power = np.mean(magnitude ** 2, axis=2)
        coherence = scan.max(axis=2)
        usable = (power >= power.max() * 1e-4) & (coherence >= .70)
        weighted = np.where(usable, np.sqrt(np.sqrt(power)) * (coherence-.65), 0)
        if not weighted.any():
            return []
        # Covariance separates two persistent arrivals even when their per-cell
        # phase is pulled toward the stronger source. PHAT still weights the mask.
        steering = self.steering[self.reliable]
        covariance = np.einsum("ftm,ftn->fmn", spatial, spatial.conj(), optimize=True) / spatial.shape[1]
        loading = np.maximum(covariance.trace(axis1=1, axis2=2).real * .002, 1e-10)
        inverse = np.linalg.inv(covariance + loading[:, None, None] * np.eye(4))
        response = np.einsum("fam,fmn,fan->fa", steering, inverse, steering.conj(), optimize=True).real
        power_map = 1 / np.maximum(response, 1e-10)
        frequency_weights = np.sqrt(np.sqrt(power.mean(axis=1)))
        smoothed = np.average(power_map / power_map.max(axis=1, keepdims=True), axis=0, weights=frequency_weights)
        peaks = np.flatnonzero((smoothed >= np.roll(smoothed, 1)) & (smoothed >= np.roll(smoothed, -1)))
        candidates = []
        for index in sorted(peaks, key=lambda i: smoothed[i], reverse=True):
            if smoothed[index] <= max(1e-10, smoothed.max() * .09):
                break
            if all(angle_distance(ANGLES[index], ANGLES[old]) >= MIN_DIRECTION_SPACING for old in candidates):
                candidates.append(index)
                if max_sources and max_sources>0 and len(candidates) >= max_sources:
                    break
        if not candidates:
            return []

        selected = scan[:, :, candidates]
        best = selected.max(axis=2, keepdims=True)
        masks = np.exp(24 * (selected-best))
        masks /= masks.sum(axis=2, keepdims=True)
        masks *= np.clip((best-.55)/.34, 0, 1) * np.where(usable[:, :, None], 1., .18)
        transfer = self.steering[:, candidates, :].conj().transpose(0,2,1)
        adjoint = transfer.conj().transpose(0,2,1)
        inverse = np.linalg.solve(adjoint @ transfer + self.loading[:, None, None]*np.eye(len(candidates)), adjoint)
        components = np.einsum("fcm,ftm->ftc", inverse, spectrum, optimize=True)
        total = max(float(weighted.sum()), 1e-12)
        signals = []
        for slot, index in enumerate(candidates):
            ownership = float((weighted * masks[:, :, slot]).sum()/total)
            if ownership < .045:
                continue
            weight = .96 + .04*masks[self.extend, :, slot]
            _, y = istft(components[:, :, slot] * weight, fs=FS, nperseg=FFT, noverlap=FFT-HOP)
            row = (int(ANGLES[index]), ownership, y[:len(audio)].astype(np.float32))
            if include_residual:
                # Reconstruct microphone 0 with this spatial component removed.
                # A fault score drop provides evidence beyond leakage in the beam alone.
                cancelled = spectrum[:, :, 0] - transfer[:, 0, slot, None] * components[:, :, slot]
                _, residual = istft(cancelled, fs=FS, nperseg=FFT, noverlap=FFT-HOP)
                row += (residual[:len(audio)].astype(np.float32),)
            signals.append(row)
        return signals


def resolve_shared_faults(events):
    """One class in one window needs distinct evidence before it can light multiple directions."""
    by_label = defaultdict(list)
    for row in events:
        for label in row["fault_labels"]:
            by_label[label].append(row)
    for row in events:
        row["located_labels"] = list(row["fault_labels"])
    for label, competing in by_label.items():
        if len(competing) == 1:
            continue
        scores = lambda row: row["fault_scores"][label]
        competing.sort(key=scores, reverse=True)
        dominant = scores(competing[0])-scores(competing[1]) >= SAME_CLASS_MARGIN
        for row in competing[int(dominant):]:
            row["located_labels"].remove(label)
    for row in events:
        row["location_valid"] = len(row["located_labels"]) == len(row["fault_labels"])
