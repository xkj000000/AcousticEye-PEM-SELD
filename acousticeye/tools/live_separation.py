"""Refine an on-time geometric beam using a direction-matched background fit."""
from collections import deque
from dataclasses import replace

import numpy as np

from directional_suppression import DirectionalSuppression
from learned_engine import FS, HOP, LearnedEngine
from ssspy_backend import steering


class LiveSeparation:
    def __init__(self, folder, positions, start_index, config, offline=False, storage=None):
        self.config = config
        self.fft_size = config.fft_size
        self.positions = positions
        self.freq = np.fft.rfftfreq(self.fft_size, 1 / FS)
        self.window = np.sqrt(.5 - .5 * np.cos(2 * np.pi * np.arange(self.fft_size) / self.fft_size))
        self.synthesis = self.window / (self.fft_size / (2 * HOP))
        self.history = np.zeros((self.fft_size - HOP, 4))
        step = self.fft_size // (4 * HOP)
        # WPE was fitted with a quarter-window hop. The live STFT uses the
        # device hop, so select past frames at the original tap spacing.
        self.tap_offsets = (config.wpe_delay + np.arange(config.wpe_taps)) * step + 1
        self.spectra = deque(maxlen=int(self.tap_offsets[-1]))
        self.delayed = (np.empty((len(self.freq), config.wpe_taps * 4), complex)
                        if config.dereverb_enabled else None)
        self.model_snapshot = None
        self.prediction_coefficients = None
        self.filter_norm = None
        self.target_band = (self.freq >= 400) & (self.freq <= 4000)
        self.minimum_safe_bins = .5 * np.count_nonzero(self.target_band)
        self.suppression = (DirectionalSuppression(self.freq, positions, FS, HOP, config.spatial_gate_config())
                            if config.direction_gate_enabled else None)
        self.error = None
        worker_config = replace(config, use_odas_localization=config.srp_guidance_enabled)
        self.learner = LearnedEngine(folder, start_index=start_index, offline=offline,
                                     config=worker_config, storage=storage, models_only=True)

    def submit(self, samples, index, valid):
        if self.error:
            return
        try:
            self.learner.process(samples, index, valid)
        except RuntimeError as error:
            # Preserve capture and the geometric beam even if training stalls.
            self.error = str(error)
            self.learner.stop.set()

    def transform(self, samples, valid):
        block = np.concatenate((self.history, samples))
        self.history = block[HOP:].copy()
        spectrum = np.fft.rfft(block * self.window[:, None], axis=0)
        if self.config.dereverb_enabled:
            if valid:
                self.spectra.append(spectrum)
            else:
                self.spectra.clear()
        return spectrum

    def refine(self, beam, spectrum, geometric, tracks, index, valid):
        snapshot = self.learner.live_model
        active = {}
        max_age = (self.config.window_seconds + 4 * self.config.update_seconds) * FS
        if (not valid or not 1 <= len(tracks) <= 2 or snapshot is None or self.error or self.learner.error
                or index - snapshot[0]['window_end'] > max_age):
            return beam, active
        model, filters, predictor = snapshot
        if snapshot is not self.model_snapshot:
            self.model_snapshot = snapshot
            self.filter_norm = np.linalg.norm(filters, axis=2)
            self.prediction_coefficients = (np.ascontiguousarray(predictor.conj().transpose(0, 2, 1))
                                            if predictor is not None else None)
        directions, confidence = np.asarray(model['directions']).T
        if abs((directions[0] - directions[1] + 180) % 360 - 180) < 30:
            return beam, active
        measured = [track.get('measured_angle', track['angle']) for track in tracks]
        distances = abs((np.asarray(measured)[:, None] - directions + 180) % 360 - 180)
        best = np.argmin(distances, axis=1)
        eligible = [i for i, k in enumerate(best) if confidence[k] >= .3 and distances[i, k] <= 15
                    and index - tracks[i]['last_seen'] <= .10 * FS
                    and (distances[:, k] <= 15).sum() == 1]
        if not eligible:
            return beam, active

        processed = spectrum
        if predictor is not None:
            if len(self.spectra) < self.spectra.maxlen:
                return beam, active
            past = np.concatenate([self.spectra[-offset] for offset in self.tap_offsets], axis=1, out=self.delayed)
            predicted = np.einsum('fij,fj->fi', self.prediction_coefficients, past)
            limit = np.maximum(1.5 * np.linalg.norm(spectrum, axis=1), 1e-12)
            processed = spectrum - predicted / np.maximum(1, np.linalg.norm(predicted, axis=1) / limit)[:, None]

        field = steering(self.freq, self.positions, [track['angle'] for track in tracks])
        updated = beam.copy()
        for i in eligible:
            row = filters[:, best[i], :]
            response = np.sum(row * field[:, :, i], axis=1)
            target = np.sum(geometric[:, :, i].conj() * field[:, :, i], axis=1)
            magnitude = abs(response)
            safe = (magnitude >= .35) & (self.filter_norm[:, best[i]] <= 3 * magnitude)
            if np.count_nonzero(safe & self.target_band) < self.minimum_safe_bins:
                continue
            output = np.sum(row[safe] * processed[safe], axis=1) * target[safe] / response[safe]
            track = tracks[i]
            if track.get('refinement_generation') == model['generation']:
                mix = min(1., track['refinement_mix'] + HOP / (.10 * FS))
            else:
                mix = HOP / (.10 * FS)
            track.update(refinement_generation=model['generation'], refinement_mix=mix)
            updated[safe, i] += mix * (output - updated[safe, i])
            active[i] = model['generation']
        return updated, active

    def suppress(self, spectrum, separated, keys, tracks, index, valid):
        if self.suppression is None:
            return separated
        fresh = [i for i, track in enumerate(tracks) if index - track['last_seen'] <= .15 * FS] if valid else []
        if len(fresh) < 2:
            self.suppression.reset()
            return separated
        if len(fresh) == len(tracks):
            return self.suppression.apply(spectrum, separated, tuple(keys), [track['angle'] for track in tracks])
        output = separated.copy()
        output[:, fresh] = self.suppression.apply(
            spectrum, separated[:, fresh], tuple(keys[i] for i in fresh), [tracks[i]['angle'] for i in fresh])
        return output

    def close(self):
        self.learner.close()
