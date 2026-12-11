"""Online multi-source direction scanning, tracking, beamforming and recording.

Run: python tools/record_sources.py --port COM9
Offline: python tools/record_sources.py --input four_mics.wav
Channel order: right, left, front, rear; angles: right=0, front=90.
Requires numpy and pyserial (serial is only needed for device input).
"""
import argparse
from datetime import datetime
import json
import re
from pathlib import Path
import struct
import wave
import time
import sys
from collections import deque

import numpy as np

from record_wav import (StreamParser, TYPE_RAW, TYPE_START, TYPE_END, TYPE_LOG, TYPE_DIRECTION,
                        TYPE_PCM, find_usb_jtag_port, list_ports_cmd, serial)
from fault_pipeline import FaultPipeline, PipelineConfig, BoardLink, atomic_json
from wifi_transport import SocketDevice, load_wifi_config
from event_recording import EventConfig, EventRecorder
from storage_manager import StorageConfig, StorageManager, RawAudioRing
from robust_directional import DirectionalConfig, RobustDirectionalFilter, TrackedDirectionBeamformer

FS, HOP, NFFT = 48000, 256, 512
POSITIONS = np.array([[.025, 0], [-.025, 0], [0, .025], [0, -.025]])


def angle_distance(a, b):
    return abs((a - b + 180) % 360 - 180)


def dbfs(x):
    x = x - np.mean(x, axis=0)
    return float(20 * np.log10(max(float(np.sqrt(np.mean(x * x))), 1e-8)))


def pcm(x):
    return np.round(np.clip(x, -1, 32767 / 32768) * 32768).astype('<i2').tobytes()


class SourceActivity:
    """Reject correlated leakage before marking a separated output active."""
    def __init__(self, frequency_band, threshold_db):
        self.band = frequency_band
        self.threshold_db = threshold_db
        self.keys = ()
        self.covariance = None
        self.states = {}

    def update(self, spectrum, keys, outputs, enabled=True):
        if not enabled or not keys:
            self.covariance = None
            self.states.clear()
            for _, _, info in outputs:
                info.update(active=False, independent_dbfs=-160.0,
                            sound_evidence=False, independent_fraction=0.0)
            return
        if tuple(keys) != self.keys or self.covariance is None:
            self.keys = tuple(keys)
            self.covariance = None
            self.states = {key: self.states.get(key, dict(active=False, on=0, off=0)) for key in keys}
        selected = spectrum[self.band]
        instant = selected[:, :, None] * selected[:, None, :].conj()
        alpha = np.exp(-HOP / (FS * .04))
        self.covariance = (instant if self.covariance is None else
                           alpha*self.covariance + (1-alpha)*instant)
        powers = np.maximum(self.covariance.diagonal(axis1=1, axis2=2).real, 1e-20)
        order = np.argsort(-powers.mean(axis=0))
        independent = powers.copy()
        # A silent output can contain a loud copy of another talker. Its
        # conditional covariance removes the component explained by louder
        # outputs, rather than treating that copy as an independent source.
        for rank, col in enumerate(order):
            stronger = order[:rank]
            if not len(stronger):
                continue
            cov = self.covariance[:, stronger[:, None], stronger[None, :]]
            loading = np.maximum(powers[:, stronger].mean(axis=1)*.001, 1e-20)
            cov = cov + loading[:, None, None]*np.eye(len(stronger))
            cross = self.covariance[:, stronger, col]
            explained = np.einsum('fi,fi->f', cross.conj(), np.linalg.solve(cov, cross[..., None])[..., 0]).real
            independent[:, col] = np.maximum(powers[:, col]-explained, 0)
        total = powers.mean(axis=0)
        novelty = independent.mean(axis=0)
        positions = {key: i for i, key in enumerate(keys)}
        loudest_db = max((info['output_dbfs'] for _, _, info in outputs), default=-160)
        for key, _, info in outputs:
            col = positions[key]
            fraction = float(np.clip(novelty[col]/total[col], 1e-12, 1))
            independent_db = info['output_dbfs'] + 10*np.log10(fraction)
            evidence = (independent_db >= self.threshold_db and fraction >= .25
                        and independent_db >= loudest_db-20
                        and novelty[col] >= .01*max(total))
            state = self.states[key]
            state['on'] = state['on']+HOP if evidence else 0
            state['off'] = 0 if evidence else state['off']+HOP
            if state['on'] >= .06*FS:
                state['active'] = True
            elif state['off'] >= .2*FS:
                state['active'] = False
            info.update(active=bool(state['active']), independent_dbfs=round(float(independent_db), 2),
                        sound_evidence=bool(evidence), independent_fraction=round(fraction, 6))


class SourceEngine:
    """Six-pair spatial covariance fit, tracking, joint spatial separation.

    A detection score is a spatial peak statistic, not a probability. Fixed
    geometry assumes coplanar far-field sources and synchronized calibrated mics.
    """
    def __init__(self, max_sources=3, min_separation=45, activity_db=-50,
                 peak_ratio=1.2, hold_seconds=2.0, directions=None,
                 transient_peak_dbfs=-30.0, transient_crest_db=12.0, directional_config=None,
                 evidence_hold_seconds=4.0, refinement=None, start_index=0):
        self.refinement = refinement
        self.start_index = start_index
        self.max_sources = max_sources
        self.min_separation = min_separation
        self.activity_db = activity_db
        self.peak_ratio = peak_ratio
        self.hold_samples = int(hold_seconds * FS)
        self.evidence_hold_samples = max(self.hold_samples, int(evidence_hold_seconds * FS))
        self.transient_peak_dbfs = transient_peak_dbfs
        self.transient_crest_db = transient_crest_db
        self.angles = np.arange(0, 360, 5, dtype=float)
        unit = np.column_stack((np.cos(np.deg2rad(self.angles)),
                                np.sin(np.deg2rad(self.angles))))
        # Arrival t_m = -dot(position_m, direction)/c. Advance each mic by t_m.
        self.delays = -unit @ POSITIONS.T / 343
        self.freq = np.fft.rfftfreq(NFFT, 1 / FS)
        self.band = (self.freq >= 400) & (self.freq <= 4000)
        self.activity = SourceActivity(self.band, self.activity_db)
        self.pairs = [(a, b) for a in range(4) for b in range(a + 1, 4)]
        self.scan_phases = np.array([
            np.exp(2j * np.pi * self.freq[self.band][None, :] *
                   (self.delays[:, a] - self.delays[:, b])[:, None])
            for a, b in self.pairs])
        dictionary = self.scan_phases.transpose(1, 0, 2).reshape(len(self.angles), -1).conj()
        self.dictionary = dictionary
        self.gram = np.real(dictionary.conj() @ dictionary.T) / dictionary.shape[1]
        self.multi_locator = None
        self.localization_method = 'multi_pair_gcc_phat'
        self.confirmation_hits = 3
        self.rendered_keys = () if refinement and max_sources == 3 else None
        if refinement and max_sources > 2:
            self.localization_method = 'multi_direction_spatial'
            self.confirmation_hits = 9
            from multi_direction_locator import MultiDirectionLocator
            self.multi_locator = MultiDirectionLocator(
                self.gram, np.ascontiguousarray(dictionary.conj()), self.angles,
                min_separation, max_sources, HOP / FS, self.freq, POSITIONS)
        # Keep the joint full-circle search coarse, then refine only nearby
        # candidates at one-degree intervals so live processing stays fast.
        fine_angles = np.deg2rad(np.arange(360))
        fine_delays = -np.column_stack((np.cos(fine_angles), np.sin(fine_angles))) @ POSITIONS.T / 343
        self.fine_dictionary = np.array([
            np.exp(-2j*np.pi*self.freq[self.band][None, :]*
                   (fine_delays[:, a]-fine_delays[:, b])[:, None])
            for a, b in self.pairs]).transpose(1, 0, 2).reshape(360, -1)
        self.covariance = None
        self.power = None
        self.window = .5 - .5 * np.cos(2 * np.pi * np.arange(NFFT) / NFFT)
        config=DirectionalConfig(**directional_config) if directional_config is not None else None
        self.wiener_enabled=config.wiener_enabled if config else True
        self.reference_channel = None
        self.adaptive=(RobustDirectionalFilter(POSITIONS,config)
                       if config and config.mode=='constrained' else None)
        self.audio_fft=config.fft_size if self.adaptive else NFFT
        self.audio_latency_samples=self.audio_fft-HOP
        self.audio_window=self.adaptive.window if self.adaptive else self.window
        self.audio_synthesis=self.adaptive.synthesis if self.adaptive else np.ones(NFFT)
        self.audio_freq=self.adaptive.freq if self.adaptive else self.freq
        if self.refinement:
            self.audio_fft=self.refinement.fft_size
            self.audio_latency_samples=self.audio_fft-HOP
            self.audio_window=self.refinement.window
            self.audio_synthesis=self.refinement.synthesis
            self.audio_freq=self.refinement.freq
        if self.adaptive or self.refinement:
            self.activity=SourceActivity((self.audio_freq>=400)&(self.audio_freq<=4000),self.activity_db)
        self.history = np.zeros((HOP, 4))
        self.spatial = None
        self.tracks = {}
        self.next_id = 1
        self.noise = np.full(NFFT // 2 + 1, 1e-8)
        self.fixed_directions = directions
        if directions:
            for angle in directions:
                self.tracks[self.next_id] = dict(
                    angle=float(angle) % 360, hits=self.confirmation_hits, tail=np.zeros(self.audio_latency_samples),
                    gain=np.ones(len(self.audio_freq)), last_seen=0, score=1.0)
                self.next_id += 1

    def separation_weights(self, angles):
        """Regularized spatial inverse: pass each target, suppress other tracks.

        A contains microphone transfer vectors. W = A (A^H A + lambda I)^-1
        gives W^H A approximately I. Diagonal loading bounds amplification at
        low frequencies where this small array cannot distinguish directions.
        """
        rad = np.deg2rad(angles)
        delay = -POSITIONS @ np.stack((np.cos(rad), np.sin(rad))) / 343
        steering = np.exp(-2j * np.pi * self.audio_freq[:, None, None] * delay[None, :, :])
        adjoint = steering.conj().transpose(0, 2, 1)
        if len(angles) > len(POSITIONS):
            gram = steering @ adjoint
            weights = np.linalg.solve(gram + .02 * np.eye(len(POSITIONS)), steering)
        else:
            gram = adjoint @ steering
            eye = np.broadcast_to(np.eye(len(angles)), gram.shape)
            weights = steering @ np.linalg.solve(gram + .02 * eye, eye)
        norm = np.linalg.norm(weights, axis=1, keepdims=True)
        weights /= np.maximum(1.0, norm / 2.5)
        if self.reference_channel is not None:
            # Align the beam to the reference microphone and keep it dominant in the mix.
            reference = self.reference_channel
            weights *= .25 * steering[:, reference:reference + 1, :].conj()
            weights[:, reference, :] += .75
        return weights

    def detect(self, spectrum, level):
        if level < self.activity_db:
            self.spatial = None
            self.covariance = None
            self.power = None
            if self.multi_locator:
                self.multi_locator.reset()
            return []
        cross = np.array([spectrum[self.band, a] * spectrum[self.band, b].conj()
                          for a, b in self.pairs])
        power = np.mean(abs(spectrum[self.band])**2, axis=1)
        memory = self.multi_locator.memory if self.multi_locator else .95
        if self.covariance is None:
            initial_weight = 1-memory if self.multi_locator else 1
            self.covariance = initial_weight*cross
            self.power = initial_weight*power
        else:
            self.covariance = memory*self.covariance + (1-memory)*cross
            self.power = memory*self.power + (1-memory)*power
        target = (self.covariance / np.maximum(self.power, 1e-12)).ravel()
        if self.fixed_directions:
            seeds = [(float(a), 1/len(self.fixed_directions)) for a in self.fixed_directions]
            return self.gcc_phat_refine(seeds, target)
        if self.multi_locator:
            return self.multi_locator.estimate(target, spectrum, self.refine_directions)
        scores = np.real(self.dictionary.conj() @ target) / len(target)
        energy = float(np.mean(abs(target)**2))
        best = int(np.argmax(scores))
        if scores[best] < .1 or energy < .02:
            return []
        chosen, weights, explained = [best], np.array([scores[best]]), scores[best]**2
        # Jointly fit TWO directions: picking separate SRP peaks can produce a
        # false middle direction when two speakers overlap on this small array.
        if self.max_sources >= 2:
            g = self.gram
            denominator = np.maximum(1-g*g, 1e-9)
            w1 = (scores[:, None]-g*scores[None, :])/denominator
            w2 = (scores[None, :]-g*scores[:, None])/denominator
            separation = abs((self.angles[:, None]-self.angles[None, :]+180) % 360-180)
            valid = ((separation >= self.min_separation) & (w1 > .12) & (w2 > .12)
                     & (np.minimum(w1, w2) >= (self.peak_ratio-1)*np.maximum(w1, w2)))
            fit = np.where(valid, w1*scores[:, None]+w2*scores[None, :], -np.inf)
            a, b = np.unravel_index(np.argmax(fit), fit.shape)
            if fit[a, b]-explained > .08*energy:
                chosen, weights, explained = [int(a), int(b)], np.array([w1[a, b], w2[a, b]]), fit[a, b]
        # Additional sources require a substantial independent covariance residual.
        while len(chosen) < self.max_sources:
            candidate = None
            for i in range(len(self.angles)):
                if any(angle_distance(self.angles[i], self.angles[j]) < self.min_separation for j in chosen):
                    continue
                indices = chosen + [i]
                values = np.linalg.lstsq(self.gram[np.ix_(indices, indices)], scores[indices], rcond=None)[0]
                if np.min(values) < .15:
                    continue
                fit = float(values @ scores[indices])
                if fit-explained > .12*energy and (candidate is None or fit > candidate[2]):
                    candidate = indices, values, fit
            if candidate is None:
                break
            chosen, weights, explained = candidate
        return self.gcc_phat_refine(self.refine_directions(chosen, target), target)

    def gcc_phat_refine(self, seeds, target):
        """Joint covariance fit separates overlapping candidates; each final
        direction is measured with GCC-PHAT on its six-pair residual spectrum.
        Steering-delay scoring is equivalent to evaluating the inverse-FFT GCC
        correlation at the candidate time differences of arrival.
        """
        angles = np.array([round(a) % 360 for a, _ in seeds], dtype=int)
        dictionary = self.fine_dictionary[angles]
        gram = np.real(dictionary.conj() @ dictionary.T)/len(target)
        scores = np.real(dictionary.conj() @ target)/len(target)
        weights = np.maximum(np.linalg.solve(gram+1e-5*np.eye(len(angles)), scores), 0)
        result = []
        for source, (seed, _) in enumerate(seeds):
            if weights[source] < .03:
                result.append((float(seed), float(weights[source])))
                continue
            residual = target.copy()
            for other in range(len(angles)):
                if other != source:
                    residual -= weights[other]*dictionary[other]
            pairs = residual.reshape(len(self.pairs), -1)
            phat = pairs / np.maximum(abs(pairs), 1e-12)
            candidates = (angles[source]+np.arange(-5, 6)) % 360
            gcc_scores = np.real(self.fine_dictionary[candidates].conj() @ phat.ravel())/len(target)
            result.append((float(candidates[int(np.argmax(gcc_scores))]), float(weights[source])))
        return result

    def refine_directions(self, chosen, target):
        centers = [int(self.angles[i]) for i in chosen]
        angles = np.array(sorted({(a+d) % 360 for a in centers for d in range(-5, 6)}))
        dictionary = self.fine_dictionary[angles]
        scores = np.real(dictionary.conj() @ target) / len(target)
        gram = np.real(dictionary.conj() @ dictionary.T) / len(target)
        picked = np.array([int(np.flatnonzero(angles == a)[0]) for a in centers])
        for _ in range(2):
            for source, center in enumerate(centers):
                candidates = np.flatnonzero(abs((angles-center+180) % 360-180) <= 5)
                trials = np.tile(picked, (len(candidates), 1))
                trials[:, source] = candidates
                trial_scores = scores[trials]
                matrices = gram[trials[:, :, None], trials[:, None, :]]
                values = np.linalg.solve(matrices + 1e-7*np.eye(len(picked)), trial_scores[..., None])[..., 0]
                valid = np.min(values, axis=1) > 0
                for other in range(len(picked)):
                    if other != source:
                        valid &= abs((angles[trials[:, source]]-angles[trials[:, other]]+180) % 360-180) >= self.min_separation
                fit = np.where(valid, np.sum(values*trial_scores, axis=1), -np.inf)
                if np.any(valid):
                    picked = trials[int(np.argmax(fit))]
        weights = np.linalg.solve(gram[np.ix_(picked, picked)] + 1e-7*np.eye(len(picked)), scores[picked])
        return [(float(angles[i]), float(w)) for i, w in zip(picked, weights)]

    def process(self, samples, index, detect=True, capture=True):
        if self.adaptive and self.adaptive.error:
            raise RuntimeError('方向约束滤波失败: '+self.adaptive.error)
        block = np.concatenate((self.history, samples))
        self.history = samples.copy()
        spectrum = np.fft.rfft(block * self.window[:, None], axis=0)
        level = dbfs(samples)
        peak = float(np.max(abs(samples)))
        input_transient = (20*np.log10(max(peak,1e-8)) >= self.transient_peak_dbfs and
                           20*np.log10(max(peak,1e-8)/max(10**(level/20),1e-8)) >= self.transient_crest_db)
        if not detect and self.multi_locator:
            self.multi_locator.reset()
            self.covariance = self.power = None
        peaks = self.detect(spectrum, max(level,self.activity_db) if input_transient else level) if detect else []
        # Expire old tracks before matching so they cannot block new sources.
        if not self.fixed_directions:
            for key in list(self.tracks):
                track = self.tracks[key]
                direction_age = index-track['last_seen']
                # A missed direction peak is not proof that the sound stopped.
                # Recent independent audio may bridge a bounded localization
                # dropout; the activity detector still controls the display.
                evidence_recent = index-track.get('last_evidence', -FS*100) <= int(.2*FS)
                limit = self.evidence_hold_samples if evidence_recent else self.hold_samples
                if self.multi_locator:
                    limit = min(limit, int((.6 if evidence_recent else .32) * FS))
                elif self.refinement and peaks and all(angle_distance(a,track['angle']) >= 60 for a,_ in peaks):
                    limit = min(limit, int(.15 * FS))
                if direction_age > limit:
                    del self.tracks[key]
        # A track requires repeated detections before a file is opened.
        remaining = set(self.tracks)
        for angle, score in peaks:
            compatible = [k for k in remaining
                          if angle_distance(angle, self.tracks[k]['angle']) < 30]
            if not compatible:
                # Accommodate a moving or initially biased weak source only
                # when its association is unambiguous relative to other tracks.
                compatible = [k for k in remaining
                    if angle_distance(angle,self.tracks[k]['angle']) < 60
                    and all(angle_distance(angle,self.tracks[k]['angle'])+15 <=
                            angle_distance(angle,other['angle'])
                            for other_key,other in self.tracks.items() if other_key != k)]
            if compatible:
                key = min(compatible, key=lambda k: angle_distance(angle, self.tracks[k]['angle']))
                remaining.remove(key)
                track = self.tracks[key]
                track['angle'] = (track['angle'] + .2 * ((angle-track['angle']+180) % 360-180)) % 360
                track['hits'] += 1
            elif not self.fixed_directions and len(self.tracks) < self.max_sources:
                key = self.next_id
                self.next_id += 1
                track = dict(angle=angle, hits=1, tail=np.zeros(self.audio_latency_samples),
                             gain=np.ones(len(self.audio_freq)))
                self.tracks[key] = track
            else:
                continue
            track.update(last_seen=index, score=score, measured_angle=angle)
            if input_transient and score >= .15:
                # A localized impulse need not survive three detection frames.
                track['hits'] = max(track['hits'], self.confirmation_hits)
                track['transient_sample'] = index
                track.setdefault('transients',deque()).append(index)
        if self.wiener_enabled and not input_transient and level < self.activity_db and dbfs(block) < self.activity_db:
            self.noise = .95 * self.noise + .05 * np.mean(abs(spectrum)**2, axis=1)
        confirmed = [key for key, track in self.tracks.items() if track['hits'] >= self.confirmation_hits]
        if self.rendered_keys is not None:
            if detect:
                if len(confirmed) == 3 and len(peaks) < 3:
                    # A held direction can absorb bleed from two current sources.
                    held = min(confirmed, key=lambda key:(self.tracks[key]['last_seen'], self.tracks[key]['hits']))
                    confirmed.remove(held)
                self.rendered_keys = tuple(confirmed)
            else:
                confirmed = [key for key in confirmed if key in self.rendered_keys]
        ready=False
        if self.refinement:
            audio_spectrum=self.refinement.transform(samples, detect)
            weights=self.separation_weights([self.tracks[key]['angle'] for key in confirmed]) if confirmed else None
            if capture:
                self.refinement.submit(samples, index, detect and len(confirmed) <= 2)
        elif self.adaptive:
            audio_spectrum=self.adaptive.transform(samples,index,valid=detect)
            weights,ready=self.adaptive.weights(audio_spectrum,confirmed,
                [self.tracks[key]['angle'] for key in confirmed],valid=detect)
        else:
            audio_spectrum=spectrum
            weights=self.separation_weights([self.tracks[key]['angle'] for key in confirmed]) if confirmed else None
        separated = np.einsum('fmk,fm->fk', weights.conj(), audio_spectrum) if confirmed else None
        rendered, refined = separated, {}
        if self.refinement and confirmed:
            tracks = [self.tracks[key] for key in confirmed]
            rendered, refined = self.refinement.refine(separated, audio_spectrum, weights, tracks, index, detect)
            for col, track in enumerate(tracks):
                if col not in refined:
                    track.pop('refinement_generation', None)
            rendered = self.refinement.suppress(audio_spectrum, rendered, confirmed, tracks, index, detect)
        elif self.refinement and self.refinement.suppression:
            self.refinement.suppression.reset()
        separated_columns = {key: col for col, key in enumerate(confirmed)}
        outputs = []
        for key, track in list(self.tracks.items()):
            if key not in separated_columns:
                continue
            col = separated_columns[key]
            beam = rendered[:, col].copy()
            # Real signals require real DC and Nyquist bins.
            beam[0] = beam[0].real
            beam[-1] = beam[-1].real
            if not self.adaptive and self.wiener_enabled:
                gain = np.maximum(.25, 1 - self.noise / np.maximum(abs(beam)**2, 1e-12))
                track['gain'] += .25 * (gain - track['gain'])
            enhanced = np.fft.irfft(beam * track['gain'], n=self.audio_fft)*self.audio_synthesis
            enhanced[:self.audio_latency_samples] += track['tail']
            output = enhanced[:HOP]
            track['tail'] = enhanced[HOP:].copy()
            if index >= self.start_index + self.audio_latency_samples:
                out_db = dbfs(output)
                outputs.append((key, output, dict(
                    sample=index-self.audio_latency_samples, time_s=(index-self.audio_latency_samples)/FS,
                    direction_deg=round(track['angle'], 2) % 360,
                    input_dbfs=round(level, 2), output_dbfs=round(out_db, 2),
                    active=False,
                    spatial_score=round(track['score'], 4))))
                sample=index-self.audio_latency_samples
                transients=track.get('transients',deque())
                while transients and transients[0]<sample:transients.popleft()
                outputs[-1][2]['transient_candidate'] = bool(detect and transients and sample<=transients[0]<sample+HOP)
                outputs[-1][2].update(
                    localization_method=self.localization_method,
                    enhancement_method=('gcc_guided_robust_lcmv' if self.adaptive else
                        'regularized_spatial_beamformer+wiener' if self.wiener_enabled else 'regularized_spatial_beamformer'),
                    enhancement_version=2 if self.adaptive or not self.wiener_enabled else 1,
                    wiener_enabled=bool(self.wiener_enabled and not self.adaptive),
                    separation_ready=ready if self.adaptive else True,
                    algorithmic_latency_samples=self.audio_latency_samples,
                    direction_age_s=round(max(0,index-track['last_seen'])/FS,4),
                    direction_status='measured' if index-track['last_seen']<=int(.2*FS) else 'held',
                    steering_delays_samples=np.round(
                        -POSITIONS @ np.array([np.cos(np.deg2rad(track['angle'])),
                                               np.sin(np.deg2rad(track['angle']))])/343*FS, 4).tolist())
                if self.refinement:
                    info = outputs[-1][2]
                    info.update(direction_valid=bool(detect and info['direction_status']=='measured'),
                                model_generation=refined.get(col, 0), data_gap=not detect and capture)
                    if col in refined:
                        info['enhancement_method'] = ('geometric_wpe_ilrma_realtime'
                            if self.refinement.config.dereverb_enabled else 'geometric_ilrma_realtime')
                if self.reference_channel is not None:
                    outputs[-1][2].update(enhancement_method='reference_blended_spatial_beamformer',
                                          enhancement_version=3)
        self.activity.update(separated, confirmed, outputs, enabled=detect)
        for key,_,info in outputs:
            if detect and info['sound_evidence'] and info['independent_fraction'] >= .5:
                self.tracks[key]['last_evidence'] = index
        return outputs

    def preroll_filter(self,source_id,tracks):
        if self.adaptive:
            weights=self.adaptive.current
            if weights is None or self.adaptive.current_keys!=tuple(tracks):return None
            return dict(weights=weights[:,tracks.index(source_id),:].conj().copy(),
                        gain=np.ones(len(self.audio_freq)),window=self.audio_window.copy(),
                        synthesis=self.audio_synthesis.copy())
        weights=self.separation_weights([self.tracks[key]['angle'] for key in tracks])
        parameters = dict(weights=weights[:,:,tracks.index(source_id)].copy(),
                          gain=self.tracks[source_id]['gain'].copy(),window=self.audio_window.copy())
        if self.refinement:parameters['synthesis']=self.audio_synthesis.copy()
        return parameters

    def close(self):
        if self.refinement:self.refinement.close()
        if self.adaptive:self.adaptive.close()


class SingleSourceEngine(SourceEngine):
    """One-device profile using the existing geometric beam and measured direction."""

    def __init__(self, start_index, options, reference_channel=None):
        directional = dict(options['directional_config'], mode='geometric', wiener_enabled=False)
        super().__init__(**dict(options, max_sources=1, directional_config=directional, start_index=start_index))
        self.reference_channel = reference_channel
        self.start_index = start_index
        self.received = self.emitted = start_index
        self.current = {}

    def process(self, samples, index, detect=True, capture=True):
        outputs = super().process(samples, index, detect, capture)
        self.received = index + len(samples)
        current = {}
        for key, audio, info in outputs:
            info['direction_valid'] = bool(detect and info['active'] and info['direction_status']=='measured')
            self.emitted = info['sample'] + len(audio)
            if info['direction_valid']:
                current[key] = dict(angle=info['direction_deg'], active=True, updated=time.monotonic())
        self.current = current
        return outputs

    def live_source(self, source_id):
        info = self.current.get(source_id)
        return dict(info) if info and time.monotonic() - info['updated'] <= .75 else None


class DirectionalSourceEngine(SourceEngine):
    """Track persistent joint GCC candidates and extract one beam per track."""
    output_kind = 'directional'
    localization_method = 'joint_multi_pair_gcc_phat'

    def __init__(self, start_index, options):
        directional = dict(options['directional_config'], mode='constrained', wiener_enabled=False)
        super().__init__(**dict(options, directional_config=directional, start_index=start_index))
        self.adaptive = TrackedDirectionBeamformer(POSITIONS)
        self.localization_method = 'joint_multi_pair_gcc_phat'
        self.audio_fft = self.adaptive.config.fft_size
        self.audio_latency_samples = self.audio_fft - HOP
        self.audio_window, self.audio_synthesis = self.adaptive.window, self.adaptive.synthesis
        self.audio_freq = self.adaptive.freq
        self.activity = SourceActivity((self.audio_freq >= 400) & (self.audio_freq <= 4000), self.activity_db)
        self.start_index = self.received = self.emitted = start_index
        self.current = {}
        self.direction_bins = np.arange(0, 360, 5)
        self.votes = deque()
        self.counts = np.zeros(len(self.direction_bins), dtype=int)
        self.last_vote = np.full(len(self.direction_bins), -FS*10, dtype=np.int64)
        self.candidates = []
        self.gap_until = start_index
        self.finalizing = False

    def detect(self, spectrum, level):
        peaks = super().detect(spectrum, level)
        for angle, _ in peaks:
            slot = int(round(angle / 5)) % len(self.counts)
            self.counts[slot] += 1
            self.last_vote[slot] = self.received
            self.votes.append((self.received, slot))
        while self.votes and self.votes[0][0] < self.received - .8*FS:
            _, slot = self.votes.popleft()
            self.counts[slot] -= 1
        counts = self.counts.copy()
        self.candidates = []
        for _ in range(self.max_sources):
            support = sum(np.roll(counts, offset) for offset in range(-2, 3))
            center = int(np.argmax(support))
            # Require repeated corroboration for a weak, intermittent direction.
            if support[center] < 6:
                break
            neighborhood = (center + np.arange(-2, 3)) % len(counts)
            radians = np.deg2rad(self.direction_bins[neighborhood])
            angle = np.angle(np.sum(counts[neighborhood]*np.exp(1j*radians)), deg=True) % 360
            last = max(self.last_vote[neighborhood][counts[neighborhood]>0])
            self.candidates.append((float(angle), min(1., support[center]/12), last))
            separation = abs((self.direction_bins-angle+180) % 360-180)
            counts[separation < self.min_separation] = 0
        return [(angle, score) for angle, score, _ in self.candidates]

    def process(self, samples, index, detect=True):
        self.received = index + len(samples)
        if not detect and not self.finalizing:
            self.gap_until = index + self.audio_fft
            self.counts.fill(0)
            self.votes.clear()
            self.candidates = []
            self.covariance = self.power = None
        outputs = super().process(samples, index, detect)
        current = {}
        for key, audio, info in outputs:
            age = next(((self.received-stamp)/FS for angle, _, stamp in self.candidates
                        if angle_distance(angle,info['direction_deg']) <= 15), None)
            distinct = all(other == key or angle_distance(info['direction_deg'], tr['angle']) >= 25
                           for other,tr in self.tracks.items() if tr['hits'] >= 3)
            gap = index < self.gap_until
            direction_valid = bool(not gap and distinct and age is not None and age <= .8)
            info.update(localization_method=self.localization_method,
                        enhancement_method='gcc_tracked_direction_null_steering',
                        native_source_id=key, direction_valid=direction_valid,
                        direction_status=('measured' if age <= .1 else 'held') if direction_valid else 'unconfirmed',
                        direction_age_s=age, separation_ready=distinct, data_gap=gap)
            self.emitted = info['sample']+len(audio)
            if detect and direction_valid and info['active']:
                current[key] = dict(angle=info['direction_deg'], active=True, native_source_id=key,
                                    updated=time.monotonic())
        self.current = current
        return outputs

    def finish(self, end):
        self.finalizing = True
        outputs = []
        if end > self.start_index:
            for offset in range(0, self.audio_latency_samples, HOP):
                outputs.extend(self.process(np.zeros((HOP, 4)), end+offset, detect=False))
        self.received = end
        return outputs

    def live_source(self, source_id):
        info = self.current.get(source_id)
        return dict(info) if info and time.monotonic() - info['updated'] <= .75 else None


class HybridSourceEngine(SourceEngine):
    """Expose current, measured hybrid tracks to the diagnosis pipeline."""

    def __init__(self, start_index, options, refinement):
        super().__init__(**options, start_index=start_index, refinement=refinement)
        self.current = {}

    def process(self, samples, index, detect=True, capture=True):
        outputs = super().process(samples, index, detect, capture)
        current = {}
        updated = time.monotonic()
        for key, _, info in outputs:
            info['native_source_id'] = key
            if info['direction_valid'] and info['active']:
                current[key] = dict(angle=info['direction_deg'], active=True,
                                    native_source_id=key, updated=updated)
        self.current = current
        return outputs

    def live_source(self, source_id):
        info = self.current.get(source_id)
        return dict(info) if info and time.monotonic() - info['updated'] <= .75 else None


class DirectionDisplay:
    """Show current active tracks at 4 Hz; announce silence only once."""
    def __init__(self):
        self.last_time = -1.0
        self.had_active = None
        self.active_ids = set()

    def update(self, outputs, time_s):
        if time_s - self.last_time < .25:
            return None
        self.last_time = time_s
        active = [(key, info) for key, _, info in outputs if info['active']]
        current_ids = {key for key, _ in active}
        stopped = self.active_ids - current_ids
        self.active_ids = current_ids
        prefix = ('[静音] ' + '、'.join('声源%d' % key for key in sorted(stopped)) +
                  '已停止发声\n') if stopped else ''
        if not active:
            if self.had_active is False:
                return None
            self.had_active = False
            return prefix + '[方向] 暂无可信的活动声源'
        self.had_active = True
        return prefix + '[方向 %.2fs] ' % time_s + ' | '.join(
            '声源%d: 估计 %.2f°%s，输出 %.1f dBFS' %
            (key, info['direction_deg'], '（方向未确认）' if info.get('direction_valid') is False else
                ('（方向待更新）' if info.get('direction_status') in ('held','predicted') else ''), info['output_dbfs'])
            for key, info in active)


class Session:
    def __init__(self, folder, engine_options, start_index=0, pipeline_config=None, board_link=None,
                 event_config=None, storage=None, engine=None, monitor=False, joint_sources=0):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.storage = storage
        self.raw_cache = RawAudioRing(storage.config.raw_cache_seconds) if storage else None
        self.joint_sources = joint_sources
        self.event_config = event_config or EventConfig()
        options = dict(engine_options)
        if self.event_config.enabled:
            options.update(transient_peak_dbfs=self.event_config.transient_peak_dbfs,
                           transient_crest_db=self.event_config.transient_crest_db)
        options['start_index'] = start_index
        self.engine = engine if engine is not None else SourceEngine(**options)
        self.model_reference_channel = getattr(self.engine, 'reference_channel', None)
        directional = getattr(self.engine, 'output_kind', None) == 'directional'
        model_input = 'directional_beam' if directional else 'enhanced_source'
        if self.model_reference_channel is not None:
            model_input = f'raw_reference_mic_{self.model_reference_channel + 1}'
        refinement = getattr(self.engine, 'refinement', None)
        synchronized_diagnosis = directional or refinement is not None
        if refinement is not None:
            model_input = 'hybrid_enhanced_source'
        if joint_sources:
            model_input = 'raw_four_joint'
        learner = refinement.learner if refinement else self.engine if type(self.engine).__name__=='LearnedEngine' else None
        self.full_tracks = None
        if refinement and (not storage or storage.config.save_full_direction_tracks):
            from full_direction_tracks import DirectionTracks
            self.full_tracks = DirectionTracks(
                self.folder,start_index,FS,pcm,angle_distance,storage,slots=self.engine.max_sources)
        self.preview=None
        self.preview_tracks=set()
        if monitor:
            from audio_preview import AudioPreview
            self.preview=AudioPreview(self.folder,self.engine,storage)
        self.raw_history = deque()
        self.display = DirectionDisplay()
        self.display_revision = 0
        self.expected = start_index
        self.start_index = start_index
        self.files = {}
        self.retired = set()
        self.info = (storage.log(self.folder/'events.jsonl', self.folder) if storage else
                     self.folder.joinpath('events.jsonl').open('w', encoding='utf-8'))
        self.raw = (self.open_wave('microphones.wav', 4)
                    if not storage or storage.config.save_full_raw else None)
        self.closed = False
        self.gap_samples = 0
        self.gap_count = 0
        self.largest_gap_samples = 0
        self.transport_diagnostics = None
        self.last_checkpoint = start_index
        from session_finalize import ScopedBoardLink
        self.session_link=ScopedBoardLink(board_link) if board_link else None
        self.pipeline = (FaultPipeline(self.folder, pipeline_config, self.session_link, storage=storage,
                                      raw_context=self.save_fault_context,
                                      localization_method=getattr(self.engine,'localization_method',
                                          'odas_srp_phat_hsda' if getattr(self.engine,'owns_timestamps',False) else 'multi_pair_gcc_phat'),
                                      live_source_provider=getattr(self.engine,'live_source',None),
                                      strict_publish=synchronized_diagnosis or type(self.engine).__name__=='LearnedEngine',
                                      model_input=model_input,
                                      window_grid_start=start_index if synchronized_diagnosis else None,
                                      allow_source_pauses=refinement is not None, joint_sources=joint_sources) if pipeline_config else None)
        self.event_recorder = (EventRecorder(self.folder, self.event_config, start_index, self.event_preroll,
                                            storage=storage)
                               if self.event_config.enabled else None)
        if storage:
            metadata = [self.folder/'sound_events'/'config.json', self.folder/'handoff'/'session.json',
                        self.folder/'handoff'/'status.json',self.folder/'processing_manifest.json']
            storage.register('metadata:'+storage.session_key(self.folder), self.folder, 'metadata',
                             metadata+[p.with_suffix('.json.tmp') for p in metadata], active=True)
            if learner is not None or getattr(self.engine, 'owns_timestamps', False):
                paths=getattr(learner or self.engine,'metadata_paths',
                    [self.folder/'.odas'/name for name in ('config.cfg','profile.json','engine.log','runtime.json')])
                storage.register('engine:'+storage.session_key(self.folder), self.folder, 'metadata',paths, active=True)
        atomic_json(self.folder/'processing_manifest.json',dict(protocol='acousticeye.processing.v1',
            session=str(self.folder.resolve()),engine=type(self.engine).__name__,sample_rate=FS,
            microphone_channels=['right','left','front','rear'],capture_start_sample=start_index,
            model_input=model_input if self.pipeline else None,
            note='Paths describe the pipeline; files appear only when their stage produces output.',
            artifacts=dict(raw_recent='raw_context/recent.wav' if storage else 'microphones.wav',
                raw_cache_seconds=storage.config.raw_cache_seconds if storage else None,
                events='sound_events/source_<id>_event_<n>_part_<n>.wav + .json',
                full_direction_tracks=' + '.join(path.name for path in self.full_tracks.paths)
                                      if self.full_tracks else None,
                per_frame_information='events*.jsonl',model_audio='handoff/audio/*.wav',
                model_ready_markers='handoff/requests/*.json',model_results_inbox='handoff/results/*.json',
                model_archived_results='handoff/processed/*.json',model_expired_requests='handoff/expired/*.json',
                preview='.monitor/*.wav + status.json' if monitor else None,
                learned_parameters='.learned/' if learner is not None else None,
                dereverberation_parameters=('.learned/wpe_initial.npz + wpe_latest.npz'
                    if getattr(getattr(learner,'config',None),'dereverb_enabled',False) else None),
                primary_localization='.localization/srp_tracks*.jsonl' if getattr(self.engine,'evidence',None) is not None else None,
                pair_tdoa_diagnostics='.localization/gcc_phat*.jsonl' if getattr(self.engine,'evidence',None) is not None else None),
            process_document=str(Path(__file__).resolve().parents[1]/'docs/signal_processing_pipeline.md')))
        self.info.write(json.dumps(dict(event='session', started_at=datetime.now().astimezone().isoformat(),
            sample_rate=FS, channels=['right', 'left', 'front', 'rear'],
            geometry_m=POSITIONS.tolist(), raw_start_sample=start_index, options=engine_options,
            engine=type(self.engine).__name__)) + '\n')
        print('[rec]', self.folder)
        if self.pipeline:
            print('[模型对接]', self.pipeline.root,
                  '；requests 为模型输入，results 接收结果；未返回结果不表示正常。')
        if self.event_recorder:
            print('[事件录音] 预留%.1f秒，安静%.1f秒结束，每段最多%.1f秒：%s' %
                  (self.event_config.pre_roll_seconds,self.event_config.silence_seconds,
                   self.event_config.max_part_seconds,self.event_recorder.root))

    def remember_raw(self, index, samples, gap=False):
        if self.raw_cache:
            self.raw_cache.append(index, pcm(samples), gap)
        if not self.event_recorder and self.model_reference_channel is None:
            return
        self.raw_history.append((index, np.asarray(samples, dtype=np.float32).copy(), gap))
        retain = round((self.event_config.pre_roll_seconds+self.event_config.start_confirm_seconds)*FS)+max(HOP*4,self.engine.audio_fft*2)
        while self.raw_history and self.raw_history[0][0]+HOP <= index+HOP-retain:
            self.raw_history.popleft()

    def event_preroll(self, source_id, start, end):
        if not self.raw_history or source_id not in self.engine.tracks:
            return None
        start = max(start, self.raw_history[0][0], self.start_index)
        if end <= start:
            return None
        tracks = getattr(self.engine, 'rendered_keys', None)
        if tracks is None:
            hits = getattr(self.engine, 'confirmation_hits', 3)
            tracks = [key for key, track in self.engine.tracks.items() if track['hits'] >= hits]
        if source_id not in tracks:
            return None
        parameters=self.engine.preroll_filter(source_id,tracks)
        if parameters is None:return None
        return dict(raw=np.stack([raw for _,raw,_ in self.raw_history]),
                    raw_start=self.raw_history[0][0], start=start, end=end,
                    **parameters,
                    missing_samples=sum(max(0,min(end,i+HOP)-max(start,i))
                                        for i,_,gap in self.raw_history if gap))

    def open_wave(self, name, channels):
        if self.storage:
            self.storage.register('continuous:'+str((self.folder/name).relative_to(self.storage.root)),
                                  self.folder, 'continuous', [self.folder/name], active=True)
        handle = wave.open(str(self.folder / name), 'wb')
        handle.setnchannels(channels)
        handle.setsampwidth(2)
        handle.setframerate(FS)
        return handle

    def save_fault_context(self, request):
        if self.storage and self.raw_cache:
            self.storage.save_raw(self.folder, 'fault_'+request['segment_id'],
                self.raw_cache.snapshot(request['start_sample']-FS, request['end_sample']), fault=True)

    def consume(self, samples):
        if self.raw:
            self.raw.writeframesraw(pcm(samples))
        self.remember_raw(self.expected, samples)
        if self.pipeline and self.joint_sources:
            self.pipeline.feed_joint_raw(self.expected, samples)
        if self.preview:self.preview.append('raw_preview.wav',self.expected,samples)
        outputs = self.engine.process(samples, self.expected)
        self.save(outputs, self.expected+HOP-self.engine.audio_latency_samples if self.full_tracks else None)
        if getattr(self.engine, 'owns_timestamps', False):
            revision=self.engine.display_revision
            status=(self.display.update(self.engine.display_outputs,(self.engine.display_sample-self.start_index)/FS)
                    if revision!=self.display_revision else None)
            self.display_revision=revision
        else:
            status = self.display.update(outputs, (self.expected-self.start_index)/FS)
        if status:
            if type(self.engine).__name__=='LearnedEngine':status=status.replace('[方向 ','[缓冲结果 ')+' （原始采样时间；积压%.1f秒）'%max(0,(self.engine.received-self.engine.emitted)/FS)
            print(status)
        self.expected += HOP

    def feed(self, index, samples):
        if self.storage:
            self.storage.ensure_writable()
        if self.pipeline and self.pipeline.worker_error:
            raise RuntimeError('故障切片后台失败: '+self.pipeline.worker_error)
        if self.event_recorder and self.event_recorder.error:
            raise RuntimeError('事件录音写入失败: '+self.event_recorder.error)
        if index < self.expected or index % HOP:
            raise ValueError('设备采样序号回退或不对齐，请重新开始录音')
        missing = index - self.expected
        if missing > FS * 10:
            raise ValueError('连续缺失超过 10 秒，停止此片段，请检查连接和接收吞吐量')
        if missing:
            self.gap_samples += missing
            self.gap_count += 1
            self.largest_gap_samples = max(self.largest_gap_samples, missing)
            if self.full_tracks:self.full_tracks.mark_gap(self.expected,index)
            self.info.write(json.dumps(dict(event='gap', sample=self.expected, samples=missing))+'\n')
            print('[gap] missing samples:', missing)
            # Never run detection on synthesized zeros; clear stale spatial evidence.
            self.engine.spatial = None
            for _ in range(missing // HOP):
                zeros = np.zeros((HOP, 4))
                if self.raw:
                    self.raw.writeframesraw(pcm(zeros))
                self.remember_raw(self.expected, zeros, gap=True)
                outputs = self.engine.process(zeros, self.expected, detect=False)
                if not getattr(self.engine, 'owns_timestamps', False):
                    for _, _, info in outputs:
                        info['data_gap'] = True
                self.save(outputs, self.expected+HOP-self.engine.audio_latency_samples if self.full_tracks else None)
                self.expected += HOP
        self.consume(samples)
        if self.expected - self.last_checkpoint >= FS:
            # Publish valid lengths if the console is closed without Ctrl+C.
            # writeframes() patches the WAV header using the public API.
            if self.raw:
                self.raw.writeframes(b'')
            for key, handle in self.files.items():
                if handle and key not in self.retired:
                    handle.writeframes(b'')
            self.info.flush()
            self.last_checkpoint = self.expected

    def save(self, outputs, through=None):
        if self.full_tracks:self.full_tracks.feed(outputs,through)
        if self.preview and getattr(self.engine, 'rendered_keys', None) is not None:
            current = {key for key, _, _ in outputs}
            for key in self.preview_tracks - current:
                self.preview.retire('source_%03d_preview.wav'%key)
            self.preview_tracks = current
        for key, output, info in outputs:
            if self.preview:self.preview.append('source_%03d_preview.wav'%key,info['sample'],output,
                dict(source_id=key,active=info['active'],direction_deg=info['direction_deg'],
                    direction_valid=info.get('direction_valid',False),direction_status=info.get('direction_status'),model_generation=info.get('model_generation',0),
                    native_source_id=info.get('native_source_id'),direction_guidance_applied=info.get('direction_guidance_applied',False)))
            if key not in self.files:
                filename = 'source_%03d.wav' % key
                continuous = not self.storage or self.storage.config.save_continuous_audio
                self.files[key] = self.open_wave(filename, 1) if continuous else None
                self.info.write(json.dumps(dict(event='source', source_id=key, file=filename if continuous else None,
                                               start_sample=info['sample']))+'\n')
                print('[source %d] %.1f deg @ %.2fs' % (key, info['direction_deg'], info['time_s']))
            if self.files[key]:
                self.files[key].writeframesraw(pcm(output))
            self.info.write(json.dumps(dict(event='audio', source_id=key, **info))+'\n')
            if self.pipeline and not self.joint_sources:
                model_audio, model_info = output, info
                if self.model_reference_channel is not None:
                    # The overlap-add beam is delayed by one hop. Match the emitted capture index.
                    for index, block, gap in reversed(self.raw_history):
                        if index == info['sample'] and len(block) == len(output):
                            model_audio = block[:, self.model_reference_channel]
                            model_info = dict(info, data_gap=gap, enhancement_method='none',
                                              enhancement_version=0)
                            break
                    else:
                        raise RuntimeError('识别参考麦缺少采样时钟对齐的原始音频')
                self.pipeline.feed(key, model_audio, model_info)
            if self.event_recorder:
                self.event_recorder.feed(key, output, info)
        for key, handle in self.files.items():
            if key not in self.engine.tracks and key not in self.retired:
                if handle:
                    handle.close()
                self.retired.add(key)
                if self.preview:self.preview.retire('source_%03d_preview.wav'%key)
                self.info.write(json.dumps(dict(event='source_end', source_id=key))+'\n')
                if self.pipeline:
                    self.pipeline.retire(key)
                if self.event_recorder:
                    self.event_recorder.retire(key)

    def close(self, reason='monitor_stopped'):
        if self.closed:
            return
        self.closed = True
        errors = []
        def finish(action):
            try:
                action()
            except Exception as error:
                errors.append(error)
        if hasattr(self.engine, 'finish'):
            finish(lambda: self.save(self.engine.finish(self.expected)))
        elif self.expected > self.start_index:
            for offset in range(0,self.engine.audio_latency_samples,HOP):
                finish(lambda offset=offset: self.save(self.engine.process(np.zeros((HOP, 4)), self.expected+offset, detect=False, capture=False)))
        finish(self.engine.close)
        if self.full_tracks:finish(lambda:self.full_tracks.close(self.expected))
        if self.preview:finish(self.preview.close)
        if self.raw:
            finish(self.raw.close)
        for handle in self.files.values():
            if handle:
                finish(handle.close)
        if self.event_recorder:
            finish(lambda: self.event_recorder.close(reason))
        end = dict(event='end', samples=self.expected-self.start_index, end_sample=self.expected,
                   gap_samples=self.gap_samples, gap_count=self.gap_count, largest_gap_samples=self.largest_gap_samples,
                   close_reason=reason, close_errors=[str(e) for e in errors])
        if self.transport_diagnostics is not None:
            end['transport'] = self.transport_diagnostics
        finish(lambda: self.info.write(json.dumps(end)+'\n'))
        finish(self.info.close)
        if self.pipeline:
            finish(self.pipeline.close)
        if self.storage:
            finish(lambda: self.storage.save_raw(self.folder, 'recent', self.raw_cache.snapshot()))
            finish(lambda: self.storage.close_session(self.folder))
        print('[saved] %d sources, %.2fs, gaps %.3fs' %
              (len(self.files), (self.expected-self.start_index)/FS, self.gap_samples/FS))
        if errors:
            raise RuntimeError('录音已收尾，但有保存错误: '+str(errors[0])) from errors[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--port')
    ap.add_argument('--wifi', action='store_true', help='通过局域网Wi-Fi接收，先运行configure_wifi.cmd配网')
    ap.add_argument('--usb', action='store_true', help='Use the USB data port instead of Wi-Fi')
    ap.add_argument('--wifi-config', default=str(Path(__file__).resolve().parents[1]/'wifi_config.local.json'))
    ap.add_argument('--wifi-host', help='覆盖本地配置中的ESP32 IP，仍使用配置文件的访问密钥')
    ap.add_argument('--list', action='store_true')
    ap.add_argument('--verbose', action='store_true', help='显示设备诊断日志（默认仅显示录音和声源方向）')
    ap.add_argument('--input', help='Offline 48 kHz, 16 bit, four-channel WAV')
    ap.add_argument('--engine', choices=('legacy','single','directional','odas','learned','hybrid'), default='legacy', help='learned 使用后台缓冲ILRMA')
    ap.add_argument('--learned-config',default=str(Path(__file__).resolve().parents[1]/'learned_stream_config.json'))
    ap.add_argument('--monitor',action='store_true',help='后台写入最近2秒波形/声谱预览')
    ap.add_argument('--odas-output', choices=('separated','postfiltered'), default='separated')
    ap.add_argument('--dir', default=str(Path(__file__).resolve().parents[1] / 'recordings'))
    ap.add_argument('--max-sources', type=int, choices=range(1, 6), default=3,
                    help='Maximum simultaneous directions. Hybrid: 2 (regular) or 3-5 (experimental).')
    ap.add_argument('--directions', type=float, nargs='+', help='指定收音方向，例如 --directions 0 90；仍局部GCC-PHAT测角并持续生成模型窗口')
    ap.add_argument('--min-separation', type=float, default=45)
    ap.add_argument('--activity-db', type=float, default=-50)
    ap.add_argument('--peak-ratio', type=float, default=1.2)
    ap.add_argument('--fault-pipeline', action='store_true', help='输出增强音频切片、接收外部模型结果并驱动故障灯')
    ap.add_argument('--joint-sources', type=int, choices=(-1,1,2,3,4,5), help=argparse.SUPPRESS)
    ap.add_argument('--single-reference-mic', type=int, choices=(1, 2, 3, 4),
                    help='单路模式的识别参考麦，按右、左、前、后编号；同时限制增强失真')
    ap.add_argument('--pipeline-config', default=str(Path(__file__).resolve().parents[1]/'fault_pipeline_config.json'))
    ap.add_argument('--continuous', action='store_true', help='连接后命令板子开始连续采集，退出时停止')
    ap.add_argument('--web-control', action='store_true', help=argparse.SUPPRESS)
    ap.add_argument('--event-config', default=str(Path(__file__).resolve().parents[1]/'event_recording_config.json'))
    ap.add_argument('--storage-config', default=str(Path(__file__).resolve().parents[1]/'storage_config.json'))
    ap.add_argument('--directional-config', default=str(Path(__file__).resolve().parents[1]/'directional_config.json'))
    args = ap.parse_args()
    if args.usb and args.wifi_host:
        ap.error('--usb cannot be combined with --wifi-host')
    use_wifi = bool((args.wifi or args.wifi_host) and not args.usb)
    if args.joint_sources and not args.fault_pipeline:
        ap.error('--joint-sources requires --fault-pipeline')
    if args.web_control and (not use_wifi or args.input or not args.fault_pipeline or args.continuous):
        ap.error('--web-control requires live Wi-Fi monitoring with the fault pipeline')
    if args.engine == 'hybrid' and args.max_sources < 2:
        ap.error('hybrid supports --max-sources 2 through 5')
    if args.engine != 'hybrid' and args.max_sources > 4:
        ap.error('Only hybrid supports --max-sources 5')
    if args.engine == 'single' and (args.max_sources != 1 or args.directions):
        ap.error('single 需要 --max-sources 1，并自动估计该设备的方向')
    if args.single_reference_mic is not None and (args.engine != 'single' or not args.fault_pipeline):
        ap.error('--single-reference-mic 需要单路引擎和 --fault-pipeline')
    if args.engine in ('directional','odas','learned','hybrid') and args.directions:
        ap.error('该引擎自动估计方向，不使用 --directions')
    pipeline_config = None
    board_link = None
    with open(args.event_config, encoding='utf-8') as event_config_file:
        event_config = EventConfig(**json.load(event_config_file))
    with open(args.storage_config, encoding='utf-8') as storage_config_file:
        storage_config = StorageConfig(**json.load(storage_config_file))
    with open(args.directional_config,encoding='utf-8') as directional_file:
        directional_options=json.load(directional_file)
        DirectionalConfig(**directional_options)
    if args.engine == 'hybrid' and (directional_options.get('mode','geometric') != 'geometric'
                                    or directional_options.get('wiener_enabled',False)):
        ap.error('hybrid uses the geometric beam without the legacy Wiener postfilter')
    if args.fault_pipeline:
        with open(args.pipeline_config, encoding='utf-8') as config_file:
            pipeline_config = PipelineConfig(**json.load(config_file))
        if args.engine=='learned' and (pipeline_config.publish_queue_size<128 or pipeline_config.max_pending<256):
            ap.error('缓冲ILRMA请使用 --pipeline-config learned_fault_pipeline_config.json，避免批量结果挤满旧队列')
    if not 10 <= args.min_separation <= 180 or args.peak_ratio <= 1:
        ap.error('min-separation 必须在 10..180；peak-ratio 必须 > 1')
    if args.directions:
        if not 1 <= len(args.directions) <= 4 or not all(np.isfinite(a) for a in args.directions):
            ap.error('固定方向需要 1..4 个有限角度')
        args.directions = [a % 360 for a in args.directions]
        if any(angle_distance(a, b) < 10 for i, a in enumerate(args.directions)
               for b in args.directions[i+1:]):
            ap.error('固定方向间隔至少为 10°；过近方向无法稳定分离')
    options = dict(max_sources=args.max_sources, min_separation=args.min_separation,
                   activity_db=args.activity_db, peak_ratio=args.peak_ratio,
                   directions=args.directions,directional_config=directional_options)
    storage = None
    def new_session(start_index=0):
        name = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        folder = storage.new_session_folder(name) if storage else Path(args.dir)/name
        engine = None
        if args.engine == 'odas':
            from odas_engine import OdasEngine
            engine = OdasEngine(folder, args.max_sources, start_index, offline=bool(args.input), output=args.odas_output)
        elif args.engine in ('learned','hybrid'):
            from learned_engine import LearnedEngine,StreamConfig
            config=StreamConfig(**json.loads(Path(args.learned_config).read_text(encoding='utf-8')))
            if args.engine == 'learned':
                engine=LearnedEngine(folder,args.max_sources,start_index,offline=bool(args.input),config=config,storage=storage)
            else:
                from live_separation import LiveSeparation
                refinement = LiveSeparation(folder, POSITIONS, start_index, config, bool(args.input), storage)
                try:
                    engine = HybridSourceEngine(start_index, dict(options,
                        transient_peak_dbfs=event_config.transient_peak_dbfs,
                        transient_crest_db=event_config.transient_crest_db), refinement)
                except BaseException:
                    refinement.close()
                    raise
        elif args.engine == 'single':
            channel = None if args.single_reference_mic is None else args.single_reference_mic - 1
            engine=SingleSourceEngine(start_index,options,reference_channel=channel)
        elif args.engine == 'directional':
            engine=DirectionalSourceEngine(start_index, options)
        session_options=(dict(max_sources=args.max_sources,output=args.odas_output,profile=engine.profile)
                         if engine is not None and hasattr(engine,'profile') else options)
        try:
            return Session(folder, session_options, start_index, pipeline_config, board_link, event_config,
                           storage, engine, args.monitor, joint_sources=args.joint_sources or 0)
        except BaseException:
            if engine is not None:engine.close()
            raise
    if args.input:
        session = None
        try:
            with wave.open(args.input, 'rb') as source:
                if (source.getframerate(), source.getnchannels(), source.getsampwidth()) != (FS, 4, 2):
                    ap.error('输入必须是 48000 Hz / 16 bit / 四通道 WAV')
                if source.getnframes() % HOP:
                    ap.error('输入长度必须是 256 采样的整数倍（设备录音满足此条件）')
                session = new_session()
                while data := source.readframes(HOP):
                    session.feed(session.expected, np.frombuffer(data, '<i2').reshape(HOP, 4)/32768.)
        finally:
            if session:
                session.close()
        return
    if serial is None and not use_wifi:
        ap.error('请安装依赖: python -m pip install -r tools/requirements-audio.txt')
    if args.list:
        list_ports_cmd()
        return
    if use_wifi:
        config = load_wifi_config(args.wifi_config)
        device = SocketDevice(args.wifi_host or config['host'], config.get('port',3333), config['token'],
                              buffer_bytes=4 * 1024 * 1024)
        port = 'Wi-Fi '+device.port
    else:
        port = args.port or next((p.device for p in serial.tools.list_ports.comports()
                                 if p.vid == 0x303A and p.pid in (0x1001, 0x1002)), None)
        if not port:
            ap.error('未找到串口，请连接 USB_SLAVE，使用 --list / --port 选择端口')
        device = serial.Serial(port=None, timeout=.1, write_timeout=.2)
        device.dtr = False
        device.rts = False
        device.port = port
    session = None
    parser = StreamParser()
    from session_finalize import SessionFinalizers
    finalizers=SessionFinalizers()
    close_reason = 'monitor_stopped'
    last_board_counters = None
    previous_wire_sequence = None
    receiver_control = None
    max_batch_seconds = 0.
    phase = 'setup'

    def begin_live_session(index=0):
        nonlocal max_batch_seconds
        current = new_session(index)
        current.transport_diagnostics = dict(
            kind='wifi' if use_wifi else 'usb',
            packet_sequence_gaps=0, raw_frames=0,
            board_first=None, board_last=None)
        max_batch_seconds = 0.
        return current

    def finalize_transport(current):
        details = current.transport_diagnostics
        if details is None:
            return
        details.update(
            largest_processing_batch_ms=round(max_batch_seconds*1000,2),
            connection_receive_queue_peak_bytes=getattr(device,'receive_queue_peak_bytes',None))

    def finish_session(current,reason='monitor_stopped'):
        finalize_transport(current)
        if args.engine in ('learned','single','directional','hybrid'):
            if current.session_link:current.session_link.deactivate()
            if board_link:board_link.set_mask(0,ttl_ms=1000)
            finalizers.submit(current,reason)
            print('[后台保存]',current.folder,'；可继续接收，退出时将等待保存完成。')
        else:current.close(reason)
    try:
        if storage_config.enabled:
            if pipeline_config and storage_config.raw_cache_seconds < pipeline_config.window_seconds+pipeline_config.result_timeout_seconds+1:
                ap.error('原始缓存必须覆盖模型窗口、结果超时及1秒前录，请增大raw_cache_seconds')
            if args.engine=='learned' and storage_config.raw_cache_seconds<120:
                ap.error('缓冲ILRMA需要120秒原始缓存，请使用 --storage-config learned_storage_config.json')
            storage = StorageManager(args.dir, storage_config)
            storage.ensure_writable()
            if storage_config.auto_delete_enabled:
                print('[存储管理] 最近%.0f秒原始缓存；总量%.1fGB；正常%.0f分钟/故障%.0f天；每%.0f秒清理' %
                      (storage_config.raw_cache_seconds,storage_config.max_total_gb,
                       storage_config.normal_retention_seconds/60,storage_config.fault_retention_days,
                       storage_config.cleanup_interval_seconds))
            else:
                print('[存储管理] 正式录音不自动删除；完整原始音频%s；空间达到保护阈值时停止采集并保留已有录音。' %
                      ('保存' if storage_config.save_full_raw else '未启用保存'))
        device.open()
        if args.fault_pipeline or args.continuous:
            board_link = BoardLink(device)
            board_link.send('PING')
            if args.fault_pipeline:
                board_link.set_mask(0)
            if args.continuous:
                board_link.send('REC 1')
            elif args.fault_pipeline:
                # Start in standby even after an interrupted previous run.
                board_link.send('REC 0')
        if args.web_control:
            from monitor_control import ReceiverControl
            receiver_control = ReceiverControl(board_link,pipeline_config)
        # Keep the acquisition loop on this thread; file/model work is separate.
        if device.is_open:
            print('已请求连续采集；BOOT 可暂停/继续；Ctrl+C 保存退出。端口:' if args.continuous
                  else '等待 KEY0 开始/停止；Ctrl+C 保存退出。端口:', port)
            print('方向：0°右 / 90°前 / 180°左 / 270°后；录音中更新，不测量距离。')
            if args.directions:
                print('固定分路方向:', ', '.join('%.1f°' % a for a in args.directions),
                      '；持续生成模型窗口，事件文件按各路声音独立起止。')
            else:
                print('缓冲ILRMA：先采集18秒、后台学习约30秒；输出沿用原始采样时间，移动效果待验证。' if args.engine=='learned'
                      else '自动测角已启用：范围 0°≤角度<360°，显示每一路的实时估计角度。')
            connected_at = time.monotonic()
            retry_at = connected_at
            while True:
                finalizers.check()
                if receiver_control:
                    receiver_control.poll(session is not None, bool(finalizers.jobs),session.pipeline if session else None)
                if storage:
                    storage.ensure_writable()
                if (board_link and time.monotonic()-connected_at > 5 and
                    (not board_link.protocol_ready or args.web_control and board_link.recording_ack is None)):
                    raise RuntimeError('板子未确认 AE1 协议，请先烧录支持故障返回指令的固件')
                if args.continuous and board_link.recording_ack is not True and time.monotonic()-retry_at > 1:
                    board_link.send('REC 1')
                    retry_at = time.monotonic()
                phase = 'read_transport'
                packet_bytes = device.read(8192)
                phase = 'process_frames'
                batch_start = time.monotonic()
                for kind, sequence, payload in parser.feed(packet_bytes):
                    if session and previous_wire_sequence is not None and session.transport_diagnostics is not None:
                        session.transport_diagnostics['packet_sequence_gaps'] += (sequence-previous_wire_sequence-1) & 0xffff
                    previous_wire_sequence = sequence
                    if kind == TYPE_START:
                        if session:
                            finish_session(session)
                        finalizers.require_capacity()
                        session = begin_live_session()
                    elif kind == TYPE_END:
                        if session:
                            finish_session(session,'boot_stop')
                            session = None
                    elif kind == TYPE_RAW:
                        index = struct.unpack_from('<Q', payload)[0]
                        if session is None:
                            # Discard queued audio from before the receiver's BOOT session.
                            continue
                        if index == 0 and session.expected:
                            finish_session(session)
                            finalizers.require_capacity()
                            session = begin_live_session(index)
                        samples = np.frombuffer(payload[8:-4], '<i2').reshape(HOP, 4)/32768.
                        session.feed(index, samples)
                        if session.transport_diagnostics is not None:
                            session.transport_diagnostics['raw_frames'] += 1
                    elif kind == TYPE_LOG:
                        message = payload.decode('utf-8', errors='replace').strip()
                        if message.startswith('diag: rec='):
                            counters = dict(re.findall(r'(rec|dr|tf|fps)=([0-9]+)',message))
                            if counters:
                                last_board_counters = dict(observed_at=datetime.now().astimezone().isoformat(),
                                    **{name:int(value) for name,value in counters.items()})
                                if session and session.transport_diagnostics is not None:
                                    details = session.transport_diagnostics
                                    if details['board_first'] is None:
                                        details['board_first'] = last_board_counters
                                    details['board_last'] = last_board_counters
                        if board_link:
                            board_link.handle_log(message)
                        if args.verbose or not message.startswith(('diag:', 'AE1 ACK')):
                            print('[device]', message)
                    elif kind == TYPE_DIRECTION and session:
                        values = struct.unpack('<Q7f', payload[:-4])
                        session.info.write(json.dumps(dict(event='board_direction',
                            sample=values[0], direction_deg=values[1],
                            valid=bool(np.isfinite(values[1]) and values[1]>=0),
                            mic_rms=list(values[2:6]), delay_samples=list(values[6:8]),
                            localization_method='gcc_phat', scope='onboard_single_direction'))+'\n')
                    elif kind == TYPE_PCM:
                        raise ValueError('当前固件为单路模式，请启用 ACOUSTICEYE_MULTI_SOURCE 后烧录')
                if packet_bytes and session:
                    max_batch_seconds = max(max_batch_seconds,time.monotonic()-batch_start)
    except KeyboardInterrupt:
        pass
    except (OSError, ValueError, RuntimeError) as error:
        operation = getattr(error,'wifi_operation',phase)
        if phase == 'read_transport':
            close_reason = 'transport_error'
        else:
            close_reason = 'receiver_error'
        last_rx = getattr(device,'last_rx',0)
        error.receiver_diagnostic = dict(
            failure_time=datetime.now().astimezone().isoformat(),
            operation=operation,
            session=session.folder.name if session else None,
            captured_samples=session.expected-session.start_index if session else None,
            packet_sequence_gaps=parser.drops,
            raw_frames=parser.raw_frames,
            compressed_frames=parser.compressed_frames,
            largest_batch_ms=round(max_batch_seconds*1000,2),
            last_receive_age_ms=round((time.monotonic()-last_rx)*1000,2) if last_rx else None,
            keepalive_pulses=getattr(device,'ack_pulses',None),
            receive_queue_peak_bytes=getattr(device,'receive_queue_peak_bytes',None),
            board_counters=last_board_counters)
        raise
    finally:
        if board_link and device.is_open and (args.continuous or args.fault_pipeline):
            board_link.send('REC 0')
        if board_link and device.is_open:
            board_link.set_mask(0, ttl_ms=1000)
        try:
            if session:
                finalize_transport(session)
                session.close(close_reason)
        finally:
            try:
                device.close()
            finally:
                try:finalizers.close()
                finally:
                    if storage:storage.close()
        print('协议丢帧计数:', parser.drops)


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, RuntimeError) as error:
        print('接收器已停止：', error)
        diagnostic = Path(__file__).resolve().parents[1]/'recordings'/'.diagnostics'/'receiver_last_error.json'
        try:
            diagnostic.parent.mkdir(parents=True,exist_ok=True)
            atomic_json(diagnostic,dict(time=datetime.now().astimezone().isoformat(),
                transport='wifi' if '--usb' not in sys.argv[1:] and any(
                    a=='--wifi' or a.startswith('--wifi-host') for a in sys.argv[1:]) else 'usb',
                error_type=type(error).__name__,message=str(error),
                **getattr(error,'receiver_diagnostic',{})))
            print('错误详情已保存：',diagnostic)
        except OSError:
            pass  # Preserve the original error even when the disk cannot be written.
        sys.exit(1)
