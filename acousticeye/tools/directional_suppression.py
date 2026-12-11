"""Causal multi-direction suppression using three microphone channels."""
import numpy as np

from ssspy_backend import steering


class DirectionalSuppression:
    def __init__(self, freq, positions, sample_rate, hop, config):
        self.band = slice(np.searchsorted(freq, 440), np.searchsorted(freq, 6300, side='right'))
        # A three-degree grid avoids recomputing phase delays on every hop.
        angles = np.arange(0, 360, 3)
        # Use the three non-reference microphones to classify the direction.
        rays = steering(freq[self.band], positions[1:], angles) / np.sqrt(3)
        self.rays = np.ascontiguousarray(rays.conj().transpose(2, 0, 1))
        self.ray_alpha = -np.expm1(-hop / (sample_rate * .022))
        self.reopen_alpha = min(1, 4 * self.ray_alpha)
        # Turn the configured power ratio into a bounded directional contrast.
        dominance = 10 ** ((config.dominance_db + 1) / 10)
        self.minimum_contrast = (dominance - 1) / (dominance + 1)
        self.strength = 1 - config.minimum_gain
        self.reset()

    def reset(self):
        self.keys = None
        self.bins = None
        self.power = None
        self.band_gain = None

    def apply(self, spectrum, separated, keys, angles):
        if len(keys) < 2:
            self.reset()
            return separated
        if keys != self.keys:
            self.reset()
            self.keys = keys

        bins = tuple(round(angle / 3) % len(self.rays) for angle in angles)
        if bins != self.bins:
            self.bins = bins
            self.pair = self.rays[list(bins)]
            similarity = np.einsum('afm,bfm->fab', self.pair, self.pair.conj())
            separation = 1 - abs(similarity) ** 2
            angle_gap = abs((3 * np.subtract.outer(bins, bins) + 180) % 360 - 180)
            self.distinct = (separation >= .25) & (angle_gap >= 30)
            self.inverse_separation = 1 / np.maximum(separation, .25)
            self.usable = self.distinct.any(axis=1)
        X = spectrum[self.band, 1:]
        projections = np.einsum('kfm,fm->fk', self.pair, X)
        power = np.column_stack((np.sum(abs(X) ** 2, axis=1), abs(projections) ** 2))
        if self.power is None:
            self.power = power
            self.band_gain = np.ones_like(projections.real)
        else:
            self.power += self.ray_alpha * (power - self.power)

        total = self.power[:, 0]
        fit = self.power[:, 1:] / np.maximum(total[:, None], 1e-24)
        contrast = (fit[:, :, None] - fit[:, None, :]) * self.inverse_separation
        evidence = np.clip((fit - .82) / .12, 0, 1)
        active = total >= max(total.max(initial=0.) * .001, 1e-8)
        evidence *= active[:, None]
        rival = np.clip((contrast - self.minimum_contrast) / .47, 0, 1)
        rival *= evidence[:, :, None] * self.distinct
        self._move(self.band_gain, 1 - self.strength * rival.max(axis=1))
        output = separated.copy()
        output[self.band] *= np.where(self.usable, self.band_gain, 1)
        return output

    def _move(self, gain, desired):
        change = desired - gain
        # Reopen quickly when the target comes back.
        gain += np.where(change > 0, self.reopen_alpha, self.ray_alpha) * change
