"""Joint nonnegative spatial fit for scenes with up to five directions."""
import numpy as np

from ssspy_backend import steering


class MultiDirectionLocator:
    def __init__(self, gram, correlator, angles, min_separation, limit, hop_seconds, freq, positions):
        self.gram = gram
        self.correlator = correlator
        self.angles = angles
        self.limit = limit
        self.distance = abs((angles[:, None] - angles[None, :] + 180) % 360 - 180)
        self.exclusion = self.distance < min_separation
        self.step = 1 / np.linalg.eigvalsh(gram)[-1]
        self.memory = np.exp(-hop_seconds / .28)
        self.vote_decay = np.exp(-hop_seconds / .17)
        self.confirmation_frames = int(np.ceil(.32 / (3 * hop_seconds)))
        self.band = (freq >= 1100) & (freq <= 5400)
        self.rays = np.ascontiguousarray(steering(freq[self.band], positions, angles).conj().transpose(2, 0, 1)
                                         / np.sqrt(len(positions)))
        self.other_directions = self.distance >= 35
        self.reset()

    def reset(self):
        self.coefficients = np.zeros_like(self.angles)
        self.hops = 0
        self.peaks = []
        self.votes = np.zeros_like(self.angles)
        self.coverage = 0.
        self.use_votes = False
        self.third_directions = None
        self.third_frames = 0

    def estimate(self, target, spectrum, refine):
        self._accumulate_votes(spectrum)
        self.hops += 1
        # Update the joint fit every three hops. Reuse the previous spatial
        # estimate in between, while microphone covariance keeps advancing.
        if self.hops < 12 or self.hops % 3:
            return self.peaks

        scores = (self.correlator @ target).real / len(target) - .04
        current = previous = self.coefficients
        for iteration in range(32):
            updated = np.maximum(current + self.step * (scores - self.gram @ current), 0)
            current = updated + iteration / (iteration + 3) * (updated - previous)
            previous = updated
        self.coefficients = previous

        smoothed = .5 * previous + .25 * (np.roll(previous, 1) + np.roll(previous, -1))
        peaks = np.where((smoothed >= np.roll(smoothed, 1)) & (smoothed >= np.roll(smoothed, -1)),
                         smoothed, 0)
        selected = []
        while len(selected) < self.limit:
            index = int(peaks.argmax())
            if peaks[index] == 0:
                break
            if previous[self.distance[index] <= 10].sum() >= .08:
                selected.append(index)
                peaks[self.exclusion[index]] = 0
            peaks[index] = 0
        joint = [(angle, power) for angle, power in refine(selected, target) if power >= .08] if selected else []

        # Require both the covariance fit and sufficiently isolated frequency
        # bins to support a multi-source scene before using the direct votes.
        cutoff = .22 if self.use_votes else .28
        voted = self._voted_directions() if len(joint) >= 3 and self.coverage >= cutoff else []
        self.use_votes = len(voted) >= 3
        self.peaks = voted if self.use_votes else joint
        if self.limit == 3:
            self.peaks = self._confirm_three(self.peaks)
        return self.peaks

    def _confirm_three(self, peaks):
        # Require independent phase evidence before opening a third track.
        if len(peaks) < 3:
            self.third_directions = None
            self.third_frames = 0
            return peaks

        angles = np.array([angle for angle, _ in peaks])
        near = abs((np.subtract.outer(angles, self.angles) + 180) % 360 - 180) <= 10
        support = near @ self.votes
        if support.min() < max(.004, .07 * support.max()):
            self.third_directions = None
            self.third_frames = 0
            return peaks[:2]

        if self.third_directions is None:
            self.third_frames = 1
        else:
            distance = abs((np.subtract.outer(angles, self.third_directions) + 180) % 360 - 180)
            match = distance.argmin(axis=1)
            consistent = len(set(match)) == 3 and np.all(distance[np.arange(3), match] <= 15)
            self.third_frames = self.third_frames + 1 if consistent else 1
        self.third_directions = angles
        return peaks if self.third_frames >= self.confirmation_frames else peaks[:2]

    def _accumulate_votes(self, spectrum):
        band = spectrum[self.band]
        energy = np.sum(abs(band)**2, axis=1)
        fit = abs(np.einsum('afm,fm->af', self.rays, band))**2 / np.maximum(energy, 1e-16)
        best = fit.argmax(axis=0)
        dominant = np.take_along_axis(fit, best[None, :], axis=0)[0]
        rival = np.max(np.where(self.other_directions[best].T, fit, 0), axis=0)
        margin = dominant - rival
        floor = max(energy.max() * .03, 1e-8)
        informative = energy >= floor
        reliable = informative & (dominant >= .90) & (margin >= .03)
        coverage = np.count_nonzero(reliable) / max(np.count_nonzero(informative), 1)
        self.coverage = self.vote_decay * self.coverage + (1 - self.vote_decay) * coverage
        evidence = np.maximum(dominant - .90, 0)**2 * np.clip(margin / .08, 0, 1)
        evidence *= np.minimum(1, energy / floor)
        self.votes *= self.vote_decay
        self.votes += np.bincount(best, evidence, minlength=len(self.angles))

    def _voted_directions(self):
        votes = .34 * self.votes + .23 * (np.roll(self.votes, 1) + np.roll(self.votes, -1))
        votes += .10 * (np.roll(self.votes, 2) + np.roll(self.votes, -2))
        threshold = max(.001, .29 * votes.max())
        peaks = []
        for _ in range(self.limit):
            index = int(votes.argmax())
            if votes[index] < threshold:
                break
            peaks.append((float(self.angles[index]), float(votes[index])))
            votes[self.exclusion[index]] = 0
        return peaks
