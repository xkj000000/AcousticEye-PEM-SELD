"""Adaptive spatial cross-talk reduction for two four-microphone source images."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SpatialGateConfig:
    dominance_db: float = 3.0
    minimum_gain: float = 0.25

    def __post_init__(self):
        if not np.isfinite(self.dominance_db) or not 0 <= self.dominance_db <= 24:
            raise ValueError('Spatial gate dominance must be 0..24 dB')
        if not np.isfinite(self.minimum_gain) or not 0 <= self.minimum_gain <= 1:
            raise ValueError('Spatial gate minimum gain must be between zero and one')


def _smooth_time(values):
    padding = [(0, 0)] * values.ndim
    padding[0] = (2, 2)
    padded = np.pad(values, padding, mode='edge')
    return np.lib.stride_tricks.sliding_window_view(padded, 5, axis=0).mean(axis=-1)


def _dominance(power):
    log_power = 10 * np.log10(np.maximum(power, 1e-24))
    return log_power - log_power[:, :, ::-1]


def _source_responses(spectrum, dominance):
    # Use observations from both source-dominant groups. Normalize frames
    # so a few loud notes cannot determine the entire spatial model.
    weights = np.clip((dominance - 2) / 4, 0, 1) ** 2
    power = np.sum(abs(spectrum) ** 2, axis=2)
    covariance = np.einsum('tfk,tfm,tfn->fkmn', weights / np.maximum(power[:, :, None], 1e-24),
                            spectrum, spectrum.conj(), optimize=True)
    values, vectors = np.linalg.eigh(covariance)
    response = vectors[:, :, :, -1].transpose(0, 2, 1)
    concentration = values[:, :, -1] / np.maximum(values.sum(axis=2), 1e-20)
    support = np.clip((weights.sum(axis=0) - 3) / 9, 0, 1)
    confidence = support * np.clip((concentration - .88) / .10, 0, 1)
    similarity = np.sum(response[:, :, 0].conj() * response[:, :, 1], axis=1)
    separation = np.clip(((1 - abs(similarity) ** 2) - .04) / .14, 0, 1)
    return response, separation * confidence.min(axis=1)


def _refine_demixer(spectrum, filters, dominance):
    response, confidence = _source_responses(spectrum, dominance)
    transfer = filters @ response
    direct = np.diagonal(transfer, axis1=1, axis2=2)
    scale = np.maximum(np.linalg.norm(filters, axis=2), 1e-20)
    safe = (abs(direct) > .05 * scale).all(axis=1)
    leakage = np.divide(transfer[:, [0, 1], [1, 0]], direct[:, ::-1],
                        out=np.zeros_like(direct), where=safe[:, None])
    product = leakage.prod(axis=1)
    # Keep the gain of the estimated target response. An ill-conditioned
    # correction could turn small errors in that estimate into loud artifacts.
    safe &= (abs(leakage).max(axis=1) < .9) & (abs(1 - product) > .45)
    blend = (confidence * safe)[:, None, None]
    divisor = np.where(safe, 1 - product, 1)
    corrected = (filters - leakage[:, :, None] * filters[:, ::-1]) / divisor[:, None, None]
    return filters + blend * (corrected - filters)


def _directional_gains(spectrum, separated, filters, config):
    response = np.linalg.pinv(filters, rcond=1e-5)
    norms = np.linalg.norm(response, axis=1)
    unit = response / np.maximum(norms[:, None, :], 1e-20)
    similarity = np.sum(unit[:, :, 0].conj() * unit[:, :, 1], axis=1)
    distinct = np.maximum(1 - abs(similarity) ** 2, 0)
    identifiable = (norms > 1e-20).all(axis=1)
    direction_weight = np.clip((distinct - .06) / .18, 0, 1) * identifiable

    projection = np.einsum('fmk,tfm->tfk', unit.conj(), spectrum)
    array_power = _smooth_time(np.sum(abs(spectrum) ** 2, axis=2))
    matched_power = _smooth_time(abs(projection) ** 2)
    margin = matched_power[:, :, ::-1] - matched_power
    margin /= np.maximum(array_power * distinct[None, :], 1e-24)[:, :, None]
    spatial = np.clip((margin - .25) / .5, 0, 1) * direction_weight[None, :, None]

    competing = np.clip((-_dominance(_smooth_time(abs(separated) ** 2)) - config.dominance_db) / 4, 0, 1)
    return 1 - (1 - config.minimum_gain) * _smooth_time(spatial * competing)


def spatial_postfilter(spectrum, separated, filters, config):
    """Refine both source estimates using the current four-channel mixture."""
    result = np.empty_like(separated)
    # Bound working memory for whole-file applications.
    for start in range(0, spectrum.shape[1], 64):
        band = slice(start, start + 64)
        microphones = spectrum[:, band]
        sources = separated[:, band]
        demixer = filters[band]
        dominance = _dominance(_smooth_time(abs(sources) ** 2))
        refined = _refine_demixer(microphones, demixer, dominance)
        correction = np.einsum('fkm,tfm->tfk', refined - demixer, microphones)
        corrected = sources + correction
        result[:, band] = corrected * _directional_gains(microphones, corrected, refined, config)
    return result
