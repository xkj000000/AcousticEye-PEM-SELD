"""Counterfactual fault ownership without assuming one active fault source."""
import numpy as np
from scipy.special import logit

def cancellation_evidence(global_score,beam_scores,residual_scores,epsilon=1e-4):
    original=logit(np.clip(global_score,epsilon,1-epsilon))
    residual=logit(np.clip(np.asarray(residual_scores),epsilon,1-epsilon))
    return dict(beam_fault_scores=np.asarray(beam_scores,dtype=float),log_odds_drop=original-residual)

def accepted_directions(evidence,minimum_beam,minimum_drop):
    return np.flatnonzero((evidence['beam_fault_scores']>=minimum_beam)&
                         (evidence['log_odds_drop']>=minimum_drop))
