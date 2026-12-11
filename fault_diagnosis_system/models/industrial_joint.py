"""Fault-first inference followed by independent direction-removal evidence."""
from pathlib import Path
import joblib,numpy as np
from scipy.signal import resample_poly
from models.directional_fault_evidence import cancellation_evidence,accepted_directions

def model_key(detector):
    p=detector.payload
    return joblib.hash((p.get('encoder','panns'),p.get('pretrained_sha256'),detector.classes,
                       p.get('fault_model') or p['estimators'],p.get('fault_threshold')),hash_name='sha1')

def scores_for_case(detector,features,number):
    scores=detector.estimate_features(features)['fault']
    return float(scores[0]),scores[1:1+number],scores[1+number:]

def chosen_indices(global_score,beams,residuals,minimum_global,minimum_beam,minimum_drop):
    if global_score<minimum_global:return np.array([],dtype=int)
    return accepted_directions(cancellation_evidence(global_score,beams,residuals),minimum_beam,minimum_drop)

class JointFaultEvidence:
    def __init__(self,detector,calibration):
        if isinstance(calibration,(str,Path)):calibration=joblib.load(calibration)
        if calibration['model_key']!=model_key(detector):raise ValueError('Direction calibration does not match classifier')
        self.detector=detector;self.calibration=calibration
        from joint_localization import JointSpatialFrontEnd
        self.front=JointSpatialFrontEnd()

    def analyze(self,raw):
        rows=self.front.separate_evidence(raw,-1,include_residual=True)
        windows=[resample_poly(raw[:,0],1,3)]
        windows.extend(resample_poly(c[2],1,3) for c in rows)
        windows.extend(resample_poly(c[3],1,3) for c in rows)
        estimates=self.detector.estimate(windows)
        return self.decide(rows,estimates)

    def decide(self,rows,estimates):
        scores=estimates['fault'];n=len(rows)
        global_score=float(scores[0])
        chosen=set(chosen_indices(global_score,scores[1:1+n],scores[1+n:],
                   self.calibration['minimum_global'],self.calibration['minimum_beam'],self.calibration['minimum_drop']).tolist())
        evidence=cancellation_evidence(global_score,scores[1:1+n],scores[1+n:])
        return dict(global_verdict=self.detector.verdict_from_scores(estimates['classes'][0],fault_score=global_score),
                    directions=[dict(angle=row[0],spatial_support=row[1],is_fault=i in chosen,
                    beam_fault_score=float(scores[1+i]),removal_log_odds_drop=float(evidence['log_odds_drop'][i]),
                    verified=False) for i,row in enumerate(rows)])
