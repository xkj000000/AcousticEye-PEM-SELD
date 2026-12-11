"""Transfer-augmented acoustic classifier with a shared feature representation."""
from pathlib import Path
import time
import joblib
import numpy as np
from scipy.ndimage import gaussian_filter1d
from models.robust_aircompressor import FS, SAMPLES, features, CLASSES, WINDOW, mel_kernel

MODEL_FILE=Path(__file__).with_name('industrial_adapted_v2.joblib')
CATEGORIES=(*CLASSES,'Other')


def acoustic_features(audio):
    base=features(audio)
    frames=np.lib.stride_tricks.sliding_window_view(audio,512)[::160]*WINDOW
    spectrum=np.abs(np.fft.rfft(frames,axis=1))
    mel=spectrum@mel_kernel().T
    logarithm=np.log(np.maximum(mel,1e-7))
    curve=np.median(logarithm,axis=0)
    flattened=[curve-gaussian_filter1d(curve,width) for width in (.75,1.5,3.5)]
    variation=logarithm-np.mean(logarithm,axis=0)
    temporal=np.percentile(variation,(10,50,90),axis=0).ravel()
    return np.r_[base,*flattened,temporal].astype(np.float32)


def fine_features(audio):
    base=acoustic_features(audio)
    frames=np.lib.stride_tricks.sliding_window_view(audio,2048)[::512]*np.hanning(2048)
    amplitude=np.abs(np.fft.rfft(frames,axis=1))
    logarithm=np.log(np.maximum(amplitude,1e-8))
    whitened=logarithm-gaussian_filter1d(logarithm,12,axis=1)
    fine=np.median(whitened[:,16:832],axis=0).reshape(408,2).mean(axis=1)
    upper=np.percentile(whitened[:,16:832],80,axis=0).reshape(408,2).mean(axis=1)
    return np.r_[base,fine,upper].astype(np.float32)


class AdaptedIndustrial:
    model_name='industrial/transfer-augmented-v2'

    def __init__(self,path=MODEL_FILE):
        payload=joblib.load(path)
        if payload.get('schema')!='acousticeye.industrial-adapted.v2' or tuple(payload['classes'])!=CATEGORIES:
            raise ValueError('Unsupported industrial model schema')
        self.feature_version=payload.get('feature_version',2)
        self.model=payload['classifier']
        self.threshold=float(payload['threshold'])
        self.margin=float(payload['margin'])
        self.classes=CATEGORIES

    def classify_samples(self,audio):
        started=time.perf_counter()
        encode=fine_features if self.feature_version==3 else acoustic_features
        vectors=[encode(audio[s:s+SAMPLES]) for s in range(0,len(audio)-SAMPLES+1,FS)
                 if np.std(audio[s:s+SAMPLES])>1e-5]
        if not vectors:raise ValueError('Insufficient audio')
        scores=self.model.predict_proba(vectors).mean(axis=0)
        order=np.argsort(scores)
        second,first=order[-2:]
        accepted=scores[first]>=self.threshold and scores[first]-scores[second]>=self.margin
        label={'Healthy':'normal','Other':'background'}.get(CATEGORIES[first],CATEGORIES[first]) if accepted else 'unknown'
        return dict(label=label,is_fault=label not in ('normal','background','unknown'),score=float(scores[first]),
            model_name=self.model_name,details=dict(decision='abstained' if not accepted else
            'background' if label=='background' else 'candidate',minimum_score=self.threshold,minimum_margin=self.margin,
            score_margin=float(scores[first]-scores[second]),candidate=label,
            scores={name:float(v) for name,v in zip(CATEGORIES,scores)},seconds=round(time.perf_counter()-started,4)))
