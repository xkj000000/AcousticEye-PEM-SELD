"""AudioSet transfer features for source-disjoint industrial model training."""
from pathlib import Path
import time
import joblib
import numpy as np
from scipy.signal import resample_poly
from models.industrial_adapted import acoustic_features,CATEGORIES,FS,SAMPLES

class AudioSetEncoder:
    kind="panns"
    def __init__(self,threads=3):
        import torch
        from train_transfer_panns import Cnn14,PRETRAINED_PATH
        torch.set_num_threads(threads)
        self.torch=torch
        self.backbone=Cnn14().eval()
        self.backbone.load_state_dict(torch.load(PRETRAINED_PATH,map_location='cpu',weights_only=True)['model'])

    def encode(self,windows,batch_size=8):
        result=[]
        with self.torch.inference_mode():
            for start in range(0,len(windows),batch_size):
                batch=np.asarray([resample_poly(x,2,1) for x in windows[start:start+batch_size]],dtype=np.float32)
                batch/=np.maximum(np.max(np.abs(batch),axis=1,keepdims=True),1e-7)
                result.append(self.backbone(self.torch.from_numpy(batch)).cpu().numpy())
        return np.concatenate(result)

class NeuralIndustrial:
    model_name='industrial/audioset-transfer'
    def __init__(self,path=None,encoder=None):
        path=path or Path(__file__).with_name('industrial_neural_v1.joblib')
        payload=joblib.load(path)
        if payload.get('schema')!='acousticeye.industrial-neural.v1':
            raise ValueError('Unsupported industrial model schema')
        if encoder is not None:
            if encoder.kind!=payload.get('encoder','panns'):raise ValueError('Shared encoder type mismatch')
            self.encoder=encoder
        elif payload.get('encoder','panns')=='beats':
            from models.industrial_beats import BEATsEncoder
            self.encoder=BEATsEncoder()
        elif payload.get('encoder','panns')=='panns':
            self.encoder=AudioSetEncoder()
        else:
            raise ValueError('Unknown industrial audio encoder')
        self.model_name=payload.get('version',self.model_name)
        self.payload=payload
        self.classes=tuple(payload['classes'])

    def feature_matrix(self,windows):
        neural=self.encoder.encode(windows)
        hand=np.asarray([acoustic_features(x) for x in windows])
        return np.concatenate((neural,hand),axis=1)

    def estimate(self,windows):
        return self.estimate_features(self.feature_matrix(windows))

    def estimate_features(self,x):
        from scipy.special import expit
        def classifier_scores(model):
            if hasattr(model,'predict_proba'):
                return model.predict_proba(x)
            if len(self.classes)!=2:
                raise ValueError('Decision scores require a binary industrial head')
            positive=expit(model.decision_function(x))
            return np.column_stack((1-positive,positive))
        probabilities=sum(weight*classifier_scores(model) for weight,model in self.payload['estimators'])
        fault_model=self.payload.get('fault_model')
        if fault_model is None:
            indexes=[i for i,name in enumerate(self.classes) if name not in ('Healthy','Other')]
            fault=probabilities[:,indexes].sum(axis=1)
        elif (len(self.classes)==2 and len(self.payload['estimators'])==1
              and self.payload['estimators'][0][0]==1.
              and fault_model is self.payload['estimators'][0][1]):
            fault=probabilities[:,1]
        elif hasattr(fault_model,'predict_proba'):
            fault=fault_model.predict_proba(x)[:,1]
        else:
            fault=expit(fault_model.decision_function(x))
        return dict(classes=probabilities,fault=fault)

    def probabilities(self,windows):
        return self.estimate(windows)['classes']

    def predict_batch(self,windows):
        estimates=self.estimate(windows)
        return [self.verdict_from_scores(p,fault_score=float(f))
                for p,f in zip(estimates['classes'],estimates['fault'])]

    def verdict_from_scores(self,scores,seconds=0.,fault_score=None):
        second,first=np.argsort(scores)[-2:]
        accepted=scores[first]>=self.payload['threshold'] and scores[first]-scores[second]>=self.payload['margin']
        candidate=self.classes[first]
        label={'Healthy':'normal','Other':'background'}.get(candidate,candidate) if accepted else 'unknown'
        fault_indexes=[i for i,name in enumerate(self.classes) if name not in ('Healthy','Other')]
        fault_score=float(scores[fault_indexes].sum()) if fault_score is None else float(fault_score)
        cutoff=self.payload.get('fault_threshold')
        if cutoff is not None:
            is_fault=fault_score>=cutoff
            if is_fault and (not accepted or candidate in ('Healthy','Other')):
                label='unknown_anomaly'
            elif not is_fault and label not in ('normal','background','unknown'):
                label='unknown'
        else:
            is_fault=label not in ('normal','background','unknown')
        return dict(label=label,is_fault=bool(is_fault),score=fault_score if is_fault else float(scores[first]),
           model_name=self.model_name,details=dict(decision='candidate' if is_fault else
           'background' if label=='background' else 'normal' if label=='normal' else 'abstained',
           candidate=candidate,score_kind='uncalibrated_model_score',
           normal_reference_adaptation=bool(self.payload.get('normal_reference_adaptation',False)),
           class_score=float(scores[first]),score_margin=float(scores[first]-scores[second]),
           fault_score=fault_score,fault_threshold=cutoff,minimum_score=self.payload['threshold'],
           minimum_margin=self.payload['margin'],scores={name:float(v) for name,v in zip(self.classes,scores)},
           seconds=round(seconds,4)))

    def classify_samples(self,audio):
        started=time.perf_counter()
        windows=[audio[s:s+SAMPLES] for s in range(0,len(audio)-SAMPLES+1,FS) if np.std(audio[s:s+SAMPLES])>1e-5]
        if not windows:raise ValueError('Insufficient audio')
        estimates=self.estimate(windows)
        return self.verdict_from_scores(estimates['classes'].mean(axis=0),time.perf_counter()-started,
                                        float(estimates['fault'].mean()))
