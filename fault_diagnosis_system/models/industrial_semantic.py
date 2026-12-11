"""Fault-related time-frequency evidence guides localization; no target waveform is stored."""
import numpy as np
from scipy.signal import stft,resample_poly
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import gaussian_filter,gaussian_filter1d
from models.industrial_adapted import acoustic_features

def mel_centers():
    lo=1127*np.log1p(20/700);hi=1127*np.log1p(8000/700)
    return 700*np.expm1((lo+(np.arange(128)+1)*(hi-lo)/129)/1127)

class FaultSaliency:
    def __init__(self,detector):
        if detector.encoder.kind!='beats':raise ValueError('Semantic spatial inference requires BEATs')
        pipeline=detector.payload.get('fault_model')
        if pipeline is None or not hasattr(pipeline,'named_steps') or 'logisticregression' not in pipeline.named_steps:
            raise ValueError('A differentiable linear fault head is required')
        scaler=pipeline.named_steps['standardscaler'];head=pipeline.named_steps['logisticregression']
        self.detector=detector;self.encoder=detector.encoder;self.torch=self.encoder.torch
        self.weight=self.torch.tensor(head.coef_[0,:6912]/scaler.scale_[:6912],dtype=self.torch.float32)
        for parameter in self.encoder.model.parameters():parameter.requires_grad_(False)

    def _tokens(self,fbank):
        return self.encoder.tokens_from_fbank(fbank)

    def explain(self,audio,steps=4):
        torch=self.torch
        x=np.asarray(audio,dtype=np.float32)
        x=x/max(float(np.max(np.abs(x))),1e-7)
        with torch.no_grad():
            original=self.encoder.model.preprocess(torch.tensor(x[None]))
            baseline=self.encoder.model.preprocess(torch.zeros_like(torch.tensor(x[None])))
        alpha=torch.arange(1,steps+1,dtype=torch.float32).view(-1,1,1)/steps
        with torch.enable_grad():
            fbank=(baseline+alpha*(original-baseline)).detach().requires_grad_(True)
            tokens=self._tokens(fbank)
            frequency=tokens.reshape(steps,-1,8,tokens.shape[-1]).mean(dim=1)
            features=torch.cat((frequency.flatten(1),tokens.std(dim=1)),dim=1)
            objective=(features*self.weight).sum()
            gradient=torch.autograd.grad(objective,fbank)[0].mean(dim=0)
            attribution=(gradient*(original-baseline)[0]).clamp(min=0).detach().cpu().numpy()
            embedding=features[-1].detach().cpu().numpy()
        if not np.isfinite(attribution).all():raise ValueError('Invalid semantic attribution')
        attribution=gaussian_filter(attribution,(1,1))
        scale=max(float(np.quantile(attribution,.98)),1e-9)
        mask=np.clip(attribution/scale,0,1).astype(np.float32)
        matrix=np.r_[embedding,acoustic_features(audio)].reshape(1,-1)
        estimates=self.detector.estimate_features(matrix)
        return mask,self.detector.verdict_from_scores(estimates['classes'][0],fault_score=float(estimates['fault'][0]))

class SemanticSpatialMap:
    def __init__(self):
        from joint_localization import JointSpatialFrontEnd
        self.front=JointSpatialFrontEnd()

    def response(self,raw,mask,recent_seconds=None):
        from joint_localization import FS,FFT,HOP
        _,times,spectrum=stft(raw.astype(np.float32),fs=FS,nperseg=FFT,noverlap=FFT-HOP,axis=0)
        spectrum=spectrum.transpose(0,2,1)
        spatial=spectrum[self.front.reliable]
        magnitude=np.abs(spatial);phase=spatial/np.maximum(magnitude,1e-9)
        scan=np.abs(np.einsum('ftm,fam->fta',phase,self.front.steering[self.front.reliable],optimize=True))**2/16
        power=np.mean(magnitude**2,axis=2);coherence=scan.max(axis=2)
        frequencies=np.fft.rfftfreq(FFT,1/FS)[self.front.reliable]
        centers=.0125+.01*np.arange(mask.shape[0])
        interpolator=RegularGridInterpolator((centers,mel_centers()),mask,bounds_error=False,fill_value=0)
        points=np.stack(np.meshgrid(times,frequencies,indexing='ij'),axis=-1)
        semantic=interpolator(points).T
        base=np.sqrt(np.sqrt(power))*np.maximum(coherence-.65,0)
        base*=power>=max(float(power.max())*1e-4,1e-12)
        if recent_seconds is not None:base*=times[None,:]>=len(raw)/FS-recent_seconds
        def response(weights):
            total=max(float(weights.sum()),1e-12)
            return np.einsum('ft,fta->a',weights,scan,optimize=True)/total
        return response(base*semantic),response(base*(1-semantic))

def choose_semantic_directions(target,complement,beta=0.,relative=.4,minimum_contrast=.01):
    from joint_localization import ANGLES,angle_distance
    localized=gaussian_filter1d(target,1,mode='wrap')
    score=localized-beta*gaussian_filter1d(complement,1,mode='wrap')
    peaks=np.flatnonzero((localized>=np.roll(localized,1))&(localized>=np.roll(localized,-1)))
    baseline=float(np.median(score))
    span=float(score[peaks].max()-baseline) if len(peaks) else 0.
    if span<minimum_contrast:return []
    selected=[]
    for i in sorted(peaks,key=lambda i:score[i],reverse=True):
        if score[i]<baseline+relative*span:continue
        if all(angle_distance(ANGLES[i],old['angle'])>=40 for old in selected):
            selected.append(dict(angle=int(ANGLES[i]),support=float((score[i]-baseline)/span),verified=False))
    return selected

class SemanticFaultLocalizer:
    def __init__(self,detector,profile):
        import joblib
        from pathlib import Path
        from models.industrial_joint import model_key
        if isinstance(profile,(str,Path)):profile=joblib.load(profile)
        if profile['model_key']!=model_key(detector):raise ValueError('Semantic spatial profile does not match classifier')
        self.detector=detector;self.profile=profile
        self.explainer=FaultSaliency(detector);self.spatial=SemanticSpatialMap()

    def analyze(self,raw):
        mono=resample_poly(raw[:,0],1,3)
        verdict=self.detector.classify_samples(mono)
        if not verdict['is_fault']:return dict(global_verdict=verdict,directions=[])
        mask,verdict=self.explainer.explain(mono,steps=self.profile['steps'])
        target,other=self.spatial.response(raw,mask,self.profile.get('recent_seconds'))
        rows=choose_semantic_directions(target,other,beta=self.profile['beta'],relative=self.profile['relative'],
                                        minimum_contrast=self.profile['minimum_contrast'])
        for row in rows:row.update(is_fault=True,label='unknown_anomaly',score=verdict['score'])
        return dict(global_verdict=verdict,directions=rows)


class SemanticCaponMap(SemanticSpatialMap):
    """Class-weighted covariance resolves concurrent persistent arrivals."""
    def response(self,raw,mask,recent_seconds=None):
        from joint_localization import FS,FFT,HOP
        _,times,spectrum=stft(raw.astype(np.float32),fs=FS,nperseg=FFT,noverlap=FFT-HOP,axis=0)
        spectrum=spectrum.transpose(0,2,1)
        spatial=spectrum[self.front.reliable]
        power=np.mean(np.abs(spatial)**2,axis=2)
        frequencies=np.fft.rfftfreq(FFT,1/FS)[self.front.reliable]
        interpolator=RegularGridInterpolator((.0125+.01*np.arange(mask.shape[0]),mel_centers()),mask,
                                             bounds_error=False,fill_value=0)
        semantic=interpolator(np.stack(np.meshgrid(times,frequencies,indexing='ij'),axis=-1)).T
        usable=(power>=max(float(power.max())*1e-4,1e-12)).astype(float)
        if recent_seconds is not None:usable*=times[None,:]>=len(raw)/FS-recent_seconds
        steering=self.front.steering[self.front.reliable]
        def response(weights):
            weights=weights*usable
            mass=weights.sum(axis=1)
            covariance=np.einsum('ft,ftm,ftn->fmn',weights,spatial,spatial.conj(),optimize=True)/np.maximum(mass[:,None,None],1e-9)
            loading=np.maximum(covariance.trace(axis1=1,axis2=2).real*.005,1e-10)
            inverse=np.linalg.inv(covariance+loading[:,None,None]*np.eye(4))
            denominator=np.einsum('fam,fmn,fan->fa',steering,inverse,steering.conj(),optimize=True).real
            mapped=1/np.maximum(denominator,1e-10)
            mapped/=np.maximum(mapped.max(axis=1,keepdims=True),1e-12)
            confidence=np.sqrt(np.sqrt((power*weights).mean(axis=1)))*mass/max(1,len(times))
            return np.sum(mapped*confidence[:,None],axis=0)/max(float(confidence.sum()),1e-12)
        return response(semantic),response(1-semantic)
