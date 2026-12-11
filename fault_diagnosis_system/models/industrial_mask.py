"""A shared BEATs backbone with a supervised fault TF mask decoder."""
import numpy as np
import torch
from torch import nn
from scipy.signal import resample_poly
from scipy.ndimage import gaussian_filter
from models.industrial_adapted import acoustic_features
from models.industrial_semantic import SemanticSpatialMap,SemanticCaponMap,choose_semantic_directions

def patches(fbank):
    batch=len(fbank)
    return fbank[:,:192,:].reshape(batch,12,16,8,16).transpose(0,1,3,2,4).reshape(batch,96,256)

def patch_features(tokens,fbank):
    coordinates=np.broadcast_to(np.tile(np.eye(8,dtype=np.float32),(12,1)),(len(tokens),96,8))
    return np.concatenate((tokens,patches(fbank),coordinates),axis=2).astype(np.float32)

def unpatch(mask):
    matrix=mask.reshape(12,8,16,16).transpose(0,2,1,3).reshape(192,128)
    matrix=np.concatenate((matrix,np.repeat(matrix[-1:],6,axis=0)),axis=0)
    return np.clip(gaussian_filter(matrix,(1,1)),0,1)

class FaultMaskDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.network=nn.Sequential(nn.LayerNorm(1032),nn.Linear(1032,128),nn.GELU(),nn.Linear(128,256))
    def forward(self,x):return self.network(x)

class LearnedFaultSpatial:
    def __init__(self,detector,profile=None):
        self.detector=detector
        self.profile=profile or detector.payload['spatial_profile']
        self.decoder=FaultMaskDecoder().eval()
        self.decoder.load_state_dict({key:torch.from_numpy(value) for key,value in detector.payload['mask_state'].items()})
        self.spatial=SemanticSpatialMap();self.capon=SemanticCaponMap()

    def semantic_features(self,raw):
        mono=resample_poly(raw[:,0],1,3)
        _,tokens,fbank,pooled=next(self.detector.encoder.token_batches([mono]))
        features=patch_features(tokens,fbank).reshape(-1,1032)
        with torch.inference_mode():
            prediction=torch.sigmoid(self.decoder(torch.from_numpy(features))).numpy()
        mask=unpatch(prediction)
        matrix=np.r_[pooled[0],acoustic_features(mono)].reshape(1,-1)
        result=self.detector.estimate_features(matrix)
        verdict=self.detector.verdict_from_scores(result['classes'][0],fault_score=float(result['fault'][0]))
        return verdict,mask

    def evidence(self,raw):
        verdict,mask=self.semantic_features(raw)
        spatial=self.capon if self.profile.get('spatial_method')=='capon' else self.spatial
        floor=self.profile.get('mask_floor',0.)
        focused=np.clip((mask-floor)/max(1-floor,1e-6),0,1)**self.profile.get('mask_power',1.)
        target,other=spatial.response(raw,focused,self.profile.get('recent_seconds'))
        return verdict,target,other,float(np.quantile(mask,.95))

    def analyze(self,raw):
        verdict,target,other,strength=self.evidence(raw)
        rows=choose_semantic_directions(target,other,self.profile['beta'],self.profile['relative'],
                                       self.profile['minimum_contrast']) if verdict['is_fault'] and strength>=self.profile.get('minimum_mask_strength',0.) else []
        for row in rows:row.update(is_fault=True,label='unknown_anomaly',score=verdict['score'])
        return dict(global_verdict=verdict,directions=rows,mask_strength=strength)
