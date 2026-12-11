"""Normal-only industrial reference model for previously unseen anomaly types."""
from pathlib import Path
import numpy as np,joblib
from sklearn.neighbors import NearestNeighbors
from models.industrial_neural import AudioSetEncoder
from models.industrial_adapted import acoustic_features

class NormalMemory:
    def __init__(self,payload):
        self.payload=payload
        self.reference=payload['reference']
        self.neighbors=NearestNeighbors(n_neighbors=3,n_jobs=2).fit(self.reference)

    def scores(self,features):
        projected=self.payload['projection'].transform(features)
        distances,indexes=self.neighbors.kneighbors(projected)
        return np.mean(distances/np.maximum(self.payload['density'][indexes],1e-6),axis=1)

    @classmethod
    def load(cls,path):
        payload=joblib.load(path)
        if payload['schema']!='acousticeye.normal-memory.v1':raise ValueError('Unsupported normal memory')
        return cls(payload)
