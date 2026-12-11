"""Class support and normal-reference scores from the shared acoustic features."""
from pathlib import Path
import numpy as np


class IndustrialSupport:
    def __init__(self, path=None):
        path=path or Path(__file__).with_name('industrial_support_v1.npz')
        with np.load(path,allow_pickle=False) as file:
            self.mean=file['mean']
            self.scale=file['scale']
            self.vectors=file['vectors']
            self.labels=file['labels']
            self.radii=file['radii']
            self.classes=file['classes'].tolist()
        if (self.vectors.ndim!=2 or self.vectors.shape[1]!=224 or self.mean.shape!=(224,)
                or self.scale.shape!=(224,) or np.any(self.scale<=0) or not np.isfinite(self.vectors).all()):
            raise ValueError('工业诊断支持数据无效')

    def evaluate(self, vector):
        distances=np.mean((self.vectors-(vector-self.mean)/self.scale)**2,axis=1)
        closest=np.argsort(distances)[:5]
        votes=np.bincount(self.labels[closest],minlength=len(self.classes))
        label=int(votes.argmax())
        supported=float(distances[closest[0]])<=float(self.radii[label])
        healthy=float(np.min(distances[self.labels==0]))
        anomaly=healthy/max(float(self.radii[0]),1e-9)
        return dict(label=self.classes[label] if supported else 'unknown',
                    supported=supported,agreement=float(votes[label]/len(closest)),
                    distance=float(distances[closest[0]]),normal_distance_ratio=anomaly,
                    normal_reference='public-aircompressor-healthy')
