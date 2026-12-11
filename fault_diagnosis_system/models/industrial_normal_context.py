"""Shared normal-reference contrast features; no fault template or device-specific classifier."""
import numpy as np
from sklearn.base import BaseEstimator,TransformerMixin
from sklearn.preprocessing import StandardScaler,normalize
from sklearn.decomposition import PCA
from scipy.special import expit,logit

class NormalContext(BaseEstimator,TransformerMixin):
    def __init__(self,dimensions=128,whiten=False,include_query=False,global_model=None,identity_guided=False):
        self.dimensions=dimensions;self.whiten=whiten;self.include_query=include_query;self.global_model=global_model;self.identity_guided=identity_guided

    @staticmethod
    def distances(a,b):
        return np.sqrt(np.maximum((a*a).sum(axis=1)[:,None]+(b*b).sum(axis=1)[None,:]-2*a@b.T,0))

    def fit_reference(self,train,reference,groups):
        self.n_features_in_=train.shape[1]
        self.scaler_=StandardScaler().fit(np.concatenate((train,reference)))
        self.projection_=PCA(n_components=self.dimensions,whiten=self.whiten,svd_solver='randomized',random_state=77319)
        self.projection_.fit(self.scaler_.transform(np.concatenate((train,reference))))
        self.reference_=normalize(self.projection_.transform(self.scaler_.transform(reference))).astype(np.float32)
        self.identity_reference_=normalize(reference[:,:6144].reshape(len(reference),8,768).mean(axis=1)).astype(np.float32)
        family=lambda group:'/'.join(group.split('/')[:2]) if group.startswith('mimii/') else group.split('/')[0]
        self.reference_families_=np.asarray([family(g) for g in groups])
        self.family_names_=tuple(sorted(set(self.reference_families_)))
        self.reference_groups_=np.asarray(groups)
        self.group_names_=tuple(sorted(set(groups)))
        distance=self.distances(self.reference_,self.reference_);np.fill_diagonal(distance,np.inf)
        self.density_=np.maximum(np.partition(distance,4,axis=1)[:,:5].mean(axis=1),1e-4)
        self.group_scales_=[]
        for group in self.group_names_:
            selected=np.flatnonzero(self.reference_groups_==group)
            inside=distance[np.ix_(selected,selected)]
            nearest=np.min(inside,axis=1)
            nearest=nearest[np.isfinite(nearest)]
            self.group_scales_.append(max(float(np.median(nearest)) if len(nearest) else float(np.median(self.density_)),1e-4))
        return self

    def fit(self,X,y=None):raise RuntimeError('Use fit_reference with independently selected normal references')

    def transform(self,X):
        z=normalize(self.projection_.transform(self.scaler_.transform(X))).astype(np.float32)
        distance=self.distances(z,self.reference_)
        candidates=distance.copy()
        if self.identity_guided:
            identity=normalize(X[:,:6144].reshape(len(X),8,768).mean(axis=1)).astype(np.float32)
            identity_distance=self.distances(identity,self.identity_reference_)
            family_distance=np.column_stack([np.partition(identity_distance[:,self.reference_families_==family],1,axis=1)[:,:2].mean(axis=1)
                                              for family in self.family_names_])
            family=self.family_names_
            selected=np.asarray(family)[family_distance.argmin(axis=1)]
            candidates=np.where(self.reference_families_[None,:]==selected[:,None],candidates,np.inf)
        indexes=np.argpartition(candidates,4,axis=1)[:,:5]
        chosen=np.take_along_axis(distance,indexes,axis=1)
        nearest=self.reference_[indexes].mean(axis=1)
        difference=z-nearest
        relative=chosen/np.maximum(self.density_[indexes],1e-4)
        groups=np.column_stack([np.min(distance[:,self.reference_groups_==group],axis=1)/scale
                     for group,scale in zip(self.group_names_,self.group_scales_)])
        if hasattr(self.global_model,'predict_proba'):prior=self.global_model.predict_proba(X)[:,1]
        else:prior=expit(self.global_model.decision_function(X))
        pieces=[np.abs(difference),chosen,relative,np.clip(groups,0,20),logit(np.clip(prior,1e-4,1-1e-4))[:,None]]
        if self.include_query:pieces[:0]=[z,nearest,difference]
        return np.concatenate(pieces,axis=1).astype(np.float32)
