"""Moving-direction LCMV with explicit target-response constraints.

Preserve the measured target direction, null the other tracked directions,
flatten the target beam locally, and use covariance to reduce the remaining
spatial interference. No source identity is inferred from musical content.
"""
from dataclasses import dataclass
import math
import time
import numpy as np

FS,HOP=48000,256


@dataclass
class DirectionalConfig:
    mode: str = 'geometric'
    wiener_enabled: bool = False
    fft_size: int = 1024
    covariance_seconds: float = .3
    loading: float = .2
    max_weight_norm: float = 8
    flat_target: bool = True

    def __post_init__(self):
        if self.mode not in ('geometric','constrained'):
            raise ValueError('directional mode must be geometric/constrained')
        if type(self.wiener_enabled) is not bool:
            raise ValueError('wiener_enabled must be boolean')
        if self.fft_size not in (512,1024,2048) or type(self.fft_size) is not int:
            raise ValueError('directional FFT must be 512/1024/2048')
        for name in ('covariance_seconds','loading','max_weight_norm'):
            value=getattr(self,name)
            if type(value) not in (int,float) or not math.isfinite(value) or value<=0:
                raise ValueError(name+' must be positive and finite')
        if not .02<=self.covariance_seconds<=2 or not .01<=self.loading<=1:
            raise ValueError('spatial covariance/loading out of bounds')
        if not 1<=self.max_weight_norm<=16 or type(self.flat_target) is not bool:
            raise ValueError('invalid spatial norm limit/flat-target setting')


def constrained_weights(covariance,freq,positions,angles,loading=.2,max_norm=8,flat=True):
    """Return conjugated steering weights (frequency,microphone,source)."""
    channels=len(positions);sources=len(angles)
    if not sources:return np.zeros((len(freq),channels,0),complex)
    radians=np.deg2rad(angles)
    delays=-positions@np.stack((np.cos(radians),np.sin(radians)))/343
    A=np.exp(-2j*np.pi*freq[:,None,None]*delays[None,:,:])
    power=np.maximum(np.trace(covariance,axis1=1,axis2=2).real/channels,1e-12)
    R=covariance+loading*power[:,None,None]*np.eye(channels)
    all_constraints=A
    if flat and sources<channels:
        tangent=positions@np.stack((-np.sin(radians),np.cos(radians)))
        derivative=2j*np.pi*freq[:,None,None]*tangent[None,:,:]/343*A
        derivative/=np.maximum(np.linalg.norm(derivative,axis=1,keepdims=True),1e-20)
        all_constraints=np.concatenate((A,derivative),axis=2)
    all_inverse=np.linalg.solve(R,all_constraints)
    output=[]
    for source in range(sources):
        columns=list(range(sources))+([sources+source] if flat and sources<channels else [])
        C=all_constraints[:,:,columns]
        inverse_C=all_inverse[:,:,columns]
        gram=C.conj().transpose(0,2,1)@inverse_C
        desired=np.zeros(C.shape[-1]);desired[source]=1
        weights=(inverse_C@np.linalg.pinv(gram,rcond=1e-7,hermitian=True)@desired[:,None])[...,0]
        response=np.sum(weights.conj()*A[:,:,source],axis=1)
        reliable=abs(response)>.01
        weights[reliable]/=response[reliable,None].conj()
        # Blend toward delay-and-sum to bound gain while keeping target gain 1.
        direct=A[:,:,source]/channels
        weights[~reliable]=direct[~reliable]
        difference=weights-direct
        qa=np.sum(abs(difference)**2,axis=1)
        qb=2*np.sum(direct.conj()*difference,axis=1).real
        qc=np.sum(abs(direct)**2,axis=1)-max_norm**2
        blend=np.clip((-qb+np.sqrt(np.maximum(qb*qb-4*qa*qc,0)))/np.maximum(2*qa,1e-20),0,1)
        weights=direct+blend[:,None]*difference
        output.append(weights)
    return np.stack(output,axis=2)


class RobustDirectionalFilter:
    def __init__(self,positions,config=None):
        self.config=config or DirectionalConfig(mode='constrained')
        self.positions=np.asarray(positions)
        self.freq=np.fft.rfftfreq(self.config.fft_size,1/FS)
        self.window=np.sqrt(.5-.5*np.cos(2*np.pi*np.arange(self.config.fft_size)/self.config.fft_size))
        self.synthesis=self.window/(self.config.fft_size/(2*HOP))
        self.history=np.zeros((self.config.fft_size-HOP,len(positions)))
        self.covariance=None;self.clean=0;self.current=None;self.current_keys=()
        self.error=None;self.updates=0;self.last_fit_seconds=0

    def transform(self,samples,index,valid=True):
        block=np.concatenate((self.history,samples))
        self.history=block[HOP:].copy()
        self.clean=self.clean+HOP if valid else 0
        spectrum=np.fft.rfft(block*self.window[:,None],axis=0)
        if valid and self.clean>=self.config.fft_size:
            instant=spectrum[:,:,None]*spectrum[:,None,:].conj()
            alpha=np.exp(-HOP/(FS*self.config.covariance_seconds))
            self.covariance=(instant if self.covariance is None else
                             alpha*self.covariance+(1-alpha)*instant)
        return spectrum

    def weights(self,spectrum,keys,angles,valid=True):
        started=time.perf_counter()
        covariance=self.covariance
        if covariance is None:
            covariance=np.broadcast_to(np.eye(len(self.positions)),(len(self.freq),len(self.positions),len(self.positions)))
        weights=constrained_weights(covariance,self.freq,self.positions,angles,
            self.config.loading,self.config.max_weight_norm,self.config.flat_target)
        self.current=weights.conj().transpose(0,2,1).copy()
        self.current_keys=tuple(keys);self.updates+=1
        self.last_fit_seconds=time.perf_counter()-started
        return weights,self.covariance is not None

    def close(self):pass


class TrackedDirectionBeamformer(RobustDirectionalFilter):
    """Geometric null steering with a bounded filter norm."""

    def __init__(self, positions):
        super().__init__(positions, DirectionalConfig(mode='constrained', max_weight_norm=3, flat_target=False))
        self.covariance = np.broadcast_to(np.eye(len(positions)),
                                         (len(self.freq), len(positions), len(positions)))
        self.angles = np.empty(0)
        self.cached = None

    def transform(self, samples, index, valid=True):
        return super().transform(samples, index, valid=False)

    def weights(self, spectrum, keys, angles, valid=True):
        angles = np.asarray(angles)
        if tuple(keys) != self.current_keys or np.any(abs((angles-self.angles+180) % 360-180) >= 2):
            self.cached = constrained_weights(self.covariance, self.freq, self.positions, angles,
                                              max_norm=self.config.max_weight_norm, flat=False)
            self.current = self.cached.conj().transpose(0, 2, 1)
            self.current_keys, self.angles = tuple(keys), angles
        return self.cached, True
