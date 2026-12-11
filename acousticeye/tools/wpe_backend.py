"""Bounded adapter to released NARA-WPE 0.0.11; no device or file I/O.

Filters are learned on synchronized microphones and applied jointly before
source separation. A warm update uses the previous residual to initialize the
power estimate; all prediction and solve operations are upstream functions.
"""
from dataclasses import dataclass,asdict
import importlib.metadata
import time
import numpy as np
from ssspy_backend import analysis,synthesis


@dataclass(frozen=True)
class WpeConfig:
    taps:int=10
    delay:int=3
    iterations:int=3
    frequency_chunk:int=64

    def __post_init__(self):
        for name,low,high in (('taps',1,20),('delay',1,10),('iterations',1,10),('frequency_chunk',1,256)):
            value=getattr(self,name)
            if type(value) is not int or not low<=value<=high:raise ValueError('Invalid WPE '+name)


def _input(samples,fft_size,hop):
    x=np.asarray(samples,dtype=float)
    if x.ndim!=2 or x.shape[1]!=4 or len(x)<fft_size or not np.isfinite(x).all():
        raise ValueError('WPE requires finite synchronized four-channel samples')
    if fft_size not in (1024,2048,4096) or hop!=fft_size//4:raise ValueError('Invalid WPE analysis window')
    return x


def fit(samples,fft_size=2048,hop=512,config=None,previous=None,progress=None):
    """Return same-length dereverberated PCM, prediction coefficients and audit."""
    if importlib.metadata.version('nara_wpe')!='0.0.11':raise RuntimeError('Requires nara_wpe==0.0.11')
    from nara_wpe.wpe import (build_y_tilde,get_power_inverse,get_filter_matrix_v7,
                              perform_filter_operation_v5)
    cfg=config or WpeConfig();x=_input(samples,fft_size,hop)
    X,window=analysis(x,fft_size,hop);Y=X.transpose(1,2,0)
    shape=(Y.shape[0],cfg.taps*4,4)
    if previous is not None:
        previous=np.asarray(previous)
        if previous.shape!=shape or not np.isfinite(previous).all():raise ValueError('Invalid previous WPE coefficients')
    start=time.perf_counter();G=np.zeros(shape,dtype=complex);D=np.zeros_like(Y)
    for f in range(0,len(Y),cfg.frequency_chunk):
        if progress:progress()
        y=Y[f:f+cfg.frequency_chunk]
        # Completely empty bins need no predictor; the stable solver is not a
        # source of synthesized audio in digital silence.
        if not np.any(y):continue
        delayed=build_y_tilde(y,cfg.taps,cfg.delay)
        residual=y if previous is None else perform_filter_operation_v5(y,delayed,previous[f:f+len(y)])
        for _ in range(cfg.iterations):
            inverse_power=get_power_inverse(residual)
            g=get_filter_matrix_v7(y,delayed,inverse_power)
            residual=perform_filter_operation_v5(y,delayed,g)
        G[f:f+len(y)]=g;D[f:f+len(y)]=residual
    if not np.isfinite(G).all() or not np.isfinite(D).all():raise RuntimeError('Nonfinite WPE prediction')
    result=synthesis(D.transpose(2,0,1),window,len(x),hop)
    return result,G,dict(method='nara_wpe',version='0.0.11',config=asdict(cfg),
        warm_started=previous is not None,processing_seconds=time.perf_counter()-start,
        delayed_context_samples=(cfg.delay+cfg.taps-1)*hop,
        removed_to_input_rms_db=float(20*np.log10(max(np.std(x-result),1e-12)/max(np.std(x),1e-12))))


def apply(samples,coefficients,fft_size=2048,hop=512,config=None):
    """Apply the learned predictor using upstream's exact tap/delay convention."""
    from nara_wpe.wpe import build_y_tilde,perform_filter_operation_v5
    cfg=config or WpeConfig();x=_input(samples,fft_size,hop)
    X,window=analysis(x,fft_size,hop);Y=X.transpose(1,2,0)
    G=np.asarray(coefficients)
    if G.shape!=(len(Y),cfg.taps*4,4) or not np.isfinite(G).all():raise ValueError('Invalid WPE coefficients')
    D=np.empty_like(Y)
    for f in range(0,len(Y),cfg.frequency_chunk):
        y=Y[f:f+cfg.frequency_chunk]
        D[f:f+len(y)]=perform_filter_operation_v5(y,build_y_tilde(y,cfg.taps,cfg.delay),G[f:f+len(y)])
    result=synthesis(D.transpose(2,0,1),window,len(x),hop)
    if not np.isfinite(result).all():raise RuntimeError('Nonfinite WPE output')
    return result
