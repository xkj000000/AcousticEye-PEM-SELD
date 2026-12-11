"""Optional direction-guided source separation using released ssspy 0.2.0.

GCC-PHAT supplies the current directions. The upstream cACGMM learns spatial
statistics from the current multichannel block; RTF-MVDR uses those statistics
instead of relying only on ideal microphone delays. No semantic audio model or
fixed-position acoustic calibration is used. This module never opens a device.
"""
from dataclasses import dataclass
import importlib.metadata
import time

import numpy as np

FS = 48000
POSITIONS = np.array([[.025, 0], [-.025, 0], [0, .025], [0, -.025]])


@dataclass(frozen=True)
class SsspyConfig:
    fft_size: int = 2048
    hop: int = 512
    iterations: int = 8
    loading: float = .01
    max_weight_norm: float = 8.
    rtf_policy: str = 'guarded'

    def __post_init__(self):
        if self.fft_size not in (1024,2048,4096) or self.hop != self.fft_size//4:
            raise ValueError('Use FFT 1024/2048/4096 with quarter-window hop')
        if type(self.iterations) is not int or not 1 <= self.iterations <= 40:
            raise ValueError('iterations must be 1..40')
        if not np.isfinite(self.loading) or not .001 <= self.loading <= .2:
            raise ValueError('loading must be .001..0.2')
        if not np.isfinite(self.max_weight_norm) or not 1 <= self.max_weight_norm <= 16:
            raise ValueError('max_weight_norm must be 1..16')
        if self.rtf_policy not in ('guarded','learned'):
            raise ValueError('rtf_policy must be guarded/learned')


def analysis(samples, fft_size, hop):
    window = np.sqrt(.5-.5*np.cos(2*np.pi*np.arange(fft_size)/fft_size))
    padded = np.pad(samples, ((fft_size-hop,fft_size),(0,0)))
    blocks = np.lib.stride_tricks.sliding_window_view(padded,fft_size,axis=0)[::hop]
    return np.fft.rfft(blocks*window,axis=2).transpose(0,2,1), window


def synthesis(spectrum, window, length, hop):
    frames = np.fft.irfft(spectrum,n=len(window),axis=1)*window[None,:,None]
    output = np.zeros(((len(frames)-1)*hop+len(window),spectrum.shape[2]))
    norm = np.zeros(len(output))
    for index,frame in enumerate(frames):
        start=index*hop
        output[start:start+len(window)] += frame
        norm[start:start+len(window)] += window**2
    output /= np.maximum(norm[:,None],1e-15)
    start=len(window)-hop
    return output[start:start+length]


def steering(freq, positions, angles):
    radians=np.deg2rad(angles)
    delay=-positions@np.stack((np.cos(radians),np.sin(radians)))/343
    return np.exp(-2j*np.pi*freq[:,None,None]*delay[None,:,:])


def fit_spatial_model(spectrum, angles, config, positions=POSITIONS):
    from ssspy.bss.cacgmm import CACGMM

    version=importlib.metadata.version('ssspy')
    if version != '0.2.0':
        raise RuntimeError('Validated backend requires ssspy==0.2.0; found '+version)
    freq=np.fft.rfftfreq(config.fft_size,1/FS)
    A=steering(freq,positions,angles)
    channels=len(positions)
    initial=np.einsum('fmk,fnk->kfmn',A,A.conj())+.15*np.eye(channels)
    initial=np.concatenate((initial,np.broadcast_to(np.eye(channels),(1,len(freq),channels,channels))))
    initial /= np.trace(initial,axis1=2,axis2=3).real[:,:,None,None]
    priors=np.array([.9/len(angles)]*len(angles)+[.1])
    initialized=False

    def initialize(model):
        nonlocal initialized
        if not initialized:
            # Upstream runs callbacks once before EM. Only initialize its public
            # model attributes; the EM updates remain the released implementation.
            model.covariance=initial.copy()
            model.mixing=np.broadcast_to(priors[:,None],(len(priors),len(freq))).copy()
            initialized=True

    model=CACGMM(n_sources=len(angles)+1,permutation_alignment=False,record_loss=False,
                 callbacks=initialize,flooring_fn=lambda x:np.maximum(x,1e-6),
                 rng=np.random.default_rng(0))
    model(spectrum.transpose(2,1,0),n_iter=config.iterations)
    if not np.all(np.isfinite(model.posterior)):
        raise RuntimeError('Spatial model returned nonfinite probabilities')
    # A stationary Gaussian mixture is not necessarily identifiable by spatial
    # clustering. Compare the learned mixture likelihood with a single spatial
    # distribution before trusting its learned transfer vectors (BIC penalty).
    raw_cov=np.einsum('tfm,tfn->fmn',spectrum,spectrum.conj())/len(spectrum)
    # Compare likelihood in the dominant source subspace. Tiny residual
    # eigenvalues from redundant microphones otherwise reward overfitting the
    # numerical noise floor rather than identifying distinct sound sources.
    quality_channels=min(channels,max(2,len(angles)))
    _,projection=np.linalg.eigh(raw_cov)
    projection=projection[:,:,-quality_channels:]
    projected=np.einsum('fmd,tfm->ftd',projection.conj(),spectrum)
    Z=projected/np.maximum(np.linalg.norm(projected,axis=2,keepdims=True),1e-15)
    raw_cov=projection.conj().transpose(0,2,1)@raw_cov@projection
    raw_cov/=np.maximum(np.trace(raw_cov,axis1=1,axis2=2).real[:,None,None],1e-15)
    raw_cov+=1e-6*np.eye(quality_channels)
    single_q=np.einsum('ftm,fmn,ftn->ft',Z.conj(),np.linalg.inv(raw_cov),Z).real
    single_log=-np.linalg.slogdet(raw_cov)[1][:,None]-quality_channels*np.log(np.maximum(single_q,1e-15))
    quality_cov=projection.conj().transpose(0,2,1)[None,:,:,:]@model.covariance@projection[None,:,:,:]
    quality_cov/=np.maximum(np.trace(quality_cov,axis1=2,axis2=3).real[:,:,None,None],1e-15)
    quality_cov+=1e-6*np.eye(quality_channels)
    inverse=np.linalg.inv(quality_cov)
    q=np.einsum('ftm,kfmn,ftn->kft',Z.conj(),inverse,Z).real
    log_component=np.log(np.maximum(model.mixing,1e-15))[:,:,None]-np.linalg.slogdet(quality_cov)[1][:,:,None]-quality_channels*np.log(np.maximum(q,1e-15))
    maximum=log_component.max(axis=0)
    mixture_log=maximum+np.log(np.sum(np.exp(log_component-maximum[None,:,:]),axis=0))
    improvement=np.mean(mixture_log-single_log,axis=1)
    frames=spectrum.shape[0]
    penalty=.5*len(angles)*channels**2*np.log(frames)/frames
    support=np.clip((improvement-penalty)/max(penalty,.05),0,1)
    support=np.convolve(np.pad(support,(1,1),mode='edge'),np.ones(3)/3,mode='valid')
    return model.posterior,support


def rtf_mvdr(spectrum, masks, angles, config, positions=POSITIONS, support=None):
    freq=np.fft.rfftfreq(config.fft_size,1/FS)
    A=steering(freq,positions,angles)
    # Geometric fallback preserves the target and suppresses other specified
    # directions when the mixture offers insufficient evidence to learn an RTF.
    gram=A.conj().transpose(0,2,1)@A
    geometric=A@np.linalg.pinv(gram,rcond=1e-7,hermitian=True)
    geometric*=A[:,0,:].conj()[:,None,:]
    channels=len(positions)
    result=[];filters=[]
    for source in range(len(angles)):
        target_mask=masks[source]**2
        noise_mask=(1-masks[source])**2
        target=np.einsum('ft,tfm,tfn->fmn',target_mask,spectrum,spectrum.conj())
        target /= np.maximum(np.sum(target_mask,axis=1)[:,None,None],1e-15)
        noise=np.einsum('ft,tfm,tfn->fmn',noise_mask,spectrum,spectrum.conj())
        noise /= np.maximum(np.sum(noise_mask,axis=1)[:,None,None],1e-15)
        power=np.maximum(np.trace(noise,axis1=1,axis2=2).real/channels,1e-12)
        noise += config.loading*power[:,None,None]*np.eye(channels)
        values,vectors=np.linalg.eigh(noise)
        values=np.maximum(values,1e-15)
        root=(vectors*np.sqrt(values)[:,None,:])@vectors.conj().transpose(0,2,1)
        inverse_root=(vectors/np.sqrt(values)[:,None,:])@vectors.conj().transpose(0,2,1)
        whitened=inverse_root@target@inverse_root
        _,basis=np.linalg.eigh(whitened)
        transfer=np.einsum('fmn,fn->fm',root,basis[:,:,-1])
        good=abs(transfer[:,0])>.01*np.linalg.norm(transfer,axis=1)
        transfer[good] /= transfer[good,0,None]
        fallback=A[:,:,source]/A[:,0,source,None]
        transfer[~good]=fallback[~good]
        weight=np.linalg.solve(noise,transfer[...,None])[...,0]
        weight /= np.maximum(np.sum(transfer.conj()*weight,axis=1).real[:,None],1e-15)
        # Bound amplification without attenuating the learned target response.
        direct=transfer/np.maximum(np.sum(abs(transfer)**2,axis=1)[:,None],1e-15)
        difference=weight-direct
        qa=np.sum(abs(difference)**2,axis=1)
        qb=2*np.sum(direct.conj()*difference,axis=1).real
        qc=np.sum(abs(direct)**2,axis=1)-config.max_weight_norm**2
        blend=np.clip((-qb+np.sqrt(np.maximum(qb*qb-4*qa*qc,0)))/np.maximum(2*qa,1e-20),0,1)
        weight=direct+blend[:,None]*difference
        if support is not None:
            prior=geometric[:,:,source]
            weight=support[:,None]*weight+(1-support[:,None])*prior
            # The geometric inverse can be ill-conditioned at very low frequency.
            # Fall back to reference-normalized delay-and-sum to cap amplification.
            ideal=A[:,:,source]/A[:,0,source,None]
            stable=ideal/np.sum(abs(ideal)**2,axis=1)[:,None]
            difference=weight-stable
            qa=np.sum(abs(difference)**2,axis=1)
            qb=2*np.sum(stable.conj()*difference,axis=1).real
            qc=np.sum(abs(stable)**2,axis=1)-config.max_weight_norm**2
            blend=np.clip((-qb+np.sqrt(np.maximum(qb*qb-4*qa*qc,0)))/np.maximum(2*qa,1e-20),0,1)
            weight=stable+blend[:,None]*difference
        result.append(np.einsum('fm,tfm->tf',weight.conj(),spectrum))
        filters.append(weight)
    return np.stack(result,axis=2),np.stack(filters,axis=2)


def separate_block(samples, angles, config=None):
    """Return same-length (sample,source) audio and processing metadata.

    Buffered block processing, not a drop-in frame callback. The caller must
    supply GCC directions for this block and must account for buffering latency.
    """
    config=config or SsspyConfig()
    samples=np.asarray(samples,dtype=float)
    angles=np.asarray(angles,dtype=float)
    if samples.ndim!=2 or samples.shape[1]!=4 or not np.all(np.isfinite(samples)):
        raise ValueError('Expected finite four-channel float PCM')
    if angles.ndim!=1 or len(angles)>3 or not np.all(np.isfinite(angles)):
        raise ValueError('Expected up to three finite GCC directions')
    metadata=dict(method='gcc_guided_ssspy_cacgmm_rtf_mvdr',backend_version='0.2.0',
                  adapter_version=1,upstream_project='https://github.com/tky823/ssspy',
                  sample_rate=FS,fft_size=config.fft_size,iterations=config.iterations,
                  calibration='current_block_only',rtf_policy=config.rtf_policy,directions_deg=angles.tolist(),
                  processing_seconds=0.,buffered_audio_seconds=len(samples)/FS)
    if not len(angles) or not len(samples):
        return np.zeros((len(samples),len(angles))),metadata
    if len(samples)<config.fft_size:
        raise ValueError('Block shorter than one FFT window')
    if not np.any(samples):
        return np.zeros((len(samples),len(angles))),metadata
    started=time.perf_counter()
    X,window=analysis(samples,config.fft_size,config.hop)
    masks,support=fit_spatial_model(X,angles,config)
    applied_support=support if config.rtf_policy=='guarded' else np.ones_like(support)
    Y,filters=rtf_mvdr(X,masks,angles,config,support=applied_support)
    Y[:,0]=Y[:,0].real;Y[:,-1]=Y[:,-1].real
    output=synthesis(Y,window,len(samples),config.hop)
    if not np.all(np.isfinite(output)):
        raise RuntimeError('Spatial backend returned nonfinite audio')
    metadata.update(processing_seconds=time.perf_counter()-started,
        max_weight_norm=float(np.max(np.linalg.norm(filters,axis=1))),
        mask_mean=np.mean(masks,axis=(1,2)).tolist(),
        learned_rtf_support_mean=float(np.mean(support)),
        applied_learned_rtf_fraction=float(np.mean(applied_support)),
        clipped_fraction=np.mean(abs(output)>=32767/32768,axis=0).tolist())
    return output,metadata
