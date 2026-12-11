"""Minimum-change spatial constraints for a learned four-microphone separator.

SRP directions change the filters, rather than only annotating their outputs.
Measured source responses are preserved. A calibrated geometric interferer
response is reduced subject to change, conditioning and amplification limits.
This does not prove preservation of an unknown true target transfer function.
"""
from dataclasses import dataclass,asdict
import time
import numpy as np
from ssspy_backend import FS,POSITIONS,analysis,steering


@dataclass(frozen=True)
class GuidanceConfig:
    loading:float=.02
    max_change_power_ratio:float=.3
    max_norm:float=8.
    max_norm_growth:float=2.
    min_frequency_hz:float=250.
    max_frequency_hz:float=4000.
    min_angle_separation:float=45.

    def __post_init__(self):
        for name in self.__dataclass_fields__:
            value=getattr(self,name)
            if type(value) not in (int,float) or not np.isfinite(value):raise ValueError('Invalid guidance '+name)
        if not .001<=self.loading<=.2 or not .01<=self.max_change_power_ratio<=1:raise ValueError('Invalid guidance regularization/change bound')
        if not 1<=self.max_norm<=16 or not 1<=self.max_norm_growth<=4:raise ValueError('Invalid guidance amplification bound')
        if not 100<=self.min_frequency_hz<self.max_frequency_hz<=8000:raise ValueError('Invalid guidance band')
        if not 30<=self.min_angle_separation<=120:raise ValueError('Invalid guidance angular separation')


def constrain(raw,processed,filters,angles,fft_size=2048,hop=512,config=None):
    """Return effective F and audit; y=F@x uses unconjugated row coefficients."""
    cfg=config or GuidanceConfig();start=time.perf_counter()
    raw=np.asarray(raw,dtype=float);processed=np.asarray(processed,dtype=float);base=np.asarray(filters,dtype=complex)
    if len(angles)!=2:raise ValueError('Two component direction slots required')
    available=np.array([a is not None for a in angles])
    directions=np.asarray([0. if a is None else a for a in angles],dtype=float)
    if raw.shape!=processed.shape or raw.ndim!=2 or raw.shape[1]!=4 or len(raw)<fft_size:
        raise ValueError('Require same-length raw and processed four-channel context')
    if not np.isfinite(raw).all() or not np.isfinite(processed).all() or not np.isfinite(base).all():raise ValueError('Nonfinite spatial input')
    if base.shape!=(fft_size//2+1,2,4) or directions.shape!=(2,) or not np.isfinite(directions).all():raise ValueError('Invalid spatial filter/directions')
    report=dict(method='srp_guided_minimum_change_lcmv',config=asdict(cfg),directions_deg=[float(directions[k]) if available[k] else None for k in range(2)],applied=False)
    if not available.any():return base.copy(),dict(report,reason='no_interferer_direction')
    if available.all() and abs((directions[0]-directions[1]+180)%360-180)<cfg.min_angle_separation:
        return base.copy(),dict(report,reason='directions_too_close')
    if not np.any(base) or not np.any(processed):return base.copy(),dict(report,reason='no_separated_energy')
    X,_=analysis(raw,fft_size,hop);D,_=analysis(processed,fft_size,hop)
    n=len(X);freq=np.fft.rfftfreq(fft_size,1/FS)
    R=np.einsum('tfm,tfn->fmn',D,D.conj())/n
    Rraw=np.einsum('tfm,tfn->fmn',X,X.conj())/n
    cross=np.einsum('tfm,tfn->fmn',D,X.conj())/n
    raw_loading=cfg.loading*np.maximum(np.trace(Rraw,axis1=1,axis2=2).real/4,1e-12)
    # WPE changes the microphone-domain transfer. Calibrate the geometric prior
    # through the context's raw-to-processed linear map, never blindly applying
    # raw steering vectors to dereverberated microphones.
    mapping=cross@np.linalg.inv(Rraw+raw_loading[:,None,None]*np.eye(4))
    geometric=mapping@steering(freq,POSITIONS,directions)
    measured=np.linalg.pinv(base,rcond=1e-7)
    Rinv=np.linalg.inv(R+cfg.loading*np.maximum(np.trace(R,axis1=1,axis2=2).real/4,1e-12)[:,None,None]*np.eye(4))
    output=base.copy();audit=[];all_alpha=[]
    band=(freq>=cfg.min_frequency_hz)&(freq<=cfg.max_frequency_hz)
    for k in range(2):
        if not available[1-k]:
            audit.append(dict(applied_frequencies=0,reason='missing_interferer_direction',max_learned_response_change=0.,max_alpha=0.))
            continue
        # Preserve both learned source responses; add suppression toward the
        # other source's SRP direction. Their desired values inherit the baseline
        # complex gain/phase instead of silently renormalizing source amplitude.
        C=np.concatenate((measured,geometric[:,:,[1-k]]),axis=2)
        C/=np.maximum(np.linalg.norm(C,axis=1,keepdims=True),1e-12)
        old=np.einsum('fm,fmn->fn',base[:,k],C)
        desired=old.copy();desired[:,-1]=0
        inverse_C=Rinv@C;gram=C.conj().transpose(0,2,1)@inverse_C
        correction=np.einsum('fn,fnm->fm',desired-old,
            np.linalg.pinv(gram,rcond=1e-5,hermitian=True)@inverse_C.conj().transpose(0,2,1))
        full=base[:,k]+correction
        residual=np.einsum('fm,fmn->fn',full-base[:,k],measured)
        stable=np.max(abs(residual),axis=1)<=1e-5
        norm=np.linalg.norm(full,axis=1)
        bounded=norm<=np.minimum(cfg.max_norm,np.maximum(cfg.max_norm_growth*np.linalg.norm(base[:,k],axis=1),2.))
        old_power=np.einsum('fm,fmn,fn->f',base[:,k],R,base[:,k].conj()).real
        change_power=np.maximum(np.einsum('fm,fmn,fn->f',correction,R,correction.conj()).real,0)
        alpha=np.minimum(1.,np.sqrt(cfg.max_change_power_ratio*np.maximum(old_power,1e-12)/np.maximum(change_power,1e-12)))
        alpha*=band&stable&bounded&np.isfinite(correction).all(axis=1)
        # Taper isolated spectral changes while preserving all learned responses.
        alpha=np.minimum(alpha,np.convolve(np.pad(alpha,(1,1)),np.ones(3)/3,mode='valid'))
        output[:,k]+=alpha[:,None]*correction;all_alpha.append(alpha)
        after=np.einsum('fm,fm->f',output[:,k],geometric[:,:,1-k])
        before=np.einsum('fm,fm->f',base[:,k],geometric[:,:,1-k])
        used=alpha>1e-6
        response_error=np.einsum('fm,fmn->fn',output[:,k]-base[:,k],measured)
        audit.append(dict(applied_frequencies=int(used.sum()),
            max_learned_response_change=float(abs(response_error).max()),
            max_alpha=float(alpha.max()),mean_alpha=float(alpha[used].mean()) if np.any(used) else 0.,
            modelled_interferer_response_change_median_db=float(np.median(20*np.log10(np.maximum(abs(after[used]),1e-12)/np.maximum(abs(before[used]),1e-12)))) if np.any(used) else None))
    if not np.isfinite(output).all():raise RuntimeError('Nonfinite constrained spatial filter')
    report.update(applied=any(r['applied_frequencies'] for r in audit),sources=audit,
        processing_seconds=time.perf_counter()-start,
        guarantee='estimated_learned_response_preservation_only_not_true_target_quality',
        response_metric='calibrated_model_response_not_measured_real_world_SIR')
    return output,report


def align_frequencies(raw,processed,filters,angles,fft_size=2048,hop=512):
    """Spatial-prior frequency permutation alignment; no magnitude rescaling.

The RTF is regressed against raw microphones, so WPE-domain phase changes are
not misread as raw acoustic direction changes. Uncertain bins stay unchanged.
"""
    start=time.perf_counter();base=np.asarray(filters,dtype=complex)
    raw=np.asarray(raw,dtype=float);processed=np.asarray(processed,dtype=float);angles=np.asarray(angles,dtype=float)
    if raw.shape!=processed.shape or raw.ndim!=2 or raw.shape[1]!=4 or len(raw)<fft_size:
        raise ValueError('Require synchronized raw and processed four-channel context')
    if base.shape!=(fft_size//2+1,2,4) or angles.shape!=(2,):raise ValueError('Invalid alignment filter/directions')
    if not all(np.isfinite(x).all() for x in (raw,processed,base,angles)):raise ValueError('Nonfinite alignment input')
    audit=dict(method='srp_guided_frequency_permutation_alignment',applied=False,directions_deg=angles.tolist())
    if abs((angles[0]-angles[1]+180)%360-180)<45:return base.copy(),dict(audit,reason='directions_too_close')
    X,_=analysis(raw,fft_size,hop);D,_=analysis(processed,fft_size,hop)
    Y=np.einsum('fkm,tfm->tfk',base,D)
    YY=np.einsum('tfk,tfl->fkl',Y,Y.conj());XY=np.einsum('tfm,tfk->fmk',X,Y.conj())
    A=XY@np.linalg.pinv(YY,rcond=1e-6,hermitian=True)
    freq=np.fft.rfftfreq(fft_size,1/FS);geometry=steering(freq,POSITIONS,angles)
    scores=np.zeros((len(freq),2,2))
    for a in range(4):
        for b in range(a):
            phase=A[:,a]*A[:,b].conj();phase/=np.maximum(abs(phase),1e-15)
            expected=geometry[:,a]*geometry[:,b].conj();expected/=np.maximum(abs(expected),1e-15)
            scores+=(phase.conj()[:,:,None]*expected[:,None,:]).real/6
    advantage=scores[:,0,1]+scores[:,1,0]-scores[:,0,0]-scores[:,1,1]
    band=(freq>=250)&(freq<=4000)
    # Eigenvalues are well-defined even in digital silence; avoid an SVD
    # condition estimate turning a silent bin into warnings or an arbitrary ID.
    eigen=np.linalg.eigvalsh(YY);condition=eigen[:,-1]/np.maximum(eigen[:,0],1e-20)
    swap=band&(advantage>.1)&(scores[:,0,1]>.6)&(scores[:,1,0]>.6)&(condition<1e4)&(eigen[:,0]>1e-12)
    fraction=float(swap.sum()/max(band.sum(),1))
    power=np.sum(abs(Y)**2,axis=0)
    energy_fraction=np.sum(power[swap],axis=0)/np.maximum(np.sum(power,axis=0),1e-20)
    audit.update(candidate_bins=int(swap.sum()),candidate_band_fraction=fraction,candidate_energy_fractions=energy_fraction.tolist())
    if fraction>.25 or np.max(energy_fraction)>.35:
        return base.copy(),dict(audit,reason='excessive_reassignment_not_trusted')
    output=base.copy();output[swap]=base[swap,::-1]
    audit.update(applied=bool(swap.any()),reassigned_bins=int(swap.sum()),reassigned_hz=freq[swap].tolist(),
        processing_seconds=time.perf_counter()-start,reason=None if swap.any() else 'no_reliable_permutation_error',
        response_metric='spatial_phase_consistency_not_real_world_SIR')
    return output,audit
