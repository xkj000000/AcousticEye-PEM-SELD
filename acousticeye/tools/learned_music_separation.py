"""Offline experiments using upstream ILRMA, preserving the original sample clock.

Learns demixing from synchronized microphones. No speech/vocal classifier,
fixed-location calibration, independent loudness normalization or live I/O.
"""
import argparse
from dataclasses import dataclass, asdict
from datetime import datetime
import importlib.metadata
import json
from pathlib import Path
import time
import wave

import numpy as np
from ssspy_backend import FS, analysis, synthesis
from spatial_postfilter import SpatialGateConfig, spatial_postfilter


@dataclass(frozen=True)
class LearnedConfig:
    fft_size: int = 2048
    hop: int = 512
    bases: int = 8
    iterations: int = 60
    seed: int = 0
    numerical_floor: float = 1e-6
    direction_gate: SpatialGateConfig | None = None

    def __post_init__(self):
        if self.fft_size not in (1024,2048,4096) or self.hop!=self.fft_size//4:
            raise ValueError('Use FFT1024/2048/4096 with quarter-window hop')
        if type(self.bases) is not int or type(self.iterations) is not int or not 2<=self.bases<=32 or not 1<=self.iterations<=300:
            raise ValueError('Invalid NMF basis count or iteration count')
        if not np.isfinite(self.numerical_floor) or not 1e-8<=self.numerical_floor<=1e-3:
            raise ValueError('Numerical floor must be 1e-8..1e-3')
        if self.direction_gate is not None and not isinstance(self.direction_gate, SpatialGateConfig):
            raise ValueError('Invalid spatial gate settings')


def separate(samples, config=None, progress=None, return_filters=False, previous=None, return_state=False):
    """Return two reference-microphone source images and metadata.

    The four-channel signal is projected to its two dominant spatial dimensions,
    not two selected microphones. Projection back is to the actual right mic.
    A whole-file fit is an offline upper bound, not a moving-source live engine.
    """
    from ssspy.bss.ilrma import GaussILRMA
    config=config or LearnedConfig()
    if importlib.metadata.version('ssspy')!='0.2.0':raise RuntimeError('Requires ssspy==0.2.0')
    samples=np.asarray(samples,dtype=float)
    if samples.ndim!=2 or samples.shape[1]!=4 or not np.isfinite(samples).all():
        raise ValueError('Require finite synchronized four-channel PCM')
    if len(samples)<config.fft_size:raise ValueError('Input shorter than one window')
    metadata=dict(method='ssspy_gauss_ilrma',library_version='0.2.0',adapter_version=2,config=asdict(config),
        scope='offline_whole_recording_fit',channels_used=4,spatial_dimensions=2,
        reference_microphone=0,fixed_position_calibration=False,source_semantics='unassigned',
        movement_validation='not_validated_time_invariant_whole_file_fit',online=False,
        sample_rate=FS,input_samples=len(samples))
    if not np.any(samples):
        result=(np.zeros((len(samples),2)),dict(metadata,processing_seconds=0.))
        if return_state:return result+(np.zeros((config.fft_size//2+1,2,4),complex),None)
        return result+(np.zeros((config.fft_size//2+1,2,4),complex),) if return_filters else result
    started=time.perf_counter()
    X,window=analysis(samples,config.fft_size,config.hop)
    # F x microphone x time; retain both source dimensions, including all mics.
    XF=X.transpose(1,2,0)
    covariance=XF@XF.conj().transpose(0,2,1)/XF.shape[-1]
    values,vectors=np.linalg.eigh(covariance)
    values=values[:,-2:][:,::-1];vectors=vectors[:,:,-2:][:,:,::-1]
    second_spatial_power_fraction=float(np.sum(np.maximum(values[:,1],0))/max(np.sum(values[:,0]),1e-20))
    if second_spatial_power_fraction<1e-10:
        raise ValueError('No second spatial dimension: identical microphone channels cannot separate two sources')
    metadata['second_spatial_power_fraction']=second_spatial_power_fraction
    scales=np.sqrt(np.maximum(values,np.maximum(values[:,:1],1e-20)*1e-8))
    whitening=vectors.conj().transpose(0,2,1)/scales[:,:,None]
    Z=whitening@XF
    def callback(model):
        if progress is not None:progress(max(0,len(model.loss)-1),config.iterations)
    model=GaussILRMA(n_basis=config.bases,spatial_algorithm='IP',scale_restoration=False,
        record_loss=True,rng=np.random.default_rng(config.seed),
        flooring_fn=lambda x:np.maximum(x,config.numerical_floor),callbacks=callback)
    initial={}
    if previous is not None:
        if previous['basis'].shape!=(2,config.fft_size//2+1,config.bases):raise ValueError('Incompatible previous model')
        initial['demix_filter']=previous['raw_demixer']@(vectors*scales[:,None,:])
        initial['basis']=previous['basis']
    Y=model(Z.transpose(1,0,2),n_iter=config.iterations,**initial)
    W=model.demix_filter
    # Reconstruct scale at a real microphone, not a whitened pseudo microphone.
    inverse=np.linalg.inv(W)
    mixing=(vectors*scales[:,None,:])@inverse
    reference=mixing[:,0,:]
    Y=Y.transpose(1,0,2)*reference[:,:,None]
    filters=reference[:,:,None]*(W@whitening)
    if not np.isfinite(Y).all():raise RuntimeError('Nonfinite separated spectrum')
    Y=Y.transpose(2,0,1)
    if config.direction_gate is not None:
        Y = spatial_postfilter(X, Y, filters, config.direction_gate)
    Y[:,0]=Y[:,0].real;Y[:,-1]=Y[:,-1].real
    result=synthesis(Y,window,len(samples),config.hop)
    if not np.isfinite(result).all():raise RuntimeError('Nonfinite output')
    residual=samples[:,0]-result.sum(axis=1)
    metadata.update(processing_seconds=time.perf_counter()-started,
        loss_initial=float(model.loss[0]),loss_final=float(model.loss[-1]),
        output_rms_dbfs=(20*np.log10(np.maximum(np.std(result,axis=0),1e-12))).tolist(),
        output_correlation=float(np.corrcoef(result.T)[0,1]),
        reference_reconstruction_residual_db=float(20*np.log10(max(np.std(residual),1e-12)/max(np.std(samples[:,0]),1e-12))),
        filter_norm_p50_p95_max=np.percentile(np.linalg.norm(filters,axis=2),[50,95,100]).tolist(),
        clipped_fraction=np.mean(abs(result)>=32767/32768,axis=0).tolist())
    metadata['warm_started']=previous is not None
    if return_state:
        return result,metadata,filters,dict(raw_demixer=W@whitening,basis=model.basis.copy())
    return (result,metadata,filters) if return_filters else (result,metadata)


def apply_filters(samples, filters, config):
    """Apply a learned frequency-dependent demixer, preserving length and gain.

    This is useful for extending a validated interval in a stationary recording;
    it does not implement moving-source adaptation.
    """
    samples=np.asarray(samples,dtype=float);filters=np.asarray(filters)
    if samples.ndim!=2 or samples.shape[1]!=4 or not np.isfinite(samples).all():
        raise ValueError('Require finite four-channel PCM')
    if filters.shape!=(config.fft_size//2+1,2,4) or not np.isfinite(filters).all():
        raise ValueError('Invalid learned filters')
    X,window=analysis(samples,config.fft_size,config.hop)
    Y=np.einsum('fkm,tfm->tfk',filters,X)
    if config.direction_gate is not None:
        Y = spatial_postfilter(X, Y, filters, config.direction_gate)
    Y[:,0]=Y[:,0].real;Y[:,-1]=Y[:,-1].real
    result=synthesis(Y,window,len(samples),config.hop)
    if not np.isfinite(result).all():raise RuntimeError('Nonfinite filter output')
    return result


def write_pcm(path, audio, gain=1.):
    with wave.open(str(path),'wb') as handle:
        handle.setnchannels(1);handle.setsampwidth(2);handle.setframerate(FS)
        handle.writeframes(np.round(np.clip(audio*gain,-1,32767/32768)*32768).astype('<i2').tobytes())


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input',type=Path,required=True)
    destinations=ap.add_mutually_exclusive_group(required=True)
    destinations.add_argument('--output',type=Path)
    destinations.add_argument('--output-root',type=Path)
    ap.add_argument('--fft',type=int,default=2048);ap.add_argument('--bases',type=int,default=8)
    ap.add_argument('--iterations',type=int,default=60);ap.add_argument('--seconds',type=float)
    ap.add_argument('--offset',type=float,default=0);ap.add_argument('--seed',type=int,default=0)
    ap.add_argument('--direction-gate', action='store_true', help='Suppress spatially confirmed leakage')
    ap.add_argument('--gate-dominance-db', type=float, default=SpatialGateConfig.dominance_db)
    ap.add_argument('--gate-minimum-gain', type=float, default=.25, help='Set to 0 to close confirmed interference bins')
    ap.add_argument('--fit-start',type=float,default=0)
    ap.add_argument('--fit-seconds',type=float,help='Learn on this interval, then apply to the whole stationary input')
    args=ap.parse_args()
    if args.output_root:
        args.output=args.output_root/(datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'_'+args.input.stem)
    with wave.open(str(args.input)) as handle:
        if (handle.getframerate(),handle.getnchannels(),handle.getsampwidth())!=(FS,4,2):
            ap.error('Require 48 kHz PCM16 four-channel WAV')
        handle.setpos(round(args.offset*FS))
        raw=np.frombuffer(handle.readframes(round(args.seconds*FS) if args.seconds else handle.getnframes()),'<i2').reshape(-1,4)/32768.
    from threadpoolctl import threadpool_limits
    print('ILRMA offline fit: %.2f seconds, four microphones; %d iterations. '%(len(raw)/FS,args.iterations)+
          'The live receiver is not controlled.',flush=True)
    def progress(iteration,total):
        if iteration%10==0 or iteration==total:print('[ILRMA] %d/%d'%(iteration,total),flush=True)
    with threadpool_limits(limits=1):
        gate = SpatialGateConfig(args.gate_dominance_db, args.gate_minimum_gain) if args.direction_gate else None
        config=LearnedConfig(args.fft,args.fft//4,args.bases,args.iterations,args.seed,direction_gate=gate)
        begin=round(args.fit_start*FS)
        end=min(len(raw),begin+round(args.fit_seconds*FS)) if args.fit_seconds else len(raw)
        if not 0<=begin<end:ap.error('Invalid learning interval')
        output,report,filters=separate(raw[begin:end],config,progress,return_filters=True)
        if begin!=0 or end!=len(raw):
            started=time.perf_counter();output=apply_filters(raw,filters,config)
            for key in ('output_rms_dbfs','output_correlation','reference_reconstruction_residual_db','clipped_fraction'):
                report['fit_'+key]=report.pop(key)
            report.update(scope='offline_stationary_interval_fit',fit_start_s=begin/FS,fit_end_s=end/FS,
                fit_samples=end-begin,input_samples=len(raw),apply_seconds=time.perf_counter()-started,
                output_rms_dbfs=(20*np.log10(np.maximum(np.std(output,axis=0),1e-12))).tolist(),
                output_correlation=float(np.corrcoef(output.T)[0,1]),
                reference_reconstruction_residual_db=float(20*np.log10(max(np.std(raw[:,0]-output.sum(axis=1)),1e-12)/max(np.std(raw[:,0]),1e-12))),
                clipped_fraction=np.mean(abs(output)>=32767/32768,axis=0).tolist())
    args.output.mkdir(parents=True,exist_ok=True)
    for k in range(2):write_pcm(args.output/('source_%d.wav'%(k+1)),output[:,k])
    np.savez_compressed(args.output/'filters.npz',filters=filters)
    report.update(input=str(args.input.resolve()),offset_seconds=args.offset)
    sidecar=args.input.with_suffix('.json')
    if sidecar.exists():
        try:
            context=json.loads(sidecar.read_text(encoding='utf-8'))
            if type(context.get('start_sample')) is int:
                report['capture_start_sample']=context['start_sample']+round(args.offset*FS)
                report['input_missing_samples']=context.get('missing_samples')
        except (ValueError,OSError):pass
    (args.output/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
