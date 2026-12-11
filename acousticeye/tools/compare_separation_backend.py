"""Compare the optional GitHub ssspy backend against a completed live recording.

Reads saved files only. It never connects to ESP32 or starts a receiver.
"""
import argparse
import ctypes
from dataclasses import asdict
import json
from pathlib import Path
import sys
import wave

import numpy as np
from threadpoolctl import threadpool_limits

from ssspy_backend import FS,SsspyConfig,separate_block


def read_wav(path,channels):
    with wave.open(str(path)) as handle:
        if (handle.getframerate(),handle.getnchannels(),handle.getsampwidth())!=(FS,channels,2):
            raise ValueError('Expected 48 kHz PCM16 with %d channels: %s'%(channels,path))
        return np.frombuffer(handle.readframes(handle.getnframes()),'<i2').reshape(-1,channels)/32768.


def write_wav(path,audio):
    with wave.open(str(path),'wb') as handle:
        handle.setnchannels(1);handle.setsampwidth(2);handle.setframerate(FS)
        handle.writeframes(np.round(np.clip(audio,-1,32767/32768)*32768).astype('<i2').tobytes())


def circular_median(angles):
    angles=np.asarray(angles)
    center=np.angle(np.mean(np.exp(1j*np.deg2rad(angles))))*180/np.pi
    return float((center+np.median((angles-center+180)%360-180))%360)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--session',required=True,type=Path)
    ap.add_argument('--start',required=True,type=float)
    ap.add_argument('--seconds',type=float,default=8)
    ap.add_argument('--sources',nargs='+',type=int,required=True)
    ap.add_argument('--output',required=True,type=Path)
    ap.add_argument('--block-seconds',type=float,default=2)
    ap.add_argument('--iterations',type=int,default=8)
    ap.add_argument('--rtf-policy',choices=('guarded','learned'),default='guarded',
                    help='learned is experimental and may distort spatially ambiguous stationary sounds')
    args=ap.parse_args()
    if not 1<=len(args.sources)<=3 or len(set(args.sources))!=len(args.sources):
        ap.error('Choose one to three distinct source IDs')
    if not 0<args.seconds<=60 or not .5<=args.block_seconds<=4:
        ap.error('Compare up to 60 seconds; block size .5..4 seconds')
    if sys.platform=='win32':
        kernel=ctypes.WinDLL('kernel32',use_last_error=True)
        kernel.GetCurrentProcess.restype=ctypes.c_void_p
        kernel.SetPriorityClass.argtypes=[ctypes.c_void_p,ctypes.c_uint32]
        if not kernel.SetPriorityClass(kernel.GetCurrentProcess(),0x4000):raise ctypes.WinError(ctypes.get_last_error())
    folder=args.session.resolve()
    records=[]
    for path in folder.glob('events*.jsonl'):
        records.extend(json.loads(line) for line in path.read_text(encoding='utf-8').splitlines())
    if not any(r.get('event')=='end' for r in records):
        raise ValueError('Recording is still open; do not process it yet')
    metadata=json.loads((folder/'raw_context/recent.json').read_text(encoding='utf-8'))
    if metadata['missing_samples']:
        raise ValueError('Raw cache has missing samples; choose a gap-free capture')
    raw=read_wav(folder/'raw_context/recent.wav',4)
    raw_start=metadata['start_sample'];raw_end=raw_start+len(raw)
    start=round(args.start*FS);end=start+round(args.seconds*FS)
    if not raw_start<=start<end<=raw_end:raise ValueError('Comparison outside saved raw cache')
    audio_rows={key:sorted((r for r in records if r.get('event')=='audio' and r['source_id']==key),
                           key=lambda r:r['sample']) for key in args.sources}
    original=np.zeros((end-start,len(args.sources)))
    for column,key in enumerate(args.sources):
        covered=np.zeros(end-start,dtype=bool)
        for path in (folder/'sound_events').glob('source_%03d_*.json'%key):
            part=json.loads(path.read_text(encoding='utf-8'))
            a,b=max(start,part['start_sample']),min(end,part['end_sample'])
            if b<=a:continue
            data=read_wav(path.with_suffix('.wav'),1)[:,0]
            original[a-start:b-start,column]=data[a-part['start_sample']:b-part['start_sample']]
            covered[a-start:b-start]=True
        if not np.all(covered):raise ValueError('Source %d is not continuously recorded in this interval'%key)
    config=SsspyConfig(iterations=args.iterations,rtf_policy=args.rtf_policy)
    candidate=np.zeros_like(original);norm=np.zeros(end-start)
    context=round(.125*FS);block=round(args.block_seconds*FS)
    report=dict(input_session=str(folder),input_window_s=[start/FS,end/FS],source_ids=args.sources,
                backend=asdict(config),normal_receiver_modified=False,candidate_deployed=False,
                validation='Listening and independent source references still required.',blocks=[])
    with threadpool_limits(limits=1):
        for core_start in range(start,end,block):
            core_end=min(core_start+block,end)
            a,b=max(raw_start,core_start-context),min(raw_end,core_end+context)
            directions=[]
            for key in args.sources:
                rows=[r for r in audio_rows[key] if a<=r['sample']<b]
                if not rows:raise ValueError('No GCC direction data for source %d'%key)
                directions.append(circular_median([r['direction_deg'] for r in rows]))
            enhanced,info=separate_block(raw[a-raw_start:b-raw_start],directions,config)
            info.update(input_start_sample=a,input_end_sample=b,source_ids=args.sources)
            report['blocks'].append(info)
            blend=np.ones(b-a)
            left=core_start-a;right=b-core_end
            if left:blend[:left]=np.linspace(0,.5,left,endpoint=False)
            if right:blend[-right:]=np.linspace(.5,0,right,endpoint=False)
            # A 250 ms overlap is shared equally: ramp through the core edge too.
            lead=min(context,core_end-core_start)
            blend[left:left+lead]=np.linspace(.5,1,lead,endpoint=False)
            trail=min(context,core_end-core_start)
            blend[core_end-a-trail:core_end-a]=np.linspace(1,.5,trail,endpoint=False)
            left_index,right_index=max(a,start),min(b,end)
            candidate[left_index-start:right_index-start]+=enhanced[left_index-a:right_index-a]*blend[left_index-a:right_index-a,None]
            norm[left_index-start:right_index-start]+=blend[left_index-a:right_index-a]
            print('processed %.2f..%.2fs, %.2fs CPU wall'%(core_start/FS,core_end/FS,info['processing_seconds']),flush=True)
    if not np.all(norm>0):raise RuntimeError('Uncovered output samples')
    candidate/=norm[:,None]
    output=args.output.resolve();output.mkdir(parents=True,exist_ok=True)
    report['sources']={}
    for column,key in enumerate(args.sources):
        old,new=original[:,column],candidate[:,column]
        gain=float(np.sqrt(np.mean(old**2))/max(np.sqrt(np.mean(new**2)),1e-12))
        preview=np.concatenate((old,np.zeros(round(.3*FS)),new*gain))
        peak=float(np.max(abs(preview)))
        common_gain=min(1.,.95/max(peak,1e-15))
        preview*=common_gain
        write_wav(output/('source_%03d_original.wav'%key),old)
        write_wav(output/('source_%03d_ssspy.wav'%key),new)
        write_wav(output/('source_%03d_ab.wav'%key),preview)
        report['sources'][key]=dict(original_rms_dbfs=float(20*np.log10(max(np.sqrt(np.mean(old**2)),1e-12))),
            candidate_rms_dbfs=float(20*np.log10(max(np.sqrt(np.mean(new**2)),1e-12))),
            candidate_clipped_fraction=float(np.mean(abs(new)>=32767/32768)),
            preview_candidate_gain=gain,preview_common_gain=common_gain)
    report['processing_seconds']=sum(r['processing_seconds'] for r in report['blocks'])
    report['processing_to_audio_ratio']=report['processing_seconds']/args.seconds
    report['ab_layout_s']=[args.seconds,.3,args.seconds]
    report['output_samples']=len(candidate)
    (output/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
