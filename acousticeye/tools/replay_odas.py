"""Run the actual ODAS executable against a completed four-channel recording."""
import argparse
import json
from pathlib import Path
import subprocess
import time
import wave

import numpy as np
from odas_config import ROOT,FS,HOP,LATENCY,file_config


def parse_json_stream(path):
    text=Path(path).read_text();decoder=json.JSONDecoder();offset=0;items=[]
    while offset<len(text):
        while offset<len(text) and text[offset].isspace():offset+=1
        if offset==len(text):break
        item,end=decoder.raw_decode(text,offset);items.append(item);offset=end
    return items


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input',required=True,type=Path)
    ap.add_argument('--output',required=True,type=Path)
    ap.add_argument('--mode',choices=('dds','dgss'),default='dgss')
    args=ap.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    with wave.open(str(args.input)) as handle:
        if (handle.getframerate(),handle.getnchannels(),handle.getsampwidth())!=(FS,4,2):
            raise ValueError('Require four-channel 48 kHz PCM16 WAV')
        samples=handle.getnframes();raw=np.frombuffer(handle.readframes(samples),'<i2').reshape(-1,4)
    # Account for analysis delay, an incomplete final hop and the final overlap.
    tail=HOP*2+(-len(raw))%HOP
    raw=np.pad(raw,((0,tail),(0,0)))
    source=out/'input.raw';source.write_bytes(raw.astype('<i2').tobytes())
    config=out/'odas.cfg';config.write_text(file_config(out,source,args.mode))
    binary=ROOT/'build_odas/bin/odaslive.exe';started=time.perf_counter()
    with (out/'odas.log').open('wb') as log:
        result=subprocess.run([str(binary),'-c',str(config),'-s'],stdout=log,stderr=subprocess.STDOUT,timeout=180)
    if result.returncode:raise RuntimeError('ODAS failed; inspect '+str(out/'odas.log'))
    tracks=parse_json_stream(out/'tracks.json')
    report=dict(engine='introlab/odas',engine_commit=json.loads((ROOT/'native/odas/upstream.lock.json').read_text())['commit'],
                separation=args.mode,input_samples=samples,input_seconds=samples/FS,processing_seconds=time.perf_counter()-started,
                track_frames=len(tracks),algorithmic_latency_samples=LATENCY,sources={})
    for kind in ('separated','postfiltered'):
        data=np.fromfile(out/(kind+'.raw'),dtype='<i2').reshape(-1,2)
        # Measured complete analysis/synthesis delay; preserve the input clock.
        aligned=data[LATENCY:LATENCY+samples]
        if len(aligned)!=samples:raise RuntimeError('ODAS returned insufficient samples')
        for slot in range(2):
            path=out/('%s_slot_%d.wav'%(kind,slot+1))
            with wave.open(str(path),'wb') as handle:
                handle.setnchannels(1);handle.setsampwidth(2);handle.setframerate(FS)
                handle.writeframes(aligned[:,slot].astype('<i2').tobytes())
            report['sources'][kind+'_slot_'+str(slot+1)]=dict(clipped_fraction=float(np.mean(abs(aligned[:,slot].astype(float))>=32767)),
                rms_dbfs=float(20*np.log10(max(np.sqrt(np.mean((aligned[:,slot]/32768.)**2)),1e-12))))
    ids={}
    for item in tracks:
        for slot,src in enumerate(item['src']):
            if src['id']:
                row=ids.setdefault(str(src['id']),dict(slot=slot+1,first_frame=item['timeStamp'],last_frame=item['timeStamp'],frames=0,active_frames=0,angles=[]))
                row['last_frame']=item['timeStamp'];row['frames']+=1;row['active_frames']+=int(src['activity']>.5)
                row['angles'].append(float(np.rad2deg(np.arctan2(src['y'],src['x']))%360))
    report['tracks']={}
    for key,value in ids.items():
        angles=value.pop('angles');value['angle_p05_p50_p95']=np.percentile(angles,[5,50,95]).tolist();report['tracks'][key]=value
    (out/'report.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
