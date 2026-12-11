"""Bounded 2-second preview files, written outside the acquisition thread."""
from collections import deque
import json
from pathlib import Path
import threading
import time
import wave
import numpy as np

FS=48000
PREVIEW_INTERVAL=.5


class AudioPreview:
    def __init__(self,folder,engine,storage=None):
        self.folder=Path(folder)/'.monitor';self.folder.mkdir(parents=True,exist_ok=True)
        self.engine=engine;self.storage=storage;self.lock=threading.Lock();self.stop=threading.Event()
        self.buffers={};self.updated={};self.revisions={};self.published={};self.retired=set();self.owners=set();self.error=None
        self.thread=threading.Thread(target=self._run,daemon=True,name='spectrum-preview');self.thread.start()

    def append(self,name,index,audio,metadata=None):
        data=np.asarray(audio,dtype=np.float32)
        with self.lock:
            ring=self.buffers.setdefault(name,deque());ring.append((index,data.copy(),metadata or {}))
            self.updated[name]=time.monotonic()
            self.revisions[name]=self.revisions.get(name,0)+1
            while ring and ring[0][0]+len(ring[0][1])<=index+len(data)-2*FS:ring.popleft()

    def retire(self,name):
        with self.lock:
            for records in (self.buffers,self.updated,self.revisions):
                records.pop(name,None)
            self.retired.add(name)

    def _register(self,name):
        if not self.storage or name in self.owners:return
        p=self.folder/name
        self.storage.register('preview:'+self.storage.session_key(self.folder.parent)+':'+name,self.folder.parent,'metadata',
            [p,p.with_suffix(p.suffix+'.tmp')],active=True)
        self.owners.add(name)

    def publish(self,closed=False):
        with self.lock:
            for name in self.retired:self.published.pop(name,None)
            self.retired.clear()
            snapshots={key:(list(ring),self.revisions[key],self.updated[key])
                for key,ring in self.buffers.items() if ring and self.published.get(key,{}).get('revision')!=self.revisions[key]}
        for name,(rows,revision,updated) in snapshots.items():
            self._register(name);audio=np.concatenate([x for _,x,_ in rows]);start=rows[0][0]
            if len(audio)>2*FS:start+=len(audio)-2*FS;audio=audio[-2*FS:]
            p=self.folder/name;tmp=p.with_suffix(p.suffix+'.tmp')
            try:
                with wave.open(str(tmp),'wb') as handle:
                    handle.setnchannels(audio.shape[1] if audio.ndim==2 else 1);handle.setsampwidth(2);handle.setframerate(FS)
                    handle.writeframes(np.round(np.clip(audio,-1,32767/32768)*32768).astype('<i2').tobytes())
                tmp.replace(p)
            except PermissionError:continue
            quality={}
            if name=='raw_preview.wav' and audio.ndim==2 and audio.shape[1]==4:
                rms=np.sqrt(np.mean(audio.astype(np.float64)**2,axis=0))
                std=np.std(audio,axis=0)*32768
                clipped=np.mean(np.abs(audio)>=32767/32768,axis=0)
                quality['channel_quality']=[dict(channel=i+1,rms_dbfs=round(float(20*np.log10(max(rms[i],1e-8))),1),
                    std_codes=round(float(std[i]),2),clipping_fraction=round(float(clipped[i]),5),
                    flat=bool(std[i]<1)) for i in range(4)]
            stamp=p.stat()
            self.published[name]=dict(start_sample=start,end_sample=start+len(audio),**rows[-1][2],**quality,
                revision=revision,file_mtime_ns=stamp.st_mtime_ns,file_size=stamp.st_size,
                updated_at=time.time()-max(0,time.monotonic()-updated))
        self._register('status.json');p=self.folder/'status.json';tmp=p.with_suffix('.json.tmp')
        refinement=getattr(self.engine,'refinement',None)
        worker=refinement.learner if refinement else self.engine
        config=getattr(worker,'config',None)
        captured=getattr(worker,'received',None)
        processed=getattr(worker,'emitted',None)
        if refinement:
            captured=self.published.get('raw_preview.wav',{}).get('end_sample')
            processed=max((row['end_sample'] for name,row in self.published.items()
                           if name!='raw_preview.wav'), default=None)
        initial_samples=round((getattr(config,'learn_start_seconds',0)+getattr(config,'window_seconds',0))*FS)
        status=dict(state='closed' if closed else 'monitoring',engine=type(self.engine).__name__,
            phase=getattr(worker,'phase','streaming'),iteration=getattr(worker,'iteration',None),
            iteration_total=getattr(config,'initial_iterations',None) if not getattr(worker,'updates',0) else getattr(config,'update_iterations',None),
            model_updates=getattr(worker,'updates',0),capture_start_sample=getattr(self.engine,'start_index',0),
            max_sources=getattr(self.engine,'max_sources',2),
            output_kind=getattr(self.engine,'output_kind',None),
            initial_collect_samples=initial_samples,preview_interval_s=PREVIEW_INTERVAL,
            received_sample=captured,processed_sample=processed,realtime_beam=bool(refinement),
            learning_error=(refinement.error or worker.error) if refinement else None,
            files=dict(self.published),error=getattr(self.engine,'error',None) or self.error,updated_at=time.time())
        try:tmp.write_text(json.dumps(status),encoding='utf-8');tmp.replace(p)
        except PermissionError:pass

    def _run(self):
        while not self.stop.wait(PREVIEW_INTERVAL):
            try:self.publish()
            except Exception as error:self.error=type(error).__name__+': '+str(error)

    def close(self):
        self.stop.set();self.thread.join(timeout=3)
        self.publish(closed=True)
