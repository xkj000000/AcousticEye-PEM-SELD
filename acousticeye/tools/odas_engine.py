"""Adapter around the full ODAS executable; no localization/separation math."""
from collections import deque
import json
from pathlib import Path
import queue
import socket
import subprocess
import threading
import time

import numpy as np
from odas_config import ROOT,FS,HOP,FRAME,LATENCY,interface,make_config,load_profile


class OdasEngine:
    owns_timestamps=True

    def __init__(self,folder,max_sources=2,start_index=0,offline=False,output='separated',*,used_for_localization=False):
        if output not in ('separated','postfiltered'):raise ValueError('Unknown ODAS output')
        self.profile=load_profile()
        if not used_for_localization:
            # Direct ODAS recordings use the original scan windows for DGSS audio.
            self.profile['scan_min_hit_probability'] = 0.5
        self.folder=Path(folder).resolve()/'.odas';self.folder.mkdir(parents=True,exist_ok=True)
        self.max_sources=max_sources;self.start_index=start_index;self.offline=offline
        self.audio_fft=FRAME;self.audio_latency_samples=LATENCY;self.spatial=None
        self.tracks={};self.native_ids={};self.next_id=1;self.states={}
        self.display_outputs=[];self.display_sample=start_index;self.display_revision=0
        self.input_queue=queue.Queue(512);self.events=queue.Queue(2048)
        self.pending={};self.next_frame=1;self.half=bytearray();self.gaps=deque();self.levels=deque(maxlen=2048)
        self.error=None;self.stop=threading.Event();self.finished=False;self.closed=False
        self.listeners=[];self.connections=[];self.threads=[];self.ended_readers=0
        self.frames_received=0;self.frames_sent=0;self.max_input_queue=0;self.max_output_queue=0
        binary=ROOT/'build_odas/bin/odaslive.exe'
        if not binary.exists():raise RuntimeError('缺少ODAS运行文件，请先运行 tools/maintenance/build_odas.cmd')
        def listener():
            sock=socket.socket();sock.bind(('127.0.0.1',0));sock.listen(1);sock.settimeout(.2)
            self.listeners.append(sock);return sock
        input_listener,track_listener,audio_listener=listener(),listener(),listener()
        config=make_config(interface('socket',ip='127.0.0.1',port=input_listener.getsockname()[1]),
            interface('socket',ip='127.0.0.1',port=track_listener.getsockname()[1]),
            interface('socket',ip='127.0.0.1',port=audio_listener.getsockname()[1]) if output=='separated' else interface('blackhole'),
            interface('socket',ip='127.0.0.1',port=audio_listener.getsockname()[1]) if output=='postfiltered' else interface('blackhole'),
            max_sources=max_sources,scan_min_hit_probability=self.profile['scan_min_hit_probability'])
        (self.folder/'config.cfg').write_text(config)
        (self.folder/'profile.json').write_text(json.dumps(self.profile,indent=2))
        self.log=(self.folder/'engine.log').open('wb')
        self.process_handle=subprocess.Popen([str(binary),'-c',str(self.folder/'config.cfg')],
            stdout=self.log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        self.output_kind=output
        for target,args in ((self._write,(input_listener,)),(self._read_tracks,(track_listener,)),(self._read_audio,(audio_listener,))):
            thread=threading.Thread(target=self._guard,args=(target,args),daemon=True)
            thread.start();self.threads.append(thread)

    def _guard(self,target,args):
        try:target(*args)
        except BaseException as error:
            if not self.stop.is_set():self.error=type(error).__name__+': '+str(error)

    def _accept(self,listener):
        deadline=time.monotonic()+10
        while not self.stop.is_set():
            try:
                connection,_=listener.accept();connection.settimeout(.2)
                self.connections.append(connection);return connection
            except socket.timeout:
                if self.process_handle.poll() is not None:raise RuntimeError('ODAS exited during startup; see '+str(self.folder/'engine.log'))
                if time.monotonic()>deadline:raise TimeoutError('ODAS startup timed out')
        raise RuntimeError('ODAS stopped')

    def _write(self,listener):
        connection=self._accept(listener)
        while not self.stop.is_set():
            try:data=self.input_queue.get(timeout=.2)
            except queue.Empty:continue
            if data is None:
                connection.shutdown(socket.SHUT_WR);return
            connection.sendall(data);self.frames_sent+=1

    def _put_event(self,event):
        self.events.put(event,timeout=2)
        self.max_output_queue=max(self.max_output_queue,self.events.qsize())

    def _read_tracks(self,listener):
        connection=self._accept(listener);buffer='';decoder=json.JSONDecoder()
        while not self.stop.is_set():
            try:data=connection.recv(16384)
            except socket.timeout:continue
            if not data:break
            buffer+=data.decode('ascii')
            while True:
                buffer=buffer.lstrip()
                if not buffer:break
                try:obj,used=decoder.raw_decode(buffer)
                except json.JSONDecodeError:break
                self._put_event(('tracks',int(obj['timeStamp']),obj));buffer=buffer[used:]
            if len(buffer)>1024*1024:raise RuntimeError('ODAS track JSON buffer overflow')
        if buffer.strip():raise RuntimeError('Truncated ODAS track JSON')
        self.ended_readers+=1

    def _read_audio(self,listener):
        connection=self._accept(listener);buffer=bytearray();size=HOP*self.max_sources*2;frame=0
        while not self.stop.is_set():
            try:data=connection.recv(65536)
            except socket.timeout:continue
            if not data:break
            buffer.extend(data)
            while len(buffer)>=size:
                frame+=1;block=bytes(buffer[:size]);del buffer[:size]
                self._put_event(('audio',frame,block))
        if buffer:raise RuntimeError('Truncated ODAS PCM frame')
        self.ended_readers+=1

    def _check(self):
        if self.error:raise RuntimeError('ODAS处理失败：'+self.error)
        code=self.process_handle.poll()
        if code is not None and code!=0:raise RuntimeError('ODAS退出码%d；查看%s'%(code,self.folder/'engine.log'))
        if code==0 and not self.finished:raise RuntimeError('ODAS在输入结束前意外退出；查看'+str(self.folder/'engine.log'))

    def _enqueue(self,data):
        self._check()
        try:self.input_queue.put(data,block=self.offline,timeout=5 if self.offline else None)
        except queue.Full:raise RuntimeError('ODAS输入积压超过缓冲容量；已停止，避免静默丢音') from None
        self.max_input_queue=max(self.max_input_queue,self.input_queue.qsize())

    def _drain(self,end=None):
        self._check();outputs=[]
        while True:
            try:kind,frame,payload=self.events.get_nowait()
            except queue.Empty:break
            self.pending.setdefault(frame,{})[kind]=payload
        while self.next_frame in self.pending and len(self.pending[self.next_frame])==2:
            frame=self.next_frame;item=self.pending.pop(frame);self.next_frame+=1;self.frames_received+=1
            index=self.start_index+(frame-1)*HOP-LATENCY
            while self.gaps and self.gaps[0][1]<=index:self.gaps.popleft()
            data=np.frombuffer(item['audio'],'<i2').reshape(HOP,self.max_sources)/32768.
            self.display_outputs=[];self.display_sample=max(index,self.start_index);self.display_revision+=1
            live={};gap=any(a<index+HOP and b>index for a,b in self.gaps)
            for slot,source in enumerate(item['tracks']['src']):
                native=int(source['id'])
                if not native:continue
                key=self.native_ids.setdefault(native,self.next_id)
                if key==self.next_id:self.next_id+=1
                angle=float(np.rad2deg(np.arctan2(source['y'],source['x']))%360)
                probability=float(source['activity']);audio=data[:,slot]
                level=float(20*np.log10(max(float(np.std(audio)),1e-8)))
                state=self.states.setdefault(key,dict(active=False,off=0,probability=0.))
                alpha=1-np.exp(-HOP/(FS*self.profile['activity_smoothing_seconds']))
                state['probability']+=alpha*(probability-state['probability'])
                evidence=bool(state['probability']>=self.profile['activity_probability_threshold']
                              and level>=self.profile['activity_floor_dbfs'] and not gap)
                if evidence:state.update(active=True,off=0)
                else:
                    state['off']+=HOP
                    if state['off']>=self.profile['activity_release_seconds']*FS:state['active']=False
                live[key]=dict(angle=angle,hits=3,last_seen=max(index,0),score=probability)
                a=max(index,self.start_index);b=min(index+HOP,end) if end is not None else index+HOP
                if b<=a:continue
                input_level=next((v for i,v in reversed(self.levels) if i<=a),-160.)
                info=dict(sample=a,time_s=a/FS,direction_deg=round(angle,2),input_dbfs=round(input_level,2),
                    output_dbfs=round(level,2),active=bool(state['active'] and not gap),sound_evidence=evidence,
                    spatial_score=probability,source_activity_probability=probability,
                    smoothed_activity_probability=float(state['probability']),
                    activity_method='odas_sst_probability_ema_and_level',native_source_id=native,native_slot=slot+1,
                    native_position=[source['x'],source['y'],source['z']],
                    localization_method='odas_srp_phat_hsda',tracking_method='odas_kalman',
                    enhancement_method='odas_dgss'+('+multisource_postfilter' if self.output_kind=='postfiltered' else ''),
                    enhancement_version=1,separation_ready=True,algorithmic_latency_samples=LATENCY,
                    direction_status='tracked' if probability>=.5 else 'predicted',direction_age_s=None,
                    data_gap=gap,transient_candidate=False)
                result=(key,audio[a-index:b-index].copy(),info)
                outputs.append(result);self.display_outputs.append(result)
            self.tracks=live
        if len(self.pending)>1024:raise RuntimeError('ODAS音频与轨迹输出未对齐')
        return outputs

    def process(self,samples,index,detect=True):
        if self.finished:raise RuntimeError('ODAS input already finished')
        level=float(20*np.log10(max(float(np.std(samples)),1e-8)))
        self.levels.append((index,level))
        if not detect:self.gaps.append((index,index+len(samples)))
        self.half.extend(np.round(np.clip(samples,-1,32767/32768)*32768).astype('<i2').tobytes())
        size=HOP*4*2
        while len(self.half)>=size:
            self._enqueue(bytes(self.half[:size]));del self.half[:size]
        return self._drain()

    def preroll_filter(self,source_id,tracks):return None

    def finish(self,end):
        if self.finished:return []
        self.finished=True;outputs=[];size=HOP*4*2
        if self.half:self._enqueue(bytes(self.half)+bytes(size-len(self.half)));self.half.clear()
        for _ in range(LATENCY//HOP):self._enqueue(bytes(size))
        deadline=time.monotonic()+15
        while True:
            try:self.input_queue.put_nowait(None);break
            except queue.Full:
                outputs.extend(self._drain(end));time.sleep(.002)
                if time.monotonic()>deadline:raise TimeoutError('ODAS finish input timeout')
        while time.monotonic()<deadline:
            outputs.extend(self._drain(end))
            if self.process_handle.poll() is not None and self.ended_readers==2 and self.events.empty():break
            time.sleep(.002)
        else:raise TimeoutError('ODAS drain timed out; see '+str(self.folder/'engine.log'))
        outputs.extend(self._drain(end))
        if self.pending:raise RuntimeError('ODAS stopped with unmatched track/audio frames')
        return outputs

    def close(self):
        if self.closed:return
        self.closed=True;self.stop.set()
        for connection in self.connections:
            try:connection.shutdown(socket.SHUT_RDWR)
            except OSError:pass
            connection.close()
        for listener in self.listeners:listener.close()
        if self.process_handle.poll() is None:
            self.process_handle.terminate()
            try:self.process_handle.wait(timeout=3)
            except subprocess.TimeoutExpired:self.process_handle.kill();self.process_handle.wait()
        for thread in self.threads:thread.join(timeout=2)
        self.log.close()
        report=dict(engine='introlab/odas',input_frames=self.frames_sent,output_frames=self.frames_received,
            max_input_queue=self.max_input_queue,max_output_queue=self.max_output_queue,
            algorithmic_latency_samples=LATENCY,source_ids=self.native_ids,error=self.error,
            process_exit_code=self.process_handle.returncode)
        report['upstream_commit']=json.loads((ROOT/'native/odas/upstream.lock.json').read_text())['commit']
        (self.folder/'runtime.json').write_text(json.dumps(report,indent=2))
