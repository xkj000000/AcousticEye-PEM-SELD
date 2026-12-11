"""Local acoustic monitoring, diagnosis review, and offline WAV replay."""
import argparse
import base64
from collections import OrderedDict
import gzip
import hashlib
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import io
import json
import os
import re
from pathlib import Path
import socket
import sys
import threading
import time
from urllib.parse import parse_qs,urlparse
import wave

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
DATA_ROOTS=[ROOT/'recordings',ROOT/'.migration/recording_checks']
UI_PATH=Path(__file__).resolve().with_name('audio_monitor.html')
VIEWER_VERSION='pem-operator-console-v2'

from monitor_diagnosis import default_thresholds, diagnosis_windows, replay_sessions
from scene_status import live_detection
from operator_health import system_health
from monitor_control import LiveControl
from monitor_replay import ReplayRunner

REPLAY = ReplayRunner()
LIVE = LiveControl(ROOT)


class AudioHTTPServer(ThreadingHTTPServer):
    # Windows SO_REUSEADDR permits two processes to bind the same port and can
    # silently keep serving the older program. One viewer must own this port.
    allow_reuse_address=False

    def server_bind(self):
        if os.name=='nt':
            self.socket.setsockopt(socket.SOL_SOCKET,socket.SO_EXCLUSIVEADDRUSE,1)
        super().server_bind()

    def get_request(self):
        connection,address=super().get_request()
        connection.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1)
        return connection,address


def audio_path(identifier):
    path=(ROOT/identifier).resolve()
    if path.suffix.lower()!='.wav' or not any(path.is_relative_to(p.resolve()) for p in DATA_ROOTS):
        raise ValueError('Only project recording WAVs can be read')
    if not path.is_file():raise FileNotFoundError('Recording no longer exists')
    return path


def offset_seconds(path,stamp=None):
    if path.parent.name=='.monitor':
        # One metadata read supplies both offset and WAV generation. Two reads
        # can combine an old offset with a newly published file generation.
        try:row=json.loads((path.parent/'status.json').read_text(encoding='utf-8'))['files'][path.name]
        except (ValueError,KeyError,OSError):raise ValueError('预览正在更新，下一次刷新重试') from None
        if stamp is not None and row.get('file_mtime_ns',stamp.st_mtime_ns)!=stamp.st_mtime_ns:
            raise ValueError('预览正在更新，下一次刷新重试')
        return int(row['start_sample'])/48000
    sidecar=path.with_suffix('.json')
    try:
        if sidecar.exists():
            row=json.loads(sidecar.read_text(encoding='utf-8'))
            return int(row.get('start_sample',0))/int(row.get('sample_rate',48000))
        report=path.parent/'report.json'
        if report.exists():return int(json.loads(report.read_text(encoding='utf-8')).get('capture_start_sample',0))/48000
    except (ValueError,KeyError,OSError):pass
    return 0.


def read_window(path,channel=0,start=0.,span=10.):
    if not np.isfinite(start) or not np.isfinite(span) or start<0 or not .05<=span<=30:
        raise ValueError('Window must be 0.05..30 seconds and start >= 0')
    stamp=path.stat();offset=offset_seconds(path,stamp)
    with wave.open(str(path),'rb') as handle:
        fs=handle.getframerate();channels=handle.getnchannels();count=handle.getnframes()
        if handle.getsampwidth()!=2:raise ValueError('Only PCM16 WAV supported')
        if not 0<=channel<channels:raise ValueError('Channel outside WAV channel count')
        begin=max(0,round((start-offset)*fs));end=min(count,round((start+span-offset)*fs))
        if end<=begin:raise ValueError('No audio in selected time interval')
        handle.setpos(begin);data=handle.readframes(end-begin)
        audio=np.frombuffer(data,'<i2').reshape(-1,channels)[:,channel].astype(float)/32768.
    after=path.stat()
    if (after.st_mtime_ns,after.st_size)!=(stamp.st_mtime_ns,stamp.st_size):raise ValueError('预览正在更新，下一次刷新重试')
    if len(audio)==0:raise ValueError('WAV has no completed audio frames yet')
    return audio,dict(sample_rate=fs,channels=channels,channel=channel,frames=count,duration_s=count/fs,
        file_version='%d:%d:%.9f'%(stamp.st_mtime_ns,stamp.st_size,offset),
        timeline_offset_s=offset,start_s=offset+begin/fs,end_s=offset+(begin+len(audio))/fs)


def analyze(audio,fs,fft_size=2048,max_hz=8000):
    if fft_size not in (1024,2048,4096):raise ValueError('FFT must be 1024,2048,4096')
    if not np.isfinite(max_hz) or not 100<=max_hz<=fs/2:raise ValueError('Invalid frequency limit')
    hop=fft_size//4;window=np.hanning(fft_size)
    # Zero extension only completes a display frame; original sample length is reported.
    padded=np.pad(audio,(0,max(0,fft_size-len(audio))))
    frames=np.lib.stride_tricks.sliding_window_view(padded,fft_size)[::hop]
    amplitude=2*abs(np.fft.rfft(frames*window,axis=1))/window.sum()
    amplitude[:,0]*=.5;amplitude[:,-1]*=.5
    freq=np.fft.rfftfreq(fft_size,1/fs);selected=freq<=max_hz
    amplitude=amplitude[:,selected];freq=freq[selected]
    db=20*np.log10(np.maximum(amplitude,1e-8))
    average=20*np.log10(np.maximum(np.sqrt(np.mean(amplitude**2,axis=0)),1e-8))
    # Aggregate rather than drop short transients when display resolution is reduced.
    time_group=max(1,int(np.ceil(len(db)/800)));freq_group=max(1,int(np.ceil(db.shape[1]/512)))
    reduced=np.maximum.reduceat(db,np.arange(0,len(db),time_group),axis=0)
    reduced=np.maximum.reduceat(reduced,np.arange(0,reduced.shape[1],freq_group),axis=1)
    pixels=np.round(np.clip((reduced+100)*255/100,0,255)).astype('uint8')
    stride=max(1,int(np.ceil(len(audio)/1200)))
    bins=np.arange(0,len(audio),stride)
    minimum=np.round(np.minimum.reduceat(audio,bins),6).tolist()
    maximum=np.round(np.maximum.reduceat(audio,bins),6).tolist()
    return dict(fft_size=fft_size,hop_samples=hop,frequency_resolution_hz=fs/fft_size,
        time_resolution_s=hop/fs,db_unit='dBFS peak-amplitude reference 1; not calibrated SPL',
        rms_dbfs=float(20*np.log10(max(float(np.sqrt(np.mean(audio**2))),1e-8))),
        peak_dbfs=float(20*np.log10(max(float(np.max(abs(audio))),1e-8))),
        clipping_fraction=float(np.mean(abs(audio)>=32767/32768)),
        waveform=dict(min=minimum,max=maximum,stride_samples=stride),
        spectrum=dict(hz=np.round(freq,2).tolist(),dbfs=np.round(average,2).tolist()),
        spectrogram=dict(width=len(pixels),height=pixels.shape[1],data=base64.b64encode(pixels.tobytes()).decode(),
            floor_dbfs=-100,ceiling_dbfs=0,first_frame_center_s=fft_size/(2*fs),
            frame_step_s=hop*time_group/fs,bin_step_hz=fs/fft_size*freq_group,
            last_bin_hz=float(freq[-1]),time_pool=time_group,frequency_pool=freq_group))


def file_entry(path,label,metadata=None,root=None):
    root=root or ROOT;name=path.name.lower();role='other'
    if name in ('raw_preview.wav','microphones.wav','recent.wav'):role='raw'
    elif name.startswith('source_'):
        try:role='source_'+str(int(name.split('_')[1].split('.')[0]))
        except ValueError:pass
    stamp=path.stat();row=metadata or {}
    return dict(id=path.relative_to(root).as_posix(),label=label,role=role,
        version='%d:%d:%s'%(stamp.st_mtime_ns,stamp.st_size,row.get('start_sample','')),metadata=row)


def full_track_entry(path,slot):
    entry=file_entry(path,'整场方向音轨 '+str(slot))
    entry.update(role=f'source_{slot}',full_track=True)
    return entry


def event_file_entry(path):
    metadata={}
    try:
        saved=json.loads(path.with_suffix('.json').read_text(encoding='utf-8'))
        metadata={name:saved[name] for name in (
            'source_id','part','start_sample','end_sample','sample_rate','missing_samples',
            'direction_deg','direction_valid') if name in saved}
    except (OSError,ValueError,TypeError):
        pass
    label=path.stem
    if all(name in metadata for name in ('source_id','part','start_sample','end_sample')):
        rate=metadata.get('sample_rate') or 48000
        start,end=metadata['start_sample']/rate,metadata['end_sample']/rate
        label='声源 {source} · 第 {part} 段'.format(source=metadata['source_id'],part=metadata['part'])
        label+=f' ({start:.2f}-{end:.2f} s)'
    entry=file_entry(path,label,metadata)
    entry['saved_event']=True
    return entry


def monitor_sessions(managed=None,root=None,now=None):
    """Small status-only inventory; never scans event WAVs or connects to a board."""
    root=root or ROOT;managed=managed or root/'recordings/managed';now=time.time() if now is None else now
    result=[]
    if not managed.exists():return result
    for folder in sorted(managed.iterdir(),key=lambda p:p.name,reverse=True)[:12]:
        try:state=json.loads((folder/'.monitor/status.json').read_text(encoding='utf-8'))
        except (OSError,ValueError):continue
        age=max(0,now-float(state.get('updated_at',0)))
        state['age_s']=age;state['live']=state.get('state')!='closed' and age<=5
        try:
            handoff=json.loads((folder/'handoff/status.json').read_text(encoding='utf-8'))
            state['diagnosis']={name:handoff.get(name) for name in ('last_diagnosis','board_led','alarms','direction_window','pending','dropped_windows','worker_error','board_error','board_ack')}
            state['detection']=live_detection(handoff,state,now=now)
        except (OSError,ValueError):
            pass
        files=[]
        entries=state.get('files',{})
        names=['raw_preview.wav','source_001_preview.wav','source_002_preview.wav']
        if state.get('realtime_beam') or state.get('output_kind')=='directional' or state.get('max_sources')==1:
            live_sources=[name for name in entries if re.fullmatch(r'source_[0-9]+_preview[.]wav',name)]
            limit = state.get('max_sources')
            limit = min(max(limit, 1), 5) if type(limit) is int else 2
            live_sources=sorted(live_sources,key=lambda name:entries[name].get('updated_at',0),reverse=True)[:limit]
            names=['raw_preview.wav',*sorted(live_sources,key=lambda name:int(name.split('_')[1]))]
        for slot,name in enumerate(names):
            if name not in entries:continue
            try:
                entry=file_entry(folder/'.monitor'/name,name,entries[name],root)
                if slot:entry['role']=f'source_{slot}'
                files.append(entry)
            except OSError:continue
        result.append(dict(id=folder.relative_to(root).as_posix(),name=folder.name,kind='session',status=state,files=files))
    return result


def encode_wav(audio,fs):
    buffer=io.BytesIO()
    with wave.open(buffer,'wb') as w:
        w.setnchannels(1);w.setsampwidth(2);w.setframerate(fs)
        w.writeframes(np.round(audio*32768).astype('<i2').tobytes())
    return buffer.getvalue()


class AnalysisCache:
    """Bounded immutable analysis/audio pairs: playback matches the plotted samples."""
    def __init__(self,max_bytes=24*1024*1024,max_entries=16):
        self.max_bytes=max_bytes;self.max_entries=max_entries;self.size=0
        self.entries=OrderedDict();self.lock=threading.Lock()

    def analysis(self,path,channel,start,span,fft_size,max_hz,latest=False):
        if not np.isfinite(start) or not np.isfinite(span) or start<0 or not .05<=span<=30:raise ValueError('Invalid audio interval')
        if fft_size not in (1024,2048,4096) or not np.isfinite(max_hz) or not 100<=max_hz<=24000:raise ValueError('Invalid analysis settings')
        stamp=path.stat();offset=offset_seconds(path,stamp)
        key=(str(path),stamp.st_mtime_ns,stamp.st_size,offset,channel,'latest' if latest else start,span,fft_size,max_hz)
        token=hashlib.blake2b(repr(key).encode(),digest_size=16).hexdigest()
        with self.lock:
            if token in self.entries:
                self.entries.move_to_end(token);return self.entries[token],True
        if latest:
            with wave.open(str(path)) as w:start=offset+max(0,w.getnframes()/w.getframerate()-span)
        audio,meta=read_window(path,channel,start,span)
        if meta['file_version']!='%d:%d:%.9f'%(stamp.st_mtime_ns,stamp.st_size,offset):raise ValueError('预览正在更新，下一次刷新重试')
        data=dict(meta,id=path.relative_to(ROOT).as_posix(),snapshot=token,
            **analyze(audio,meta['sample_rate'],fft_size,max_hz))
        payload=json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode()
        entry=dict(payload=payload,compressed=gzip.compress(payload,compresslevel=1),audio=encode_wav(audio,meta['sample_rate']))
        entry['bytes']=sum(len(entry[k]) for k in ('payload','compressed','audio'))
        with self.lock:
            if token not in self.entries:
                self.entries[token]=entry;self.size+=entry['bytes']
                while self.size>self.max_bytes or len(self.entries)>self.max_entries:
                    _,old=self.entries.popitem(last=False);self.size-=old['bytes']
        return entry,False

    def audio(self,token):
        with self.lock:
            if token not in self.entries:return None
            self.entries.move_to_end(token);return self.entries[token]['audio']


ANALYSIS_CACHE=AnalysisCache()


def catalog():
    groups=[]
    review_root=ROOT/'recordings/review'
    if review_root.exists():
        for folder in sorted(review_root.iterdir(),key=lambda p:p.name,reverse=True)[:12]:
            if not folder.is_dir() or folder.name=='20261129_ilrma':continue
            waves=list(sorted(folder.glob('source_[0-9]*.wav')))
            if not waves:continue
            items=[];report={}
            display_name=folder.name
            try:
                report=json.loads((folder/'report.json').read_text(encoding='utf-8'))
                display_name=report.get('display_name',folder.name)
                raw=Path(report['input']).resolve()
                if raw.exists() and any(raw.is_relative_to(p.resolve()) for p in DATA_ROOTS):items.append((raw,'原始四麦'))
            except (ValueError,KeyError,OSError):pass
            items.extend((p,p.stem) for p in waves)
            try:
                for entry in report.get('comparison_files',[]):
                    p=audio_path(entry['path'])
                    items.append((p,str(entry['label'])))
            except (ValueError,KeyError,OSError):pass
            groups.append(dict(id=folder.relative_to(ROOT).as_posix(),kind='review',name='后台缓冲回放 · 2026-11-29' if folder.name=='20261129_buffered' else display_name,files=[full_track_entry(p,int(p.stem.split('_')[1]))
                if folder.name.endswith('_full_tracks') and re.fullmatch(r'source_[1-5]',p.stem)
                else file_entry(p,label) for p,label in items]))
    review=ROOT/'recordings/review/20261129_ilrma'
    if review.exists():
        files=[]
        raw=ROOT/'.migration/recording_checks/20261129_001816_912146/snapshot/raw_context/recent.wav'
        if raw.exists():files.append((raw,'原始四麦 · 51.97秒'))
        files.extend((review/('source_%d.wav'%i),'ILRMA 分量%d · 完整录音'%i) for i in (1,2))
        baseline=ROOT/'.migration/recording_checks/20261129_001816_912146/parameter_checks/recording_lambda_0.5'
        files.extend((baseline/('slot_%d.wav'%i),'ODAS 对照 · 槽位%d'%i) for i in (1,2))
        # Parameter sweep saved slot WAVs in the prior audit; fall back to previews.
        files.extend((review/('odas_slot_%d_preview.wav'%i),'ODAS 试听片段 · 槽位%d'%i) for i in (1,2) if not (baseline/('slot_%d.wav'%i)).exists())
        groups.append(dict(id=review.relative_to(ROOT).as_posix(),kind='review',name='已验证材料 · 2026-11-29',files=[file_entry(p,l) for p,l in files if p.exists()]))
    managed=ROOT/'recordings/managed'
    folders=[(path,False) for path in managed.iterdir() if path.is_dir()] if managed.is_dir() else []
    folders.extend((path,True) for path in replay_sessions(ROOT))
    for folder,replay in sorted(folders,key=lambda value:value[0].name,reverse=True)[:24]:
        entries=[];preview=folder/'.monitor/status.json';status=None
        raw=folder/'microphones.wav'
        if not raw.is_file():raw=folder/'raw_context/recent.wav'
        if raw.exists():
            try:
                entry=file_entry(raw,'完整原始四麦' if raw.name=='microphones.wav' else '原始四麦缓存')
                if raw.name=='microphones.wav':entry['full_track']=True
                entries.append(entry)
            except OSError:pass
        complete = [(slot, folder/f'direction_{slot}_full.wav') for slot in range(1, 6)]
        complete = [(slot, path) for slot, path in complete if path.is_file()]
        if not complete:
            export = review_root/(folder.name+'_full_tracks')
            complete = [(slot, export/f'source_{slot}.wav') for slot in range(1, 6)]
        for slot, path in complete:
            try:
                if path.is_file():entries.append(full_track_entry(path, slot))
            except OSError:continue
        for item in sorted((folder/'sound_events').glob('source*.wav'))[:50]:
            try:entries.append(event_file_entry(item))
            except OSError:continue
        for item in sorted(folder.glob('source*.wav'))[:8]:
            try:entries.append(file_entry(item,item.stem))
            except OSError:continue
        if preview.exists():
            try:
                status=json.loads(preview.read_text(encoding='utf-8'))
                for name,metadata in status.get('files',{}).items():
                    try:entries.append(file_entry(preview.parent/name,'最近2秒预览 · '+name,metadata))
                    except OSError:continue
            except (ValueError,OSError):pass
        if entries:groups.append(dict(id=folder.relative_to(ROOT).as_posix(),kind='replay' if replay else 'session',
            name=('离线回放 · ' if replay else '')+folder.name,status=status,files=entries))
    return groups


class Handler(BaseHTTPRequestHandler):
    protocol_version='HTTP/1.1'
    def log_message(self,*args):pass

    def handle(self):
        try:
            super().handle()
        except (ConnectionResetError, ConnectionAbortedError):
            pass  # A browser can close an idle keep-alive connection at any time.

    def send(self,status,content,mime,compressed=None,cache=None):
        encoded=compressed if compressed is not None and 'gzip' in self.headers.get('Accept-Encoding','') else None
        if encoded is not None:content=encoded
        self.send_response(status);self.send_header('Content-Type',mime)
        self.send_header('Content-Length',str(len(content)));self.send_header('Cache-Control','no-store')
        if encoded is not None:self.send_header('Content-Encoding','gzip');self.send_header('Vary','Accept-Encoding')
        if cache is not None:self.send_header('X-Audio-Cache',cache)
        self.send_header('X-Content-Type-Options','nosniff');self.end_headers();self.wfile.write(content)

    def send_full_audio(self,path):
        with path.open('rb') as audio:
            audio.seek(0,os.SEEK_END)
            size=audio.tell()
            start,end=0,size-1
            requested=self.headers.get('Range')
            if requested:
                valid=re.fullmatch(r'bytes=([0-9]*)-([0-9]*)',requested)
                if valid and (valid[1] or valid[2]):
                    if valid[1]:
                        start=int(valid[1])
                        if valid[2]:end=min(end,int(valid[2]))
                    else:start=max(0,size-int(valid[2]))
                else:start=size
                if start>end:
                    self.send_response(416)
                    self.send_header('Content-Range',f'bytes */{size}')
                    self.send_header('Content-Length','0')
                    self.end_headers()
                    return
            count=end-start+1
            self.send_response(206 if requested else 200)
            self.send_header('Content-Type','audio/wav')
            self.send_header('Content-Length',str(count))
            self.send_header('Accept-Ranges','bytes')
            self.send_header('Cache-Control','no-store')
            if requested:self.send_header('Content-Range',f'bytes {start}-{end}/{size}')
            self.end_headers()
            audio.seek(start)
            while count:
                chunk=audio.read(min(count,256*1024))
                if not chunk:break
                self.wfile.write(chunk)
                count-=len(chunk)

    def do_POST(self):
        host = self.headers.get('Host')
        port = self.server.server_port
        if (host not in ('127.0.0.1:%d'%port, 'localhost:%d'%port)
                or self.headers.get('Origin') != 'http://' + host):
            self.close_connection = True
            return self.send(403,b'Local same-origin requests only','text/plain')
        self.close_connection = True
        url = urlparse(self.path)
        if url.path not in ('/api/replay', '/api/control'):
            return self.send(404,b'Not found','text/plain')
        q = parse_qs(url.query)
        try:
            self.connection.settimeout(20)
            size = int(self.headers.get('Content-Length','0'))
            if url.path == '/api/control':
                if self.headers.get_content_type() != 'application/json' or not 0 < size <= 128 * 1024:
                    raise ValueError('无效的监测操作请求')
                values = json.loads(self.rfile.read(size))
                if not isinstance(values, dict):
                    raise ValueError('无效的监测操作请求')
                action = values.get('action')
                if action == 'connect':
                    LIVE.start(values)
                elif action in ('record', 'save', 'disconnect','probe','indicator-on','indicator-off'):
                    LIVE.request(action)
                elif action in ('configure-wifi', 'refresh-ip'):
                    LIVE.configure(action, values)
                elif action == 'configure-storage':
                    LIVE.save_storage(values.get('storage'))
                elif action == 'configure-indicator':
                    LIVE.save_indicator(values.get('indicator'))
                else:
                    raise ValueError('无效的监测操作请求')
                result = LIVE.status()
            else:
                result = REPLAY.submit(ROOT, self.rfile, size, q.get('dataset',['AirCompressor'])[0],
                                       int(q.get('sources',['0'])[0]),q.get('model',[None])[0])
            return self.send(202,json.dumps(result,ensure_ascii=False).encode(),'application/json; charset=utf-8')
        except (BrokenPipeError, ConnectionResetError):
            return
        except (ValueError, OSError) as error:
            return self.send(400,json.dumps(dict(error=str(error)),ensure_ascii=False).encode(),'application/json; charset=utf-8')

    def do_GET(self):
        port=self.server.server_address[1]
        if self.headers.get('Host') not in ('127.0.0.1:%d'%port,'localhost:%d'%port):
            return self.send(403,b'Local host only','text/plain')
        url=urlparse(self.path);q=parse_qs(url.query)
        try:
            if url.path=='/':return self.send(200,UI_PATH.read_bytes(),'text/html; charset=utf-8')
            if url.path=='/monitor.js':return self.send(200,UI_PATH.with_suffix('.js').read_bytes(),'text/javascript; charset=utf-8')
            if url.path in ('/workbench.js','/workbench.css','/monitor_control.js','/operator_console.js'):
                path = UI_PATH.with_name(url.path[1:])
                mime = 'text/css' if path.suffix == '.css' else 'text/javascript'
                return self.send(200,path.read_bytes(),mime+'; charset=utf-8')
            if url.path=='/api/control':
                data = LIVE.status()
            elif url.path=='/api/system':
                data=system_health(ROOT,VIEWER_VERSION)
            elif url.path=='/api/control/ports':
                data = dict(ports=LIVE.setup_ports())
            elif url.path=='/api/diagnosis':
                data = diagnosis_windows(ROOT, q.get('session',[''])[0])
            elif url.path=='/api/diagnosis/thresholds':
                data = default_thresholds(ROOT)
            elif url.path=='/api/replay':
                data = dict(job=REPLAY.status())
            elif url.path=='/api/catalog':data=dict(groups=catalog(),generated_at=time.time(),version=VIEWER_VERSION)
            elif url.path=='/api/live':
                groups=monitor_sessions()
                current=next((g['id'] for g in groups if g['status']['live']),None)
                data=dict(groups=groups,current_id=current,generated_at=time.time(),version=VIEWER_VERSION)
            elif url.path=='/api/full-audio':return self.send_full_audio(audio_path(q.get('id',[''])[0]))
            elif url.path=='/api/audio' and q.get('snapshot'):
                content=ANALYSIS_CACHE.audio(q['snapshot'][0])
                if content is None:return self.send(410,b'{"error":"Audio snapshot expired; refresh the view."}','application/json')
                return self.send(200,content,'audio/wav')
            elif url.path in ('/api/analysis','/api/audio'):
                path=audio_path(q.get('id',[''])[0]);channel=int(q.get('channel',['0'])[0])
                start=float(q.get('start',['0'])[0]);span=float(q.get('span',['10'])[0])
                if url.path=='/api/audio':
                    if q.get('latest',['0'])[0]=='1':
                        with wave.open(str(path)) as w:start=offset_seconds(path)+max(0,w.getnframes()/w.getframerate()-span)
                    audio,meta=read_window(path,channel,start,span)
                    return self.send(200,encode_wav(audio,meta['sample_rate']),'audio/wav')
                entry,hit=ANALYSIS_CACHE.analysis(path,channel,start,span,int(q.get('fft',['2048'])[0]),
                    float(q.get('max_hz',['8000'])[0]),q.get('latest',['0'])[0]=='1')
                return self.send(200,entry['payload'],'application/json; charset=utf-8',entry['compressed'],'hit' if hit else 'miss')
            else:return self.send(404,b'Not found','text/plain')
            return self.send(200,json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode(),'application/json; charset=utf-8')
        except (BrokenPipeError,ConnectionResetError):return
        except (ValueError,OSError,KeyError,wave.Error) as error:
            return self.send(400,json.dumps(dict(error=str(error)),ensure_ascii=False).encode(),'application/json; charset=utf-8')


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--port',type=int,default=8766)
    ap.add_argument('--open',action='store_true')
    ap.add_argument('--setup-wifi',action='store_true')
    args=ap.parse_args()
    def open_page(port):
        if args.open:
            import webbrowser
            webbrowser.open('http://127.0.0.1:%d/%s'%(port, '?setup=wifi' if args.setup_wifi else ''))
    def launch_error(message):
        if os.name == 'nt' and sys.stdout is None:
            import ctypes
            ctypes.windll.user32.MessageBoxW(None, message, 'AcousticEye PEM', 0x10)
        else:
            print(message,flush=True)
    try:server=AudioHTTPServer(('127.0.0.1',args.port),Handler)
    except OSError:
        import urllib.request
        local_opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            with local_opener.open('http://127.0.0.1:%d/api/live'%args.port,timeout=2) as response:
                existing=json.load(response)
                if not isinstance(existing,dict) or not isinstance(existing.get('groups'),list):
                    raise ValueError('Not an audio monitor')
        except (OSError, ValueError) as error:
            message = '端口已被其他程序占用，请用 --port 选择其他端口。'
            if sys.stdout is None:
                launch_error(message)
                return
            raise RuntimeError(message) from error
        if existing.get('version')!=VIEWER_VERSION:
            launch_error('声谱服务是旧版本。请关闭旧的声谱服务，再打开 start_audio_visualization.cmd。')
            return
        open_page(args.port)
        print('Reusing existing local audio monitor.',flush=True);return
    open_page(server.server_port)
    print('AcousticEye PEM: http://127.0.0.1:%d'%server.server_port,flush=True)
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:
        server.server_close()
        LIVE.close()


if __name__=='__main__':main()
