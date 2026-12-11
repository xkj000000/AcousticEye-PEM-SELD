"""Independent enhanced sound events; continuous audio/model windows stay intact."""
from collections import deque
from dataclasses import dataclass, asdict
from pathlib import Path
import json
import math
import os
import queue
import threading
import wave

import numpy as np

from fault_pipeline import atomic_json

FS = 48000


@dataclass
class EventConfig:
    enabled: bool = True
    pre_roll_seconds: float = 1.0
    start_confirm_seconds: float = .1
    silence_seconds: float = 1.5
    data_gap_tolerance_seconds: float = .35
    max_part_seconds: float = 10.0
    transient_peak_dbfs: float = -30.0
    transient_crest_db: float = 12.0
    min_independent_fraction: float = .25

    def __post_init__(self):
        if type(self.enabled) is not bool:
            raise ValueError('event enabled must be boolean')
        for name in ('pre_roll_seconds', 'start_confirm_seconds', 'silence_seconds',
                     'max_part_seconds', 'data_gap_tolerance_seconds'):
            value = getattr(self, name)
            if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
                raise ValueError('%s must be finite and nonnegative' % name)
            if abs(value*FS-round(value*FS)) > 1e-6:
                raise ValueError('%s must contain whole samples' % name)
        if not 0 < self.start_confirm_seconds <= 2 or not .01 <= self.silence_seconds <= 30:
            raise ValueError('event confirmation/silence duration out of bounds')
        if self.data_gap_tolerance_seconds>2:
            raise ValueError('gap tolerance must be 0..2 seconds')
        if not self.pre_roll_seconds+self.start_confirm_seconds < self.max_part_seconds <= 60:
            raise ValueError('require pre-roll + confirmation < max part <= 60 seconds')
        for name in ('transient_peak_dbfs', 'transient_crest_db', 'min_independent_fraction'):
            value = getattr(self, name)
            if type(value) not in (int,float) or not math.isfinite(value):
                raise ValueError('%s must be a finite number' % name)
        if not -120 <= self.transient_peak_dbfs <= 0 or not 0 < self.transient_crest_db <= 60:
            raise ValueError('transient thresholds out of bounds')
        if not 0 < self.min_independent_fraction <= 1:
            raise ValueError('independent fraction must be in (0, 1]')


def render_preroll(snapshot):
    """Batch-enhance raw history with current GCC direction and enabled gain.

    This does not mutate the live source engine and runs on the writer thread.
    The timestamp denotes the actual old samples, not the later trigger time.
    """
    raw = snapshot['raw']
    count, hop, channels = raw.shape
    nfft=len(snapshot['window']);latency=nfft-hop
    flat=np.pad(raw.reshape(-1,channels),((latency,0),(0,0)))
    block=np.stack([flat[i*hop:i*hop+nfft] for i in range(count)])
    spectrum = np.fft.rfft(block*snapshot['window'][None, :, None], axis=1)
    beam = np.einsum('nfm,fm->nf', spectrum, snapshot['weights'].conj())
    beam[:, 0] = beam[:, 0].real
    beam[:, -1] = beam[:, -1].real
    enhanced = np.fft.irfft(beam*snapshot['gain'][None, :], n=nfft, axis=1)
    enhanced*=snapshot.get('synthesis',np.ones(nfft))[None,:]
    audio=np.zeros((count-1)*hop+nfft)
    for i,frame in enumerate(enhanced):audio[i*hop:i*hop+nfft]+=frame
    # Only the emitted hop of each frame is complete; future overlap is absent.
    audio=audio[:count*hop]
    base = snapshot['raw_start']-latency
    start, end = snapshot['start'], snapshot['end']
    audio = audio[start-base:end-base]
    if len(audio) != end-start:
        raise ValueError('pre-roll history does not cover the requested interval')
    return np.round(np.clip(audio, -1, 32767/32768)*32768).astype('<i2').tobytes()


class EventRecorder:
    def __init__(self, session_folder, config=None, capture_start=0, history_provider=None,
                 *, start_worker=True, storage=None):
        self.config = config or EventConfig()
        self.storage=storage
        self.folder=Path(session_folder)
        self.root = Path(session_folder)/'sound_events'
        self.root.mkdir(parents=True, exist_ok=True)
        atomic_json(self.root/'config.json', asdict(self.config))
        self.capture_start = capture_start
        self.history_provider = history_provider
        self.sources = {}
        self.writers = {}
        self.work = queue.Queue(2048)
        self.thread = None
        self.error = None
        self.closed = False
        self.manifest = (storage.log(self.root/'events.jsonl',self.folder) if storage else
                         (self.root/'events.jsonl').open('a', encoding='utf-8', buffering=1))
        if start_worker:
            self.thread = threading.Thread(target=self._run, name='sound-event-writer', daemon=True)
            self.thread.start()

    def _enqueue(self, job):
        if self.error:
            raise RuntimeError('事件录音写入失败: '+self.error)
        if self.thread is None:
            self._handle(job)
        else:
            try:
                self.work.put_nowait(job)
            except queue.Full:
                raise RuntimeError('事件录音写盘积压；停止采集，避免悄悄丢失事件音频') from None

    def _log(self, event, **fields):
        self.manifest.write(json.dumps(dict(event=event, **fields), ensure_ascii=False,
                                       allow_nan=False)+'\n')

    def _handle(self, job):
        kind = job[0]
        if kind == 'open':
            _, name, metadata, prefix = job
            if self.storage:
                self.storage.ensure_writable()
                self.storage.register('event:'+str((self.root/name).relative_to(self.storage.root)),
                    self.folder,'event',[self.root/(name+suffix) for suffix in ('.wav','.json','.wav.tmp','.json.tmp')],
                    active=True,source=metadata['source_id'],start=metadata['start_sample'])
            handle = wave.open(str(self.root/(name+'.wav.tmp')), 'wb')
            handle.setnchannels(1)
            handle.setsampwidth(2)
            handle.setframerate(FS)
            state = dict(handle=handle, metadata=metadata, frames=0, checkpoint=0)
            self.writers[name] = state
            if prefix:
                data = render_preroll(prefix)
                handle.writeframesraw(data)
                state['frames'] += len(data)//2
        elif kind == 'write':
            _, name, data = job
            state = self.writers[name]
            state['handle'].writeframesraw(data)
            state['frames'] += len(data)//2
            if state['frames']-state['checkpoint'] >= FS:
                state['handle'].writeframes(b'')
                state['checkpoint'] = state['frames']
        elif kind == 'close':
            self._finish(job[1], job[2])
        elif kind == 'log':
            self._log(job[1], **job[2])
        else:
            raise ValueError('unknown event writer operation')

    def _finish(self, name, final):
        state = self.writers.pop(name)
        state['handle'].close()
        metadata = dict(state['metadata'], **final)
        expected = metadata['end_sample']-metadata['start_sample']
        if state['frames'] != expected:
            raise ValueError('event WAV length and metadata disagree')
        metadata.update(file=name+'.wav', sample_rate=FS, channels=1,
                        sample_width_bytes=2, duration_seconds=state['frames']/FS)
        os.replace(self.root/(name+'.wav.tmp'), self.root/(name+'.wav'))
        atomic_json(self.root/(name+'.json'), metadata)
        if self.storage:
            self.storage.register('event:'+str((self.root/name).relative_to(self.storage.root)),
                self.folder,'event',[self.root/(name+suffix) for suffix in ('.wav','.json','.wav.tmp','.json.tmp')],
                source=metadata['source_id'],start=metadata['start_sample'],end=metadata['end_sample'],
                analysis_start=metadata.get('analysis_start_sample'),analysis_end=metadata.get('analysis_end_sample'))
        self._log('part_saved', **metadata)
        descriptions = dict(silence_timeout='安静结束', duration_limit='达到时长上限，继续分存',
                            boot_stop='BOOT停止', data_gap='数据缺失，已收尾',
                            track_retired='轨迹结束')
        print('[事件保存] 声源%d：%s，%.2f秒，%s' %
              (metadata['source_id'],name+'.wav',metadata['duration_seconds'],
               descriptions.get(metadata['close_reason'],'监测结束')), flush=True)

    def _run(self):
        try:
            while True:
                job = self.work.get()
                try:
                    if job[0] == 'stop':
                        break
                    self._handle(job)
                finally:
                    self.work.task_done()
        except Exception as error:
            self.error = repr(error)
        finally:
            for name, state in list(self.writers.items()):
                try:
                    self._finish(name, dict(end_sample=state['metadata']['start_sample']+state['frames'],
                                            close_reason='writer_error' if self.error else 'monitor_stopped'))
                except Exception as error:
                    self.error = self.error or repr(error)
                    state['handle'].close()

    def _open_part(self, source_id, state, prefix=None):
        event = state['event']
        event['part'] += 1
        name = 'source_%03d_event_%04d_part_%03d' % (source_id, state['sequence'], event['part'])
        event['name'] = name
        event['part_start'] = event['cursor']
        event['missing_samples'] = 0
        event['direction_vector']=0j;event['direction_samples']=0
        event['localization_methods']=set();event['native_source_ids']=set()
        event['enhancement_methods']=set();event['enhancement_versions']=set();event['guidance_samples']=0
        metadata = dict(source_id=source_id, event_id='s%03d_e%04d' % (source_id, state['sequence']),
            part=event['part'], start_sample=event['cursor'], trigger_sample=event['onset'],
            confirmed_sample=event['confirmed'], trigger_kind=event['trigger_kind'],
            direction_deg=event['angle'], localization_method=state['localization'],
            enhancement_method=state['method'],enhancement_version=state['version'],
            requested_pre_roll_samples=round(self.config.pre_roll_seconds*FS) if event['part']==1 else 0,
            available_pre_roll_samples=max(0, event['onset']-event['cursor']) if event['part']==1 else 0,
            pre_roll_processing='retrospective_current_gcc_direction' if prefix else 'live_enhanced_history')
        self._enqueue(('open', name, metadata, prefix))
        if prefix:
            event['cursor'] = prefix['end']
            event['missing_samples'] += prefix.get('missing_samples', 0)

    def _close_part(self, state, reason):
        event = state['event']
        if event['name'] is not None:
            total=event['cursor']-event['part_start'];valid=event['direction_samples']
            resultant=abs(event['direction_vector'])/max(valid,1)
            angle=float(np.angle(event['direction_vector'],deg=True)%360) if valid else event['angle']
            methods=sorted(event['localization_methods'])
            self._enqueue(('close', event['name'], dict(end_sample=event['cursor'],
                close_reason=reason, missing_samples=event['missing_samples'],
                direction_deg=angle,direction_valid=bool(valid==total and valid>0 and resultant>.5),
                direction_valid_fraction=valid/max(total,1),
                direction_resultant=float(resultant),
                localization_method=methods[0] if len(methods)==1 else 'mixed_or_unconfirmed',
                localization_methods=methods,native_source_ids=sorted(event['native_source_ids']),
                enhancement_method=next(iter(event['enhancement_methods'])) if len(event['enhancement_methods'])==1 else 'mixed',
                enhancement_methods=sorted(event['enhancement_methods']),
                enhancement_version=max(event['enhancement_versions'],default=state['version']),
                direction_guidance_fraction=event['guidance_samples']/max(total,1),
                analysis_start_sample=max(event['part_start'],event['onset']),
                analysis_end_sample=min(event['last_sound_end'],event['cursor']))))
            event['name'] = None

    def _write(self, source_id, state, start, data, info):
        event = state['event']
        if start != event['cursor']:
            raise ValueError('event audio is not contiguous')
        remaining = len(data)//2
        offset = 0
        maximum = round(self.config.max_part_seconds*FS)
        while remaining:
            if event['name'] is None:
                self._open_part(source_id, state)
            room = maximum-(event['cursor']-event['part_start'])
            count = min(room, remaining)
            self._enqueue(('write', event['name'], data[offset*2:(offset+count)*2]))
            event['localization_methods'].add(info.get('localization_method',state['localization']))
            event['enhancement_methods'].add(info.get('enhancement_method',state['method']))
            event['enhancement_versions'].add(info.get('enhancement_version',state['version']))
            if info.get('direction_guidance_applied'):event['guidance_samples']+=count
            if info.get('direction_valid',True) and not info.get('data_gap',False):
                event['direction_vector']+=count*np.exp(1j*np.deg2rad(info['direction_deg']))
                event['direction_samples']+=count
                if info.get('native_source_id') is not None:event['native_source_ids'].add(info['native_source_id'])
            if info.get('data_gap', False):
                event['missing_samples'] += count
            event['cursor'] += count
            remaining -= count
            offset += count
            if event['cursor']-event['part_start'] == maximum:
                self._close_part(state, 'duration_limit')

    def _begin(self, source_id, state, info, trigger_kind, onset, confirmed):
        ring = state['ring']
        requested = max(self.capture_start, onset-round(self.config.pre_roll_seconds*FS))
        available = max(requested, ring[0][0])
        prefix = None
        if requested < available and self.history_provider:
            prefix = self.history_provider(source_id, requested, available)
        begin = prefix['start'] if prefix else available
        state['sequence'] += 1
        state['event'] = dict(onset=onset, confirmed=confirmed, angle=info['direction_deg'],
            trigger_kind=trigger_kind, cursor=begin, part=0, name=None,
            last_sound_end=confirmed, silence_gap_samples=0)
        self._enqueue(('log', 'event_start', dict(source_id=source_id,
            event_id='s%03d_e%04d' % (source_id,state['sequence']),
            start_sample=begin, trigger_sample=onset, confirmed_sample=confirmed,
            trigger_kind=trigger_kind)))
        self._open_part(source_id, state, prefix)
        for index, data, meta in ring:
            start = max(index, state['event']['cursor'])
            end = index+len(data)//2
            if end > start:
                self._write(source_id, state, start, data[(start-index)*2:], meta)

    def _end(self, source_id, state, reason):
        if state['event'] is None:
            return
        self._close_part(state, reason)
        self._enqueue(('log', 'event_end', dict(source_id=source_id,
            event_id='s%03d_e%04d' % (source_id,state['sequence']),
            end_sample=state['event']['cursor'], close_reason=reason)))
        state['event'] = None
        state['candidate'] = None
        state['on_samples'] = 0

    def feed(self, source_id, samples, info):
        if self.closed:
            raise RuntimeError('event recorder is closed')
        index, count = info['sample'], len(samples)
        state = self.sources.setdefault(source_id, dict(ring=deque(), event=None, sequence=0,
                                                        candidate=None, on_samples=0, expected=index,
                                                        consecutive_gap_samples=0,
                                                        method=info.get('enhancement_method','regularized_spatial_beamformer+wiener'),
                                                        version=info.get('enhancement_version',1),
                                                        localization=info.get('localization_method','multi_pair_gcc_phat')))
        if index != state['expected']:
            self._end(source_id, state, 'discontinuity')
            state['ring'].clear()
            state['candidate'] = None
            state['on_samples'] = state['consecutive_gap_samples'] = 0
        state['expected'] = index+count
        data = np.round(np.clip(samples, -1, 32767/32768)*32768).astype('<i2').tobytes()
        state['ring'].append((index, data, dict(info)))
        retain = round((self.config.pre_roll_seconds+self.config.start_confirm_seconds)*FS)+count*3
        while state['ring'] and state['ring'][0][0]+len(state['ring'][0][1])//2 <= index+count-retain:
            state['ring'].popleft()
        if info.get('data_gap', False):
            state['consecutive_gap_samples'] += count
            event=state['event']
            if event:
                # Preserve the sample clock with marked placeholders, not fake sound.
                event['silence_gap_samples'] += count
                self._write(source_id,state,index,data,info)
            if state['consecutive_gap_samples'] > round(self.config.data_gap_tolerance_seconds*FS):
                self._end(source_id, state, 'data_gap')
                state['candidate'] = None
                state['on_samples'] = 0
            return
        state['consecutive_gap_samples'] = 0
        evidence = bool(info.get('sound_evidence', info.get('active', False)))
        fraction = info.get('independent_fraction', 1.0 if evidence else 0.0)
        peak = float(np.max(abs(samples))) if count else 0
        rms = float(np.std(samples)) if count else 0
        peak_db = 20*np.log10(max(peak, 1e-8))
        crest_db = 20*np.log10(max(peak, 1e-8)/max(rms, 1e-8))
        transient = (fraction >= self.config.min_independent_fraction and
            ((peak_db >= self.config.transient_peak_dbfs and crest_db >= self.config.transient_crest_db)
             or (info.get('transient_candidate', False) and peak_db >= self.config.transient_peak_dbfs-12)))
        if state['event'] is None:
            if evidence:
                if state['candidate'] is None:
                    state['candidate'] = index
                state['on_samples'] += count
            else:
                state['candidate'] = None
                state['on_samples'] = 0
            if transient or state['on_samples'] >= round(self.config.start_confirm_seconds*FS):
                onset = index if transient else state['candidate']
                self._begin(source_id, state, info, 'transient' if transient else 'sustained',
                            onset, index+count)
            return
        event = state['event']
        if evidence or transient:
            event['last_sound_end'] = index+count
            event['silence_gap_samples'] = 0
        deadline = event['last_sound_end']+round(self.config.silence_seconds*FS)+event['silence_gap_samples']
        end = min(index+count, deadline)
        if end > index:
            self._write(source_id, state, index, data[:(end-index)*2], info)
        if index+count >= deadline:
            self._end(source_id, state, 'silence_timeout')

    def retire(self, source_id):
        state = self.sources.pop(source_id, None)
        if state:
            self._end(source_id, state, 'track_retired')

    def close(self, reason='monitor_stopped'):
        if self.closed:
            return
        self.closed = True
        try:
            for source_id, state in self.sources.items():
                self._end(source_id, state, reason)
        finally:
            if self.thread:
                if self.thread.is_alive():
                    self.work.put(('stop',), timeout=5)
                self.thread.join(timeout=10)
                if self.thread.is_alive():
                    raise RuntimeError('event writer did not stop')
            self.manifest.close()
        if self.error:
            raise RuntimeError('事件录音写入失败: '+self.error)
