"""Atomic WAV handoff to an external detector; never runs a pretend model."""
from dataclasses import dataclass, asdict
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
import binascii
import json
import math
import os
import queue
import secrets
import threading
import time
import uuid
import wave

import numpy as np

FS = 48000


def replace_handoff_file(source, destination):
    """Retry brief Windows locks held by the detector or a status reader."""
    for delay in (0.01, 0.02, 0.04, 0.08, 0.16):
        try:
            os.replace(source, destination)
            return
        except PermissionError as error:
            if getattr(error, 'winerror', None) not in (5, 32, 33):
                raise
            time.sleep(delay)
    os.replace(source, destination)


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    replace_handoff_file(temporary, path)


def command_packet(sequence, command):
    body = ('AE1 %d %s' % (sequence, command)).encode('ascii')
    return body + ('*%04X\n' % binascii.crc_hqx(body, 0)).encode('ascii')


class BoardLink:
    """One serial owner, bounded writes and explicit firmware acknowledgements."""
    def __init__(self, device):
        self.device = device
        self.lock = threading.Lock()
        self.sequence = secrets.randbelow(0x7fff0000)
        self.last_ack = None
        self.last_ping = None
        self.acknowledgements = {}
        self.indicator_allowed = True
        self.last_error = None
        self.pending = {}
        self.recording_ack = None
        self.protocol_ready = False

    def send(self, command):
        with self.lock:
            if command.startswith('MASK ') and not self.indicator_allowed:
                parts=command.split()
                command='MASK 000000000 '+(parts[2] if len(parts)>2 else '1000')
            self.sequence += 1
            sequence = self.sequence
            packet = command_packet(sequence, command)
            try:
                written = self.device.write(packet)
                if written != len(packet):
                    raise OSError('partial USB command write')
                self.last_error = None
                self.pending[sequence] = command
                # Lost ACKs must not grow this diagnostic registry forever.
                while len(self.pending) > 32:
                    del self.pending[min(self.pending)]
                return sequence
            except (OSError, TimeoutError) as error:
                self.last_error = str(error)
                return None

    def handle_log(self, message):
        parts = message.split()
        if len(parts) >= 5 and parts[:2] == ['AE1', 'ACK']:
            try:
                sequence = int(parts[2])
            except ValueError:
                return
            with self.lock:
                command = self.pending.pop(sequence, None)
                if command is not None:
                    self.last_ack = dict(sequence=sequence, command=command,
                                         ok=parts[3] == 'OK', received_at=time.time())
                    if command.startswith('MASK ') and len(parts) == 6 and parts[4] == 'MASK':
                        try:
                            self.last_ack['applied_mask'] = '%09X' % int(parts[5], 16)
                        except ValueError:
                            pass
                    if command == 'PING':
                        fields=dict(item.split('=',1) for item in parts[5:] if '=' in item)
                        ping=dict(sequence=sequence,ok=parts[3]=='OK',received_at=time.time())
                        for key in ('proto','port','rssi','buffers'):
                            try:ping[key]=int(fields[key])
                            except (KeyError,ValueError):pass
                        if 'ip' in fields:
                            import ipaddress
                            try:ping['ip']=str(ipaddress.IPv4Address(fields['ip']))
                            except ValueError:pass
                        self.last_ping=ping
                    if parts[3] == 'OK':
                        self.protocol_ready = True
                        if command.startswith('REC '):
                            self.recording_ack = command == 'REC 1'
                    self.acknowledgements[sequence]=dict(self.last_ack)
                    while len(self.acknowledgements)>64:
                        del self.acknowledgements[min(self.acknowledgements)]

    def set_mask(self, mask, ttl_ms=5000):
        return self.send('MASK %09X %d' % (mask, ttl_ms))


@dataclass
class PipelineConfig:
    window_seconds: float = 2.0
    hop_seconds: float = 1.0
    model_sample_rate: int = 48000
    result_timeout_seconds: float = 30.0
    alarm_hold_seconds: float = 5.0
    max_pending: int = 64
    publish_queue_size: int = 8
    max_direction_spread_deg: float = 20.0
    allow_test_results: bool = False
    close_result_grace_seconds: float = 0.0
    enable_fault_led: bool = True
    reference_led_offset_steps: int = 0
    indicator_offset_steps: int = 0

    def __post_init__(self):
        for name in ('window_seconds', 'hop_seconds', 'result_timeout_seconds',
                     'alarm_hold_seconds', 'max_direction_spread_deg'):
            value = getattr(self, name)
            if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
                raise ValueError('%s must be finite and positive' % name)
        if self.hop_seconds > self.window_seconds or self.window_seconds > 60:
            raise ValueError('require hop <= window <= 60 seconds')
        if type(self.model_sample_rate) is not int or self.model_sample_rate not in (8000, 12000, 16000, 24000, 48000):
            raise ValueError('model_sample_rate must be 8000/12000/16000/24000/48000')
        if not 1 <= self.max_pending <= 1024 or not 1 <= self.publish_queue_size <= 128:
            raise ValueError('pending/queue bounds are invalid')
        if type(self.max_pending) is not int or type(self.publish_queue_size) is not int:
            raise ValueError('pending/queue sizes must be integers')
        if type(self.allow_test_results) is not bool:
            raise ValueError('allow_test_results must be a boolean')
        if type(self.enable_fault_led) is not bool:
            raise ValueError('enable_fault_led must be a boolean')
        if type(self.indicator_offset_steps) is not int or not -18 <= self.indicator_offset_steps <= 18:
            raise ValueError('indicator_offset_steps must be an integer from -18 to 18')
        if type(self.reference_led_offset_steps) is not int or not -18 <= self.reference_led_offset_steps <= 18:
            raise ValueError('reference_led_offset_steps must be an integer from -18 to 18')
        if isinstance(self.close_result_grace_seconds,bool) or not math.isfinite(self.close_result_grace_seconds) or not 0<=self.close_result_grace_seconds<=self.result_timeout_seconds:
            raise ValueError('close_result_grace_seconds must be 0..result_timeout_seconds')
        for seconds in (self.window_seconds, self.hop_seconds):
            if abs(seconds*self.model_sample_rate-round(seconds*self.model_sample_rate)) > 1e-6:
                raise ValueError('window and hop must contain whole model samples')


def model_pcm(native_pcm, sample_rate):
    """Downsample a COPY with a low-pass FIR; retain native raw recordings."""
    if sample_rate == FS:
        return native_pcm
    factor = FS // sample_rate
    x = np.frombuffer(native_pcm, '<i2').astype(float)
    taps = np.arange(-96, 97)
    cutoff = .45/factor
    kernel = 2*cutoff*np.sinc(2*cutoff*taps)*np.hamming(len(taps))
    kernel /= kernel.sum()
    filtered = np.convolve(np.pad(x, (96, 96), mode='edge'), kernel, mode='valid')[::factor]
    return np.round(np.clip(filtered, -32768, 32767)).astype('<i2').tobytes()


class FaultPipeline:
    def __init__(self, session_folder, config=None, link=None, *, start_worker=True,
                 storage=None, raw_context=None, localization_method='multi_pair_gcc_phat',
                 live_source_provider=None, strict_publish=False, model_input='enhanced_source',
                 window_grid_start=None, allow_source_pauses=False, joint_sources=0):
        self.folder = Path(session_folder)
        self.config = config or PipelineConfig()
        self.link = link
        self.storage=storage
        self.raw_context=raw_context
        self.live_source_provider=live_source_provider
        self.strict_publish=strict_publish
        self.model_input=model_input
        self.joint_sources=joint_sources
        self.raw_window=dict(buffer=bytearray(), start=0, expected=0, sequence=0)
        self.window_grid_start = window_grid_start
        self.allow_source_pauses = allow_source_pauses
        self.direction_windows = {}
        self.direction_window_changed = False
        self.session_id = self.folder.name + '_' + uuid.uuid4().hex[:8]
        self.root = self.folder / 'handoff'
        for name in ('requests', 'audio', 'results', 'processed', 'processed_requests', 'rejected', 'expired'):
            (self.root/name).mkdir(parents=True, exist_ok=True)
        self.events = (storage.log(self.root/'pipeline_events.jsonl',self.folder) if storage else
                       self.root.joinpath('pipeline_events.jsonl').open('a', encoding='utf-8', buffering=1))
        self.streams = {}
        self.latest = {}
        self.lock = threading.Lock()
        self.work = queue.Queue(self.config.publish_queue_size)
        self.pending = {}
        self.alarms = {}
        self.last_result_sample = {}
        self.last_diagnosis = None
        self.last_detection = None
        self.stop = threading.Event()
        self.worker_error = None
        self.dropped_windows = 0
        self.last_mask = None
        self.last_mask_time = 0
        self.last_mask_sequence = None
        self.last_led_ack_time = 0
        self.board_led = {'state': 'off', 'mask': '000000000'}
        self.thread = None
        self.closed = False
        self.closing = False
        atomic_json(self.root/'session.json', dict(protocol='acousticeye.file.v1',
                    session_id=self.session_id, config=asdict(self.config),
                    localization=localization_method, sample_rate=FS, model_input=self.model_input))
        if start_worker:
            self.thread = threading.Thread(target=self._run, name='fault-handoff', daemon=True)
            self.thread.start()

    def event(self, kind, **fields):
        self.events.write(json.dumps(dict(event=kind, utc=datetime.now(timezone.utc).isoformat(),
                                         **fields), ensure_ascii=False, allow_nan=False)+'\n')


    def feed_joint_raw(self, index, samples):
        state = self.raw_window
        if index != state["expected"]:
            state["buffer"].clear()
            state["start"] = index
        state["expected"] = index + len(samples)
        state["buffer"].extend(np.rint(np.clip(samples, -1, 32767/32768)*32768).astype("<i2").tobytes())
        length = round(self.config.window_seconds * FS)
        hop = round(self.config.hop_seconds * FS)
        while len(state["buffer"]) >= length*8:
            start = state["start"]
            state["sequence"] += 1
            segment = f"{self.session_id}_s001_{state['sequence']:08d}"
            audio = bytes(state["buffer"][:length*8])
            level = float(np.sqrt(np.mean((np.frombuffer(audio, '<i2').astype(np.float32)/32768)**2)))
            request = dict(protocol='acousticeye.file.v1', session_id=self.session_id,
                source_id=1, segment_id=segment, start_sample=start, end_sample=start+length,
                direction_deg=None, direction_valid=False, native_source_ids=[], missing_samples=0,
                sample_rate=FS, capture_sample_rate=FS, channels=4, sample_width_bytes=2,
                model_input='raw_four_joint', joint_sources=self.joint_sources,
                active_fraction=float(level >= 1e-4), separation_ready_fraction=1.,
                output_dbfs=round(20*math.log10(max(level, 1e-8)), 2),
                created_at=datetime.now(timezone.utc).isoformat(), audio_path='audio/'+segment+'.wav')
            try:
                self.work.put_nowait((request, audio))
            except queue.Full:
                self.dropped_windows += 1
            del state["buffer"][:hop*8]
            state["start"] += hop

    def feed(self, source_id, samples, info):
        if self.worker_error:
            raise RuntimeError('故障切片后台失败: '+self.worker_error)
        index, count = info['sample'], len(samples)
        with self.lock:
            self.latest[source_id] = dict(angle=info['direction_deg'], updated=time.monotonic(),
                active=bool(info['active']), native_source_id=info.get('native_source_id'))
        state = self.streams.get(source_id)
        hop = round(self.config.hop_seconds*FS)
        # A withheld hybrid track may return with the same ID. Keep its
        # request sequence while starting a new contiguous audio window.
        resumed = state is not None and self.allow_source_pauses and index > state['expected']
        if state is None or resumed:
            sequence = state['sequence'] if resumed else 0
            if self.window_grid_start is not None:
                offset = (self.window_grid_start - index) % hop
                if offset >= count:
                    return
                index += offset
                count -= offset
                samples = samples[offset:]
            state = dict(buffer=bytearray(), start=index, expected=index, frames=deque(), sequence=sequence)
            self.streams[source_id] = state
        if index != state['expected']:
            raise ValueError('non-contiguous source audio')
        state['buffer'].extend(np.round(np.clip(samples, -1, 32767/32768)*32768).astype('<i2').tobytes())
        state['expected'] += count
        state['frames'].append((index, index+count, dict(info)))
        window = round(self.config.window_seconds*FS)
        while len(state['buffer']) >= window*2:
            begin, end = state['start'], state['start']+window
            frames = [(max(a, begin), min(b, end), meta) for a, b, meta in state['frames']
                      if a < end and b > begin]
            angles = np.array([m['direction_deg'] for _, _, m in frames])
            weights = np.array([b-a for a, b, _ in frames])
            vector = np.sum(weights*np.exp(1j*np.deg2rad(angles)))
            angle = float(np.angle(vector, deg=True) % 360)
            spread = float(np.max(abs((angles-angle+180) % 360-180)))
            missing = sum(b-a for a, b, m in frames if m.get('data_gap', False))
            state['sequence'] += 1
            segment_id = '%s_s%03d_%08d' % (self.session_id, source_id, state['sequence'])
            audio = bytes(state['buffer'][:window*2])
            signal = np.frombuffer(audio, '<i2').astype(float)/32768
            request = dict(protocol='acousticeye.file.v1', session_id=self.session_id,
                source_id=source_id, segment_id=segment_id,
                start_sample=begin, end_sample=end, time_start_s=begin/FS, time_end_s=end/FS,
                direction_deg=round(angle, 2) % 360, direction_spread_deg=round(spread, 2),
                direction_valid=bool(spread <= self.config.max_direction_spread_deg and missing == 0
                                     and abs(vector)/max(float(weights.sum()), 1) > .5
                                     and all(m.get('direction_valid',True) for _,_,m in frames)),
                missing_samples=missing, sample_rate=self.config.model_sample_rate,
                capture_sample_rate=FS,sample_index_basis='capture_sample_clock', model_input=self.model_input,
                localization_methods=sorted({m.get('localization_method','multi_pair_gcc_phat') for _,_,m in frames}),
                direction_valid_fraction=float(sum(b-a for a,b,m in frames if m.get('direction_valid',True) and not m.get('data_gap',False))/max(sum(weights),1)),
                native_source_ids=sorted({m['native_source_id'] for _,_,m in frames if m.get('native_source_id') is not None}),
                enhancement_methods=sorted({m.get('enhancement_method','regularized_spatial_beamformer+wiener') for _,_,m in frames}),
                direction_guidance_fraction=float(sum(b-a for a,b,m in frames if m.get('direction_guidance_applied'))/max(sum(weights),1)),
                channels=1, sample_width_bytes=2, sample_format='PCM_S16LE',
                active_fraction=sum(b-a for a,b,m in frames if m['active'])/window,
                output_dbfs=round(float(20*np.log10(max(float(np.std(signal)), 1e-8))), 2),
                clipping_fraction=float(np.mean(abs(signal) >= 32767/32768)),
                localization_method=frames[-1][2].get('localization_method','multi_pair_gcc_phat'),
                enhancement_method=frames[-1][2].get('enhancement_method','regularized_spatial_beamformer+wiener'),
                enhancement_version=frames[-1][2].get('enhancement_version',1),
                separation_ready_fraction=sum(b-a for a,b,m in frames if m.get('separation_ready',True))/window,
                algorithmic_latency_samples=max(m.get('algorithmic_latency_samples',256) for _,_,m in frames),
                processing_backlog_samples=max(m.get('processing_backlog_samples',0) for _,_,m in frames),
                created_at=datetime.now(timezone.utc).isoformat(),
                audio_path='audio/'+segment_id+'.wav')
            try:
                self.work.put_nowait((request, audio))
            except queue.Full:
                if self.strict_publish:raise RuntimeError('模型切片发布队列已满；停止以避免静默遗漏模型输入') from None
                self.dropped_windows += 1
            del state['buffer'][:hop*2]
            state['start'] += hop
            while state['frames'] and state['frames'][0][1] <= state['start']:
                state['frames'].popleft()

    def retire(self, source_id):
        self.streams.pop(source_id, None)
        with self.lock:
            self.latest.pop(source_id, None)

    def record_direction_result(self, request, **result):
        if self.window_grid_start is None:
            return
        interval = request['start_sample'], request['end_sample']
        if interval not in self.direction_windows and len(self.direction_windows) >= self.config.max_pending:
            if interval < min(self.direction_windows):
                return
            del self.direction_windows[min(self.direction_windows)]
        self.direction_windows.setdefault(interval, {})[request['source_id']] = dict(
            source_id=request['source_id'], segment_id=request['segment_id'],
            direction_deg=request['direction_deg'] if request['direction_valid'] else None, **result)
        self.direction_window_changed = True

    def most_recent_direction_window(self):
        if self.direction_windows:
            finished = [key for key, rows in self.direction_windows.items()
                        if any(row['state'] != 'pending' for row in rows.values())]
            start, end = max(finished or self.direction_windows)
            rows = self.direction_windows[(start, end)]
            return dict(start_sample=start, end_sample=end, sources=[rows[key] for key in sorted(rows)])

    def publish_one(self):
        try:
            request, audio = self.work.get_nowait()
        except queue.Empty:
            return False
        try:
            if len(self.pending) >= self.config.max_pending:
                if self.strict_publish:raise RuntimeError('模型待返回任务达到上限；停止以避免静默遗漏模型输入')
                self.event('window_skipped', segment_id=request['segment_id'], reason='model_backlog')
                return True
            path = self.root/request['audio_path']
            temporary = path.with_suffix('.wav.tmp')
            if self.storage:
                self.storage.ensure_writable()
                key=request['segment_id']
                related=[path,temporary]+[self.root/name/(key+'.json') for name in
                    ('requests','results','processed','processed_requests','rejected','expired')]
                related += [p.with_suffix('.json.tmp') for p in related if p.suffix=='.json']
                self.storage.register(key,self.folder,'model',related,status='pending',active=True,
                    source=request['source_id'],start=request['start_sample'],end=request['end_sample'])
            with wave.open(str(temporary), 'wb') as wav:
                wav.setnchannels(request['channels'])
                wav.setsampwidth(2)
                wav.setframerate(self.config.model_sample_rate)
                wav.writeframes(audio if request['channels']==4 else model_pcm(audio, self.config.model_sample_rate))
            replace_handoff_file(temporary, path)
            # The JSON is the ready marker; the WAV is already closed.
            atomic_json(self.root/'requests'/(request['segment_id']+'.json'), request)
            self.pending[request['segment_id']] = (request, time.monotonic())
            self.record_direction_result(request, state='pending')
            self.event('request_ready', segment_id=request['segment_id'])
            return True
        finally:
            self.work.task_done()


    def apply_joint_result(self, request, result, now):
        details = result.get('model_details')
        events = details.get('joint_events', []) if isinstance(details, dict) else []
        if not isinstance(events, list) or len(events)>(36 if self.joint_sources<0 else self.joint_sources):
            raise ValueError('Invalid joint result list')
        for row in events:
            if (not isinstance(row, dict) or type(row.get('angle')) is not int or not 0 <= row['angle'] < 360
                    or 'track_id' in row and (type(row['track_id']) is not int or row['track_id'] < 1)
                    or type(row.get('verified')) is not bool
                    or type(row.get('location_valid')) is not bool or type(row.get('is_fault')) is not bool
                    or not isinstance(row.get('label'), str) or len(row['label']) > 128):
                raise ValueError('Invalid joint direction or result')
        if request['end_sample'] <= self.last_result_sample.get(1, -1):
            return 'out_of_order'
        self.last_result_sample[1] = request['end_sample']
        if not isinstance(details, dict) or 'joint_events' not in details:
            return 'joint_result_missing'
        expired = now-self.pending[request['segment_id']][1] > self.config.result_timeout_seconds
        late_for_board = self.link is not None and (self.closing or not getattr(self.link,'enabled',True)
                         or self.raw_window['expected']-request['end_sample'] > 2*FS)
        if expired or late_for_board:
            return 'joint_result_stale'
        valid = [row for row in events if row['verified'] and row['is_fault'] and row['location_valid']]
        if self.config.enable_fault_led and not result.get('review_only') and not result.get('test_result'):
            from joint_tracking import distance
            offset = self.config.indicator_offset_steps+(self.config.reference_led_offset_steps if details.get('reference_mode') is True else 0)
            alarms = {}
            for row in valid:
                angle = row['angle']
                key = row.get('track_id',angle//10+1)
                nominal_led = angle//10
                old = self.alarms.get(key)
                if old and old['until'] > now and distance(angle,old['nominal_led']*10+5) <= 8:
                    nominal_led = old['nominal_led']
                led = (nominal_led+offset) % 36
                alarms[key] = dict(until=now+self.config.alarm_hold_seconds,led=led,nominal_led=nominal_led,
                    led_offset_steps=offset,direction_deg=angle,label=row['label'],
                    segment_id=request['segment_id'],native_source_id=None)
            self.alarms = alarms
        else:
            self.alarms.clear()
        return None if any(row['verified'] for row in events) and not result.get('review_only') else 'joint_review_only'

    def accept_result(self, result, now=None, *, defer_release=False):
        now = time.monotonic() if now is None else now
        if not isinstance(result, dict):
            raise ValueError('result must be a JSON object')
        # Validate the entire payload before mutating alarms or consuming a job.
        # json.loads otherwise accepts non-standard NaN in optional fields.
        json.dumps(result, allow_nan=False)
        if result.get('protocol') != 'acousticeye.result.v1':
            raise ValueError('unsupported result protocol')
        segment_id = result.get('segment_id')
        if not isinstance(segment_id, str) or segment_id not in self.pending:
            raise ValueError('unknown, duplicate or expired segment_id')
        request, published = self.pending[segment_id]
        if (result.get('session_id') != self.session_id or
                type(result.get('source_id')) is not int or result['source_id'] != request['source_id']):
            raise ValueError('session/source mismatch')
        if type(result.get('is_fault')) is not bool:
            raise ValueError('is_fault must be a boolean')
        score = result.get('score')
        if type(score) not in (int, float) or not math.isfinite(score):
            raise ValueError('score must be a finite number; it need not be a probability')
        label = result.get('label')
        if not isinstance(label, str) or not label.strip() or len(label) > 128:
            raise ValueError('label must contain 1..128 characters')
        if type(result.get('test_result', False)) is not bool:
            raise ValueError('test_result must be a boolean')
        if result.get('test_result', False) and not self.config.allow_test_results:
            raise ValueError('manual test results are disabled in this production session')
        review_only = result.get('review_only', False)
        if type(review_only) is not bool:
            raise ValueError('review_only must be a boolean')
        source_id = request['source_id']
        with self.lock:
            current = self.latest.get(source_id)
        if self.live_source_provider is not None:
            current=self.live_source_provider(source_id)
        reason = None
        if self.joint_sources:
            reason = self.apply_joint_result(request, result, now)
        elif now-published > self.config.result_timeout_seconds:
            reason = 'result_expired'
        elif request['end_sample'] <= self.last_result_sample.get(source_id, -1):
            reason = 'out_of_order'
        elif request['missing_samples']:
            reason = 'audio_gap'
        elif review_only:
            reason = 'model_review_only'
        elif not request['direction_valid']:
            reason = 'uncertain_direction'
        elif self.link is not None and not getattr(self.link,'enabled',True):
            reason = 'recording_stopped'
        elif current is None or now-current['updated'] > self.config.result_timeout_seconds:
            reason = 'source_retired'
        elif not current.get('active',True):
            reason = 'source_inactive'
        elif (current.get('native_source_id') is not None and request['native_source_ids']
              and current['native_source_id'] not in request['native_source_ids']):
            reason = 'source_identity_changed'
        elif abs((current['angle']-request['direction_deg']+180) % 360-180) > self.config.max_direction_spread_deg:
            reason = 'direction_changed'
        del self.pending[segment_id]
        if self.storage:
            try:
                if review_only:
                    self.storage.mark_unreviewed(segment_id, 'model_review_only')
                else:
                    self.storage.record_verdict(self.folder,request,result)
                    if result['is_fault'] and not result.get('test_result') and self.raw_context:
                        self.raw_context(request)
            except Exception as error:
                raise RuntimeError('存储模型结果或故障证据失败: '+str(error)) from error
        request_path = self.root/'requests'/(segment_id+'.json')
        if request_path.exists():
            replace_handoff_file(request_path, self.root/'processed_requests'/request_path.name)
        if reason is None and not self.joint_sources:
            self.last_result_sample[source_id] = request['end_sample']
            if result['is_fault'] and self.config.enable_fault_led:
                angle = current['angle'] % 360
                old_alarm = self.alarms.get(source_id)
                self.alarms[source_id] = dict(until=now+self.config.alarm_hold_seconds,
                    led=(int(angle/10)+self.config.indicator_offset_steps)%36, nominal_led=int(angle/10), direction_deg=round(angle, 2), label=label,
                    native_source_id=current.get('native_source_id'), segment_id=segment_id)
                if old_alarm is None or old_alarm['led'] != self.alarms[source_id]['led']:
                    indicator = '等待板子回执' if self.link else '离线灯位计算'
                    print('[故障方向] 声源%d %.1f°，灯位%d，%s。'
                          % (source_id, angle, self.alarms[source_id]['led'], indicator), flush=True)
            else:
                self.alarms.pop(source_id, None)
            print('[模型结果] 声源%d %s：%s，分数 %.4f' %
                  (source_id, '故障' if result['is_fault'] else '正常', label, score), flush=True)
        self.event('model_result', segment_id=segment_id, source_id=source_id,
                   result=result, led_eligible=reason is None and self.config.enable_fault_led, reason=reason)
        self.last_diagnosis = dict(source_id=source_id,label=label,is_fault=result['is_fault'],
            review_only=review_only,direction_deg=request['direction_deg'] if request['direction_valid'] else None,
            end_sample=request['end_sample'],indicator_reason=reason)
        if self.joint_sources and (self.last_detection is None or request['end_sample'] > self.last_detection['end_sample']):
            from scene_status import detection_result
            self.last_detection = detection_result(result, request, reason)
            self.last_detection['update_seconds']=self.config.hop_seconds
        self.record_direction_result(request, state='review' if review_only or reason else 'confirmed',
                                     label=label, is_fault=result['is_fault'], indicator_reason=reason)
        if self.storage and not defer_release:
            self.storage.release(segment_id)
        return reason

    def poll_results(self):
        for path in list((self.root/'results').glob('*.json'))[:32]:
            accepted_id = None
            try:
                if path.stat().st_size > 65536:
                    raise ValueError('result is larger than 64 KiB')
                result = json.loads(path.read_text(encoding='utf-8'))
                reason = self.accept_result(result, defer_release=True)
                accepted_id = result['segment_id']
                destination = 'processed'
                if reason:
                    self.event('historical_result', file=path.name, reason=reason)
            except (ValueError, OSError, TypeError) as error:
                destination = 'rejected'
                self.event('result_rejected', file=path.name, reason=str(error))
            target = self.root/destination/path.name
            result_owner = None
            if self.storage:
                result_owner = self.storage.track_result(self.folder,target,accepted_id or path.stem)
            try:
                replace_handoff_file(path, target)
            except FileNotFoundError:
                self.event('result_disappeared', file=path.name)
            finally:
                if self.storage:
                    if accepted_id:self.storage.release(accepted_id)
                    if result_owner:self.storage.release(result_owner)

    def maintain(self, now=None):
        now = time.monotonic() if now is None else now
        for segment_id, (request, published) in list(self.pending.items()):
            if now-published > self.config.result_timeout_seconds:
                del self.pending[segment_id]
                path = self.root/'requests'/(segment_id+'.json')
                if path.exists():
                    replace_handoff_file(path, self.root/'expired'/path.name)
                self.event('model_timeout', segment_id=segment_id)
                self.record_direction_result(request, state='unreviewable')
                if self.storage:
                    self.storage.mark_unreviewed(segment_id,'model_timeout')
                    self.storage.release(segment_id)
        with self.lock:
            current_sources = dict(self.latest)
        if not self.joint_sources and self.live_source_provider is not None:
            current_sources={key:self.live_source_provider(key) for key in list(current_sources)}
        if self.link is not None and not getattr(self.link,'enabled',True):current_sources={}
        for source_id, alarm in list(self.alarms.items()):
            if self.joint_sources:
                if alarm['until'] <= now or self.closing or self.link is not None and not getattr(self.link,'enabled',True):
                    del self.alarms[source_id]
                continue
            current = current_sources.get(source_id)
            if (alarm['until'] <= now or current is None or not current.get('active',True) or
                    current.get('native_source_id') != alarm['native_source_id'] or
                    abs((current['angle']-alarm.get('nominal_led',alarm['led'])*10+180) % 360-180) > 25):
                del self.alarms[source_id]
        mask = 0
        for alarm in self.alarms.values():
            mask |= 1 << alarm['led']
        changed = mask != self.last_mask
        ack = self.link.last_ack if self.link else None
        feedback_changed = False
        if (mask and not changed and ack and self.last_mask_sequence == ack['sequence']
                and self.board_led.get('applied_sequence') != ack['sequence']):
            state = ('acknowledged' if ack.get('ok') and ack.get('applied_mask') == '%09X' % mask
                     else 'not_applied')
            self.last_led_ack_time = now
            self.board_led.update(applied_sequence=ack['sequence'], applied_mask=ack.get('applied_mask'))
            if state != self.board_led['state']:
                self.board_led['state'] = state
                self.event('board_led_feedback', **self.board_led)
                print('[板子回执] %s，灯掩码 %s' %
                      ('已应用' if state == 'acknowledged' else '未确认应用', '%09X' % mask), flush=True)
                feedback_changed = True
        elif mask and self.board_led['state'] == 'acknowledged' and now-self.last_led_ack_time >= 5:
            self.board_led['state'] = 'awaiting_ack'
            feedback_changed = True
        send_due = changed or now-self.last_mask_time >= 1
        if send_due:
            self.last_mask_sequence = (self.link.set_mask(mask)
                                       if self.link and self.config.enable_fault_led else None)
            if changed or (mask and self.last_mask_sequence is None):
                state = 'off' if not mask else 'awaiting_ack' if self.last_mask_sequence is not None else 'unavailable'
                self.board_led = dict(state=state, mask='%09X' % mask, sequence=self.last_mask_sequence)
            self.last_mask, self.last_mask_time = mask, now
        if send_due or feedback_changed or self.direction_window_changed:
            atomic_json(self.root/'status.json', dict(
                session_id=self.session_id, pending=len(self.pending),
                alarms=self.alarms, led_mask='%09X' % mask,
                last_diagnosis=self.last_diagnosis, last_detection=self.last_detection,
                direction_window=self.most_recent_direction_window(),
                dropped_windows=self.dropped_windows, worker_error=self.worker_error,
                board_ack=ack, board_led=self.board_led,
                board_error=self.link.last_error if self.link else None,
                detector_state=('closing_waiting_for_external_results' if self.closing else
                                'waiting_for_external_results' if self.pending else 'collecting')))
            self.direction_window_changed = False

    def _run(self):
        try:
            while not self.stop.is_set() or not self.work.empty():
                self.maintain()
                self.publish_one()
                self.poll_results()
                self.stop.wait(.02)
        except Exception as error:
            self.worker_error = f'{type(error).__name__}: {error}'
            self.event('worker_failed', error=self.worker_error)

    def close(self):
        if self.closed:
            return
        self.closed = True
        self.closing=True
        if self.thread and self.config.close_result_grace_seconds:
            deadline=time.monotonic()+self.config.close_result_grace_seconds
            while (self.pending or self.work.unfinished_tasks) and time.monotonic()<deadline and not self.worker_error:
                self.stop.wait(.05)
        self.stop.set()
        if self.thread:
            self.thread.join(timeout=10)
            if self.thread.is_alive():
                raise RuntimeError('fault handoff worker did not stop')
        else:
            while self.publish_one():
                pass
        self.alarms.clear()
        if self.link and self.config.enable_fault_led:
            self.link.set_mask(0, ttl_ms=1000)
        atomic_json(self.root/'status.json', dict(
            session_id=self.session_id, pending=len(self.pending), alarms={},
            led_mask='000000000', detector_state='session_closed',
            last_diagnosis=self.last_diagnosis, last_detection=self.last_detection,
            direction_window=self.most_recent_direction_window(),
            board_led={'state': 'off', 'mask': '000000000'},
            dropped_windows=self.dropped_windows, worker_error=self.worker_error,
            board_ack=self.link.last_ack if self.link else None,
            board_error=self.link.last_error if self.link else None))
        self.event('session_closed', pending=len(self.pending),
                   dropped_windows=self.dropped_windows, worker_error=self.worker_error,
                   unfinished_sources=list(self.streams),
                   partial_tail_policy='retained_in_events_when_available_not_submitted' if self.storage else
                                       'retained_in_continuous_wav_not_submitted')
        self.events.close()
        if self.worker_error:
            raise RuntimeError('fault handoff worker failed: '+self.worker_error)
