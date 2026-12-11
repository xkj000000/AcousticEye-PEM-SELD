"""Local workbench controls for the existing Wi-Fi capture and diagnosis process."""
import json
import math
from pathlib import Path
from queue import Empty, SimpleQueue
import secrets
import subprocess
import sys
import tempfile
import threading
import time

from configure_wifi import board_ports, provision, wifi_command
from monitor_replay import DATASETS
from storage_manager import StorageConfig
from fault_pipeline import atomic_json, PipelineConfig
from wifi_transport import load_wifi_config, wifi_config_path

MODELS = ('Industrial', 'BearingPlayback', 'JointAirCompressor', 'Ensemble', 'ImprovedConvLSTM', 'Deep-CNN', 'RobustAirCompressor')
EVENT_PREFIX = 'WORKBENCH_CONTROL '
RECORD_ACTIONS = {'record': 'REC 1', 'save': 'REC 0'}
MAX_CALIBRATION = 64 * 1024
STORAGE_FIELDS = ('auto_delete_enabled','normal_retention_seconds','fault_retention_days',
                  'unreviewed_retention_hours','unreviewed_max_gb','max_total_gb','min_free_gb')


class LiveControl:
    """Own only the receiver launched from this workbench."""

    def __init__(self, root):
        self.root = root
        self.lock = threading.Lock()
        self.process = None
        self.state = 'idle'
        self.settings = None
        self.pending = None
        self.error = None
        self.wifi_error = None
        self.configuring = False
        self.device = None
        self.indicator_enabled = None

    def status(self):
        with self.lock:
            state = dict(state=self.state, pending=self.pending, error=self.error,
                         configuring=self.configuring, wifi_error=self.wifi_error,
                         settings=self.settings,device=self.device,indicator_enabled=self.indicator_enabled,
                         capabilities=['probe','indicator-on','indicator-off','configure-storage','configure-indicator'])
        try:
            config = load_wifi_config(wifi_config_path(self.root))
            state['wifi'] = {key: config.get(key) for key in ('ssid', 'host', 'port')}
        except (OSError, ValueError):
            state['wifi'] = None
        try:
            state['storage'] = self.storage_settings()
        except (OSError, ValueError, TypeError) as error:
            state['storage'] = None
            state['storage_error'] = str(error)
        try:
            state['indicator']=self.indicator_settings()
        except (OSError,ValueError,TypeError) as error:
            state['indicator']=None
            state['indicator_error']=str(error)
        return state

    def indicator_settings(self):
        config=PipelineConfig(**json.loads((self.root/'learned_fault_pipeline_config.json').read_text(encoding='utf-8')))
        return dict(enable_fault_led=config.enable_fault_led,indicator_offset_steps=config.indicator_offset_steps)

    def save_indicator(self, values):
        if (not isinstance(values,dict) or set(values)!={'enable_fault_led','indicator_offset_steps'}
                or type(values['enable_fault_led']) is not bool or type(values['indicator_offset_steps']) is not int
                or not -18<=values['indicator_offset_steps']<=18):
            raise ValueError('灯位设置无效，偏移须为 -18 到 18 的整数格')
        with self.lock:
            if self.process is not None or self.configuring:
                raise ValueError('请先停止并断开监测，再保存默认灯位设置')
            paths=[self.root/name for name in ('learned_fault_pipeline_config.json','bearing_fault_pipeline_config.json')]
            originals=[json.loads(path.read_text(encoding='utf-8')) for path in paths]
            updated=[dict(config,**values) for config in originals]
            for config in updated:PipelineConfig(**config)
            written=[]
            try:
                for index,path in enumerate(paths):
                    atomic_json(path,updated[index]);written.append(index)
            except OSError:
                for index in written:atomic_json(paths[index],originals[index])
                raise

    def storage_settings(self):
        path=self.root/'learned_storage_config.json'
        config=StorageConfig(**json.loads(path.read_text(encoding='utf-8')))
        return {name:getattr(config,name) for name in STORAGE_FIELDS}

    def save_storage(self, values):
        if not isinstance(values,dict) or not values or set(values)-set(STORAGE_FIELDS):
            raise ValueError('无效的自动清理设置')
        for name,value in values.items():
            if name=='auto_delete_enabled':
                if type(value) is not bool:raise ValueError('自动清理开关必须为开启或关闭')
            elif type(value) not in (int,float) or not math.isfinite(value) or value<(0 if name=='min_free_gb' else 1e-6):
                raise ValueError('请填写有效的保留时间与容量，最低剩余空间可为0')
        with self.lock:
            if self.process is not None or self.configuring:
                raise ValueError('请先停止并断开监测，再修改自动清理设置')
            paths=[self.root/name for name in ('learned_storage_config.json','storage_config.json')]
            originals=[json.loads(path.read_text(encoding='utf-8')) for path in paths]
            updated=[]
            for original in originals:
                config=dict(original,**values)
                if config.get('unreviewed_max_gb',1)>config.get('max_total_gb',10):
                    raise ValueError('待复核容量不能超过录音总容量')
                StorageConfig(**config)
                updated.append(config)
            written=[]
            try:
                for index,path in enumerate(paths):
                    atomic_json(path,updated[index])
                    written.append(index)
            except OSError:
                for index in written:atomic_json(paths[index],originals[index])
                raise

    def setup_ports(self):
        return board_ports()

    def configure(self, action, values):
        with self.lock:
            if self.process is not None or self.configuring:
                raise ValueError('请先断开网页监测，或等待当前配网完成')
            ports = board_ports()
            port = values.get('port') or (ports[0] if len(ports) == 1 else None)
            if port not in ports:
                raise ValueError('请插入 ESP32 的 USB 数据线并选择串口')
            if action == 'refresh-ip':
                current = load_wifi_config(wifi_config_path(self.root))
                ssid, token, password = current.get('ssid', ''), current['token'], None
            else:
                ssid, password = values.get('ssid'), values.get('password')
                if not isinstance(ssid, str) or not isinstance(password, str):
                    raise ValueError('请填写 Wi-Fi 名称和密码，开放网络可留空')
                token = secrets.token_hex(32)
                wifi_command(ssid, password, token)
            self.configuring = True
            self.wifi_error = None
            worker = threading.Thread(target=self._provision, args=(port, ssid, token, password),
                                      name='workbench-wifi')
            worker.start()

    def _provision(self, port, ssid, token, password):
        try:
            provision(self.root / 'wifi_config.local.json', port, ssid, token, password)
        except (OSError, RuntimeError, ValueError) as error:
            with self.lock:
                self.wifi_error = str(error)
        finally:
            with self.lock:
                self.configuring = False

    def start(self, values):
        dataset = values.get('dataset','AirCompressor')
        model = values.get('model','Industrial')
        sources = values.get('sources',0)
        if dataset not in DATASETS or model not in MODELS or type(sources) is not int or sources not in (0, 1, 2, 3):
            raise ValueError('诊断模型或声源设置无效')
        if model in ('Industrial','BearingPlayback','JointAirCompressor','RobustAirCompressor') and dataset != 'AirCompressor':
            raise ValueError('稳健空压机模型仅适用于 AirCompressor')
        profile = values.get('calibration')
        if profile is not None:
            if model == 'BearingPlayback':
                raise ValueError('轴承样本联调直接匹配参考音，请移除现场校准文件后再启动')
            if not isinstance(profile, dict) or len(json.dumps(profile)) > MAX_CALIBRATION:
                raise ValueError('请选择有效的现场校准 JSON 文件')
            if profile.get('separation') != 'joint':
                raise ValueError('请使用四麦联合定位模式生成的现场校准文件')
            if profile.get('sources') != sources:
                raise ValueError('网页选择的声源上限与现场校准文件不一致')
        project = self.root.parent
        with self.lock:
            if self.process is not None or self.configuring:
                raise ValueError('监测已启动，或正在配置 Wi-Fi')
            config = wifi_config_path(self.root)
            load_wifi_config(config)
            command = [sys.executable, '-B', '-u', '-X', 'utf8', str(project / 'bridge/monitor.py'),
                       'run', '--web-control', '--wifi-config', str(config), '--dataset', dataset,
                       '--model', model, '--sources', str(sources)]
            temporary = None
            try:
                if profile is not None:
                    temporary = tempfile.TemporaryDirectory(prefix='pem-live-calibration-')
                    calibration = Path(temporary.name) / 'calibration.json'
                    calibration.write_text(json.dumps(profile, ensure_ascii=False, allow_nan=False), encoding='utf-8')
                    command += ['--calibration', str(calibration)]
                process = subprocess.Popen(command, cwd=project, stdin=subprocess.PIPE,
                                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                           encoding='utf-8', errors='replace',
                                           creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            except (OSError, ValueError):
                if temporary:
                    temporary.cleanup()
                raise
            self.device,self.indicator_enabled=None,None
            self.process, self.state, self.error = process, 'connecting', None
            self.settings = dict(dataset=dataset, model=model, sources=sources, site_calibrated=profile is not None)
            threading.Thread(target=self._read_process, args=(process, temporary), name='workbench-monitor').start()

    def _read_process(self, process, temporary):
        last_error = None
        with process.stdout, process.stdin:
            for line in process.stdout:
                line = line.rstrip()
                if line.startswith(EVENT_PREFIX):
                    event = json.loads(line[len(EVENT_PREFIX):])
                    with self.lock:
                        self.state = event['state']
                        if isinstance(event.get('device'),dict):
                            self.device=event['device']
                        if type(event.get('indicator_enabled')) is bool:
                            self.indicator_enabled=event['indicator_enabled']
                        if event.get('completed') and event['completed'] == self.pending:
                            self.pending = None
                            self.error = event.get('error')
                elif line.startswith(('接收器已停止', '[诊断未完成]')):
                    last_error = line
            code = process.wait()
            if temporary:
                temporary.cleanup()
            with self.lock:
                self.state = 'failed' if code else 'idle'
                if code:
                    self.error = last_error or f'监测进程退出，状态码 {code}'
                self.process = self.pending = None

    def request(self, action):
        with self.lock:
            if self.process is None:
                raise ValueError('请先启动监测')
            valid=(self.state in ('ready','recording') if action in ('probe','indicator-on','indicator-off') else
                   self.state==('ready' if action=='record' else 'recording'))
            if action != 'disconnect' and (self.pending is not None or not valid):
                raise ValueError('当前状态无法执行这个操作，请等待上一项完成')
            if self.pending == 'disconnect':
                return
            try:
                self.process.stdin.write(action + '\n')
                self.process.stdin.flush()
            except (OSError, ValueError):
                raise ValueError('监测正在退出，请等待保存完成') from None
            self.pending, self.error = action, None

    def close(self):
        with self.lock:
            running = self.process is not None
        if running:
            try:
                self.request('disconnect')
            except ValueError:
                pass  # The receiver already closed its input and is finishing.


class ReceiverControl:
    """Run board commands on the capture thread, alongside BOOT events."""

    def __init__(self, board, indicator_config=None):
        self.board = board
        self.indicator_config=indicator_config
        self.board.indicator_allowed=getattr(indicator_config,'enable_fault_led',True)
        self.command_sequence=None
        self.inbox = SimpleQueue()
        self.state = 'connecting'
        self.pending = None
        self.deadline = 0
        threading.Thread(target=self._read_commands, name='workbench-commands', daemon=True).start()

    def _read_commands(self):
        # No buffered stdin lock may be held when transport errors exit Python.
        with open(sys.stdin.fileno(), 'rb', buffering=0, closefd=False) as source:
            for line in source:
                action = line.decode('ascii', errors='ignore').strip()
                self.inbox.put(action)
                if action == 'disconnect':
                    return
        self.inbox.put('disconnect')

    def poll(self, recording, saving, pipeline=None):
        state = ('recording' if recording else 'saving' if saving else 'ready'
                 if self.board.protocol_ready and self.board.recording_ack is not None else 'connecting')
        completed = error = None
        if self.pending == 'disconnect':
            if not recording or time.monotonic() >= self.deadline:
                raise KeyboardInterrupt
        elif self.pending in ('probe','indicator-off'):
            ack=(getattr(self.board,'last_ping',None) if self.pending=='probe' else
                 getattr(self.board,'acknowledgements',{}).get(self.command_sequence) or self.board.last_ack)
            received=ack and ack.get('sequence')==self.command_sequence
            if received or time.monotonic()>=self.deadline:
                completed,self.pending=self.pending,None
                if not received or not ack.get('ok'):
                    error='板子未确认设备指令，请检查连接后重试'
                elif completed=='indicator-off' and ack.get('applied_mask')!='000000000':
                    error='指示功能已关闭，但板子尚未确认熄灯'
        elif self.pending:
            reached = recording if self.pending == 'record' else not recording
            if reached or time.monotonic() >= self.deadline:
                completed, self.pending = self.pending, None
                if not reached:
                    error = '板子未确认录音状态，请检查 Wi-Fi 连接'
        if state != self.state or completed:
            self.state = state
            self._report(completed, error)
        try:
            action = self.inbox.get_nowait()
        except Empty:
            return
        if action == 'disconnect':
            if not recording:
                raise KeyboardInterrupt
            self.board.send('REC 0')
        elif action in ('probe','indicator-on','indicator-off'):
            if action=='probe':
                sequence=self.board.send('PING')
            else:
                enabled=action=='indicator-on'
                self.board.indicator_allowed=enabled
                if self.indicator_config is not None:self.indicator_config.enable_fault_led=enabled
                if pipeline is not None:
                    pipeline.config.enable_fault_led=enabled
                    if not enabled:pipeline.alarms.clear()
                if enabled:
                    self._report(action,None)
                    return
                sequence=self.board.set_mask(0,ttl_ms=1000)
            if sequence is None:
                self._report(action,'设备指令未发送，请检查连接')
                return
            self.command_sequence=sequence
        elif action in RECORD_ACTIONS:
            if self.board.send(RECORD_ACTIONS[action]) is None:
                self._report(action, '录音指令未发送，请检查 Wi-Fi 连接')
                return
        else:
            return
        self.pending, self.deadline = action, time.monotonic() + 8

    def _report(self, completed, error):
        event = dict(state=self.state, completed=completed, error=error,
                     device=getattr(self.board,'last_ping',None),
                     indicator_enabled=getattr(self.indicator_config,'enable_fault_led',True))
        print(EVENT_PREFIX + json.dumps(event, ensure_ascii=False), flush=True)
