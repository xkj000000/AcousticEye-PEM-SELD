"""Run a user-selected WAV through the same local bridge as live capture."""
from collections import deque
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import uuid
import wave

MAX_INPUT = 128 * 1024 * 1024
DATASETS = ('AirCompressor', 'MIMII_DG', 'DCASE2020')
REPLAY_MODELS=('Industrial','BearingPlayback','JointAirCompressor','Ensemble','ImprovedConvLSTM','Deep-CNN','RobustAirCompressor')


class ReplayRunner:
    def __init__(self):
        self.lock = threading.Lock()
        self.active = None
        self.log = deque(maxlen=35)

    def status(self):
        with self.lock:
            return dict(self.active, log=list(self.log)) if self.active else None

    def submit(self, root, stream, size, dataset, sources, model=None):
        if not 44 <= size <= MAX_INPUT:
            raise ValueError('请选择不超过 128 MiB 的四麦 WAV')
        if dataset not in DATASETS or sources not in (0, 1, 2, 3):
            raise ValueError('回放参数无效')
        if model is not None and (model not in REPLAY_MODELS or dataset!='AirCompressor' and model in ('Industrial','BearingPlayback','JointAirCompressor','RobustAirCompressor')):
            raise ValueError('所选回放模型不支持该数据集')
        with self.lock:
            if self.active and self.active['state'] in ('receiving', 'running'):
                raise ValueError('已有一个离线回放在处理，请等待完成')
            tag = 'web-' + uuid.uuid4().hex[:12]
            self.active = dict(id=tag, state='receiving', session=None,dataset=dataset,model=model)
            self.log.clear()

        temporary = None
        try:
            temporary = tempfile.TemporaryDirectory(prefix='acousticeye-pem-upload-')
            source = Path(temporary.name) / 'input.wav'
            with source.open('wb') as handle:
                remaining = size
                while remaining:
                    chunk = stream.read(min(remaining, 256*1024))
                    if not chunk:
                        raise ValueError('WAV 传输中断')
                    handle.write(chunk)
                    remaining -= len(chunk)
            with wave.open(str(source), 'rb') as audio:
                frames = audio.getnframes()
                if (audio.getnchannels(), audio.getframerate(), audio.getsampwidth()) != (4, 48000, 2):
                    raise ValueError('请选择 48 kHz、16 位、四通道的原始 WAV')
                if frames < 2 * 48000:
                    raise ValueError('至少需要两秒原始四麦录音')
                audio.setpos(frames - 1)
                if len(audio.readframes(1)) != 8:
                    raise ValueError('WAV 文件不完整')
                trimmed = frames % 256
                if trimmed:
                    # The Wi-Fi replay engine consumes complete 256-sample frames.
                    aligned = source.with_name('aligned.wav')
                    audio.rewind()
                    with wave.open(str(aligned), 'wb') as clip:
                        clip.setparams(audio.getparams())
                        remaining = frames - trimmed
                        while remaining:
                            count = min(remaining, 8192)
                            clip.writeframesraw(audio.readframes(count))
                            remaining -= count
                    source = aligned
            output = root / 'recordings/replays' / tag
            self._set(state='running', seconds=(frames-trimmed)/48000, trimmed_samples=trimmed)
            worker = threading.Thread(target=self._run, args=(root, source, output, temporary, dataset, sources,model),
                                      name='pem-offline-replay')
            worker.start()
            return self.status()
        except (EOFError, OSError, RuntimeError, ValueError, wave.Error) as error:
            if temporary:
                temporary.cleanup()
            self._set(state='failed', error=str(error) if str(error) else '无法读取 WAV 文件')
            raise ValueError(self.status()['error']) from None

    def _set(self, **data):
        with self.lock:
            self.active.update(data)

    def _run(self, root, source, output, temporary, dataset, sources,model=None):
        project = Path(__file__).resolve().parents[2]
        bridge = project / 'bridge/monitor.py'
        command = [sys.executable, '-B', '-u', '-X', 'utf8', str(bridge), 'replay', str(source),
                   '--output', str(output), '--dataset', dataset, '--sources', str(sources)]
        if model is not None:command+=['--model',model]
        try:
            with subprocess.Popen(command, cwd=project, stdin=subprocess.DEVNULL,
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  encoding='utf-8', errors='replace',
                                  creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0)) as process:
                for line in process.stdout:
                    if line.strip():
                        with self.lock:
                            self.log.append(line.strip()[:700])
                code = process.wait()
            sessions = [p for pattern in ('*','managed/*') for p in output.glob(pattern) if (p / 'handoff/session.json').is_file()]
            if code or len(sessions) != 1:
                self._set(state='failed', error='回放未完成，请查看运行信息')
            else:
                self._set(state='complete', session=sessions[0].relative_to(root).as_posix())
        except OSError as error:
            self._set(state='failed', error=str(error))
        finally:
            temporary.cleanup()
