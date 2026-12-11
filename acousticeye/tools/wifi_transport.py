"""Authenticated local TCP byte stream with the same interface as serial."""
import json
from pathlib import Path
import socket
import time
import binascii
from collections import deque
import threading
import sys

_PULSE_BODY=b'AE1 0 KEEPALIVE'
ACK_PULSE=_PULSE_BODY+('*%04X\n'%binascii.crc_hqx(_PULSE_BODY,0)).encode('ascii')


def wifi_config_path(acoustic_root):
    local = acoustic_root / 'wifi_config.local.json'
    if local.exists():
        return local
    project = acoustic_root.parent
    for original in (project.parent, project.parent / 'AcousticEye'):
        candidate = original / local.name
        if candidate.is_file():
            return candidate
    return local


def load_wifi_config(path):
    if not Path(path).exists():
        raise FileNotFoundError('尚未配置 Wi-Fi，请先配置板子')
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    if not isinstance(data, dict):
        raise ValueError('Wi-Fi 配置格式错误，请重新配网')
    token = data.get('token', '')
    if not isinstance(token, str) or len(token) != 64 or any(c not in '0123456789abcdefABCDEF' for c in token):
        raise ValueError('Wi-Fi 配置缺少有效访问密钥，请重新配网')
    if not data.get('host'):
        raise ValueError('Wi-Fi 配置缺少板子 IP，请刷新板子 IP')
    if type(data.get('port',3333)) is not int or not 1 <= data.get('port',3333) <= 65535:
        raise ValueError('Wi-Fi端口必须为1..65535的整数')
    return data


class SocketDevice:
    def __init__(self, host, port, token, *, idle_timeout=5, ack_pulse_interval=.03, buffer_bytes=0):
        self.host, self.tcp_port, self.token = host, port, token
        self.port = '%s:%d' % (host, port)
        self.socket = None
        self.is_open = False
        self.idle_timeout = idle_timeout
        self.last_rx = 0
        self.ack_pulse_interval=ack_pulse_interval if sys.platform=='win32' else 0
        self.last_ack_pulse=0
        self.ack_pulses=0
        self.write_lock=threading.Lock()
        if type(buffer_bytes) is not int or buffer_bytes < 0:
            raise ValueError('Wi-Fi receive buffer size must be a nonnegative byte count')
        self.buffer_bytes = buffer_bytes
        self.receive_queue_peak_bytes = 0
        self._queue = deque()
        self._queued = 0
        self._condition = threading.Condition()
        self._reader = None
        self._stopping = False
        self._read_error = None

    def open(self):
        try:
            connection = socket.create_connection((self.host, self.tcp_port), timeout=5)
        except OSError as error:
            raise ConnectionError(
                '无法连接ESP32 %s；请确认板子与电脑在同一热点。热点重启后IP可能变化，'
                '可用 Wi-Fi 配置里的「刷新板子 IP」；也请检查VPN是否允许局域网。'
                ' 原因：%s' % (self.port, error)) from error
        try:
            connection.sendall(('AUTH '+self.token+'\n').encode('ascii'))
            reply = bytearray()
            while len(reply) < 16 and not reply.endswith(b'\n'):
                part = connection.recv(1)
                if not part:
                    raise ConnectionError('ESP32拒绝Wi-Fi连接，请核对本地配网密钥')
                reply.extend(part)
            if reply != b'OK AE1\n':
                raise ConnectionError('ESP32 Wi-Fi握手失败')
            connection.settimeout(.1)
            connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            if self.buffer_bytes:
                connection.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, min(self.buffer_bytes, 1024*1024))
            self.socket = connection
            self.is_open = True
            self.last_rx = time.monotonic()
            self.last_ack_pulse=self.last_rx
            if self.buffer_bytes:
                with self._condition:
                    self._queue.clear()
                    self._queued = self.receive_queue_peak_bytes = 0
                    self._stopping = False
                    self._read_error = None
                self._reader = threading.Thread(target=self._read_loop, name='wifi-audio-receiver', daemon=True)
                self._reader.start()
        except socket.timeout as error:
            connection.close()
            raise TimeoutError(
                'ESP32 %s Wi-Fi握手超时：未收到设备的认证响应。请核对当前IP；'
                '热点重启后可用 Wi-Fi 配置里的「刷新板子 IP」，'
                '并检查VPN/热点设备互访设置。' % self.port) from error
        except BaseException:
            connection.close()
            raise

    def _receive(self, size):
        sock = self.socket
        if sock is None:
            raise ConnectionError('Wi-Fi 连接已关闭')
        try:
            data = sock.recv(size)
        except socket.timeout:
            if time.monotonic()-self.last_rx > self.idle_timeout:
                error = ConnectionError('Wi-Fi数据中断，已停止接收；请重启接收器并重新按BOOT')
                error.wifi_operation = 'read_audio'
                raise error
            return b''
        except OSError as error:
            error.wifi_operation = 'read_audio'
            raise
        if not data:
            error = ConnectionError('ESP32 Wi-Fi连接已断开')
            error.wifi_operation = 'read_audio'
            raise error
        self.last_rx = time.monotonic()
        return data

    def _keepalive(self):
        if self.ack_pulse_interval and self.last_rx-self.last_ack_pulse>=self.ack_pulse_interval:
            # Prompt TCP ACKs without changing the Windows network configuration.
            try:
                self.write(ACK_PULSE)
            except OSError as error:
                error.wifi_operation = 'send_keepalive'
                raise
            self.last_ack_pulse=self.last_rx
            self.ack_pulses+=1

    def _read_loop(self):
        block = min(8192, self.buffer_bytes)
        try:
            while True:
                with self._condition:
                    self._condition.wait_for(lambda: self._stopping or self._queued + block <= self.buffer_bytes)
                    if self._stopping:
                        return
                data = self._receive(block)
                if data:
                    with self._condition:
                        self._queue.append(data)
                        self._queued += len(data)
                        self.receive_queue_peak_bytes = max(self.receive_queue_peak_bytes, self._queued)
                        self._condition.notify_all()
                    # Queue bytes first so an error sending this ACK cannot discard them.
                    self._keepalive()
        except OSError as error:
            with self._condition:
                self._read_error = error
                self._condition.notify_all()

    def read(self, size):
        if not self.buffer_bytes:
            data = self._receive(size)
            if data:
                self._keepalive()
            return data

        with self._condition:
            self._condition.wait_for(lambda: self._queue or self._read_error or self._stopping, timeout=.1)
            if self._queue:
                data = self._queue.popleft()
                if len(data) > size:
                    self._queue.appendleft(data[size:])
                    data = data[:size]
                self._queued -= len(data)
                self._condition.notify_all()
                return data
            if self._read_error is not None:
                raise self._read_error
            return b''

    def write(self, data):
        with self.write_lock:
            sock = self.socket
            if sock is None:
                raise ConnectionError('Wi-Fi 连接已关闭')
            sock.sendall(data)
        return len(data)

    def close(self):
        self.is_open = False
        with self._condition:
            self._stopping = True
            self._condition.notify_all()
        sock, self.socket = self.socket, None
        if sock:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            sock.close()
        if self._reader:
            self._reader.join(timeout=2)
            if self._reader.is_alive():
                raise RuntimeError('Wi-Fi 接收线程未退出')
            self._reader = None
