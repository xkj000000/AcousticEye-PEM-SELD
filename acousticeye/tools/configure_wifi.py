"""Interactive USB provisioning; never prints or saves the hotspot password on PC."""
import argparse
import getpass
import json
import os
from pathlib import Path
import re
import secrets
import subprocess
import sys
import time

from fault_pipeline import command_packet, atomic_json
from record_wav import serial, list_ports, StreamParser, TYPE_LOG

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT/'wifi_config.local.json'


def read_password(prompt):
    """Give visible feedback without echoing the secret in a Windows console."""
    if os.name != 'nt' or not sys.stdin.isatty():
        return getpass.getpass(prompt+'（输入不显示，按回车确认）')
    import msvcrt
    sys.stdout.write(prompt)
    sys.stdout.flush()
    characters = []
    while True:
        character = msvcrt.getwch()
        if character in ('\r', '\n'):
            sys.stdout.write('\n')
            sys.stdout.flush()
            return ''.join(characters)
        if character == '\x03':
            sys.stdout.write('\n')
            raise KeyboardInterrupt
        if character in ('\x00', '\xe0'):
            msvcrt.getwch()  # Consume navigation/function keys, not passwords.
        elif character == '\b':
            if characters:
                characters.pop()
                sys.stdout.write('\b \b')
                sys.stdout.flush()
        elif character.isprintable():
            characters.append(character)
            sys.stdout.write('*')
            sys.stdout.flush()


def wifi_command(ssid, password, token):
    ssid_bytes, password_bytes = ssid.encode('utf-8'), password.encode('utf-8')
    if not 1 <= len(ssid_bytes) <= 32:
        raise ValueError('Wi-Fi名称必须是1..32个UTF-8字节')
    if password and not 8 <= len(password_bytes) <= 63:
        raise ValueError('热点密码必须为8..63个UTF-8字节；开放网络请留空')
    if len(token)!=64 or any(c not in '0123456789abcdefABCDEF' for c in token):
        raise ValueError('访问密钥格式无效')
    return 'WIFI %s %s %s' % (ssid_bytes.hex(), password_bytes.hex() or '-', token)


def current_ssid():
    try:
        raw = subprocess.run(['netsh','wlan','show','interfaces'], capture_output=True, timeout=5).stdout
        try:
            output = raw.decode('utf-8')
        except UnicodeDecodeError:
            output = raw.decode('mbcs', errors='replace')
        match = re.search(r'^\s*SSID\s*:\s*(.+)$', output, re.MULTILINE)
        return match[1].strip() if match else ''
    except (OSError, subprocess.TimeoutExpired):
        return ''


def receive_logs(device, parser, seconds):
    end = time.monotonic()+seconds
    while time.monotonic()<end:
        for kind, _, payload in parser.feed(device.read(4096)):
            if kind==TYPE_LOG:
                yield payload.decode('utf-8', errors='replace').strip()


def transact(device, parser, sequence, body):
    # Do not put the provisioning command in BoardLink's diagnostic registry.
    packet = command_packet(sequence, body)
    if device.write(packet)!=len(packet):
        raise OSError('USB配网指令未完整发送')
    prefix = 'AE1 ACK %d ' % sequence
    for line in receive_logs(device, parser, 3):
        if line.startswith(prefix):
            if not line.startswith(prefix+'OK '):
                raise RuntimeError('ESP32拒绝配置：'+line[len(prefix):])
            return line
    raise TimeoutError('ESP32未确认配网指令；请确认固件支持Wi-Fi，并关闭其他接收器')


def board_ports():
    if list_ports is None:
        return []
    return [p.device for p in list_ports.comports()
            if p.vid == 0x303A and p.pid in (0x1001, 0x1002)]


def provision(config, port, ssid, token, password=None, *, reset_recording=False):
    """Refresh the IP if no password was supplied, or provision over USB."""
    body = wifi_command(ssid, password, token) if password is not None else None
    if serial is None:
        raise RuntimeError('请先安装 pyserial')
    if not port:
        ports = board_ports()
        if len(ports) != 1:
            raise ValueError('请连接一块 ESP32 的 USB_SLAVE 端口，或选择板子的串口')
        port = ports[0]
    device = serial.Serial(port=None, timeout=.1, write_timeout=1)
    device.dtr = device.rts = False
    device.port = port
    frames = StreamParser()
    sequence = secrets.randbelow(0x7fff0000)
    try:
        device.open()
        if reset_recording:
            transact(device, frames, sequence, 'REC 0')
            sequence += 1
        if body is not None:
            transact(device, frames, sequence, body)
            sequence += 1
        deadline = time.monotonic() + 40
        while time.monotonic() < deadline:
            reply = transact(device, frames, sequence, 'PING')
            sequence += 1
            match = re.search(r'ip=([0-9.]+) port=(\d+)', reply)
            if match and match[1] != '0.0.0.0':
                network = re.search(r'\bssid_hex=(\S+)', reply)
                if ssid and network and network[1].lower() != ssid.encode('utf-8').hex():
                    raise ValueError('板子连接的 Wi-Fi 与本机保存的配置不一致，请重新配置')
                data = dict(ssid=ssid, host=match[1], port=int(match[2]), token=token)
                atomic_json(config, data)
                return data
            time.sleep(1)
        raise TimeoutError('板子未获得 IP。请检查密码、2.4 GHz 热点和设备互访设置。')
    finally:
        device.close()


def start_receiver(config):
    if config.resolve() == DEFAULT_CONFIG.resolve():
        command = ['cmd.exe', '/c', str(ROOT / 'start_wifi_recording.cmd')]
        folder = ROOT
    else:
        folder = ROOT.parent
        command = [sys.executable, '-B', '-u', '-X', 'utf8', str(folder / 'bridge/monitor.py'),
                   'run', '--wifi-config', str(config.resolve())]
    subprocess.Popen(command, cwd=folder, creationflags=subprocess.CREATE_NEW_CONSOLE)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port')
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--refresh', action='store_true')
    parser.add_argument('--no-start', action='store_true')
    args = parser.parse_args()
    previous = json.loads(args.config.read_text(encoding='utf-8')) if args.config.exists() else {}
    print('AcousticEye Wi-Fi配置：ESP32与电脑必须处于同一2.4 GHz局域网。')
    print('首次配网/换网络时请连接USB，并关闭其他录音接收器。密码以 * 显示，按回车确认。')
    refresh = args.refresh
    if previous and not refresh:
        print('1 配置或更换Wi-Fi   2 直接打开已保存的Wi-Fi接收器   3 通过USB刷新ESP32的IP')
        choice = input('选择 [1]: ').strip() or '1'
        if choice=='2':
            if not args.no_start:
                start_receiver(args.config)
            return
        if choice=='3':
            refresh = True
        elif choice!='1':
            raise ValueError('请输入1、2或3')
    if refresh:
        if not previous.get('token'):
            raise ValueError('尚无本机配网记录，请先配置网络')
        token = previous['token']
        ssid = previous.get('ssid', '')
        password = None
    else:
        default_ssid = current_ssid() or previous.get('ssid', '')
        ssid = input('Wi-Fi名称 [%s]: ' % default_ssid).strip() or default_ssid
        password = read_password('Wi-Fi密码（支持英文和符号；开放网络留空）: ')
        token = secrets.token_hex(32)
    data = provision(args.config, args.port, ssid, token, password, reset_recording=True)
    print('ESP32已连接，地址 %s:%s。配置已保存至 %s' % (data['host'], data['port'], args.config.name))
    if not args.no_start:
        start_receiver(args.config)
        print('Wi-Fi接收器已打开；按BOOT开始，再按BOOT停止保存。')


if __name__=='__main__':
    try:
        main()
    except (OSError, ValueError, RuntimeError, TimeoutError) as error:
        print('配置未完成：',error)
        sys.exit(1)
    except KeyboardInterrupt:
        print('\n已取消配置。')
