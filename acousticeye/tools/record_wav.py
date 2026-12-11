# -*- coding: utf-8 -*-
"""
record_wav.py — AcousticEye 录音上位机脚本

从 ESP32-S3 原生 USB-Serial/JTAG 口（USB_SLAVE / Micro-B，GPIO19/20）
接收增强音频数据流，落盘为 48 kHz / 16 bit 单声道 WAV。

帧协议（小端）：
    偏移 0~1  同步头 0xA5 0x5A
    偏移 2~3  序号   uint16，用于丢帧统计
    偏移 4    类型   1=PCM 2=开始录音 3=结束录音 4=日志文本 5=四麦原始音频
    偏移 5~6  负载长度 uint16（PCM 为采样点数 x2）
    偏移 7~   负载

设备端按下 KEY0 开始录音（start 帧 -> 新建 WAV），再次按下结束
（end 帧 -> 收尾保存）。每个录音片段存为一个独立 WAV 文件，全部
放在 recordings/ 文件夹（可用 --dir 修改）。

用法：
    python record_wav.py              # 自动寻找 USB-JTAG 串口
    python record_wav.py COM9         # 指定串口（位置参数）
    python record_wav.py --port COM9  # 指定串口（--port 写法）
    python record_wav.py --list       # 列出可用串口
"""

import argparse
import os
import sys
import time
import wave
import zlib
import struct
from datetime import datetime

try:
    import serial
    from serial.tools import list_ports
except ImportError:
    serial = None
    list_ports = None

SAMPLE_RATE = 48000
FRAME_HEADER = b"\xa5\x5a"

TYPE_PCM = 1
TYPE_START = 2
TYPE_END = 3
TYPE_LOG = 4
TYPE_RAW = 5
TYPE_DIRECTION = 6
TYPE_RAW_DELTA = 7
RAW_PAYLOAD_SIZE = 8 + 256 * 4 * 2 + 4


def decode_delta_raw(payload):
    """Restore exact PCM16; each packet resets four independent predictors."""
    if len(payload)<12:
        raise ValueError('truncated delta frame')
    decoded=bytearray(2048)
    previous=[0]*4;older=[0]*4;position=8;end=len(payload)-4
    for index in range(1024):
        if position>=end:raise ValueError('truncated delta token')
        token=payload[position];position+=1
        channel=index%4
        if token==255:
            if position+2>end:raise ValueError('truncated absolute sample')
            sample=struct.unpack_from('<h',payload,position)[0];position+=2
        else:
            sample=2*previous[channel]-older[channel]+token-127
            if not -32768<=sample<=32767:raise ValueError('delta sample overflow')
        struct.pack_into('<h',decoded,index*2,sample)
        older[channel]=previous[channel];previous[channel]=sample
    if position!=end:raise ValueError('trailing delta data')
    native=payload[:8]+decoded
    return native+struct.pack('<I',zlib.adler32(native))

# Espressif USB-Serial/JTAG 设备的 VID/PID
USJ_VID = 0x303A
USJ_PIDS = (0x1001, 0x1002)


def find_usb_jtag_port():
    """优先返回 USB-Serial/JTAG 串口，找不到再返回任意可用串口。"""
    candidates = []
    others = []
    for p in list_ports.comports():
        vid, pid = p.vid, p.pid
        if vid == USJ_VID and pid in USJ_PIDS:
            candidates.append(p)
        elif "JTAG" in (p.description or "").upper():
            candidates.append(p)
        else:
            others.append(p)
    if candidates:
        return candidates[0].device, candidates[0].description
    if others:
        return others[0].device, others[0].description
    return None, None


def list_ports_cmd():
    print("可用串口：")
    for p in list_ports.comports():
        tag = "  <-- USB-JTAG" if (p.vid == USJ_VID and p.pid in USJ_PIDS) else ""
        print("  %-10s %s%s" % (p.device, p.description, tag))


class WavSink:
    """把 PCM 帧写入 WAV 文件，每个录音片段一个文件。"""

    def __init__(self, folder):
        self.folder = folder
        self.file = None
        self.filename = ""
        self.start_time = 0.0
        self.total_frames = 0
        os.makedirs(folder, exist_ok=True)

    def open_new(self):
        self.close()
        name = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.filename = os.path.join(self.folder, name + ".wav")
        n = 1
        while os.path.exists(self.filename):
            self.filename = os.path.join(self.folder, "%s_%d.wav" % (name, n))
            n += 1
        self.file = wave.open(self.filename, "wb")
        self.file.setnchannels(1)
        self.file.setsampwidth(2)
        self.file.setframerate(SAMPLE_RATE)
        self.start_time = time.time()
        self.total_frames = 0
        print("\n[rec] 开始录音 -> %s" % self.filename)

    def write_pcm(self, payload):
        if self.file is None:
            self.open_new()
        self.file.writeframes(payload)
        self.total_frames += 1

    def close(self):
        if self.file is not None:
            self.file.close()
            self.file = None
            dur = time.time() - self.start_time
            print("\n[rec] 停止录音 -> %s (%.1fs, %d 帧)"
                  % (self.filename, dur, self.total_frames))
            self.filename = ""

    @property
    def active(self):
        return self.file is not None


class StreamParser:
    """从串口字节流解析帧协议，返回 (type, seq, payload)。"""

    def __init__(self):
        self.buf = bytearray()
        self.last_seq = -1
        self.drops = 0
        self.compressed_frames = 0
        self.raw_frames = 0
        self.wire_audio_bytes = 0

    def feed(self, data):
        self.buf.extend(data)
        frames = []
        while True:
            idx = self.buf.find(FRAME_HEADER)
            if idx < 0:
                if len(self.buf) > 2:
                    self.buf = self.buf[-2:]
                break
            if idx > 0:
                # 同步头前有多余字节，丢弃并继续找
                del self.buf[:idx]
            if len(self.buf) < 7:
                break

            seq = self.buf[2] | (self.buf[3] << 8)
            ftype = self.buf[4]
            length = self.buf[5] | (self.buf[6] << 8)

            # 帧头合法性检查：类型已知、长度合理、PCM 长度为偶数
            if ftype not in (TYPE_PCM, TYPE_START, TYPE_END, TYPE_LOG, TYPE_RAW, TYPE_DIRECTION, TYPE_RAW_DELTA) \
                    or length > RAW_PAYLOAD_SIZE or (ftype == TYPE_PCM and length % 2) \
                    or (ftype == TYPE_RAW and length != RAW_PAYLOAD_SIZE) \
                    or (ftype == TYPE_DIRECTION and length != 40) \
                    or (ftype == TYPE_RAW_DELTA and not 1036 <= length < RAW_PAYLOAD_SIZE) \
                    or (ftype in (TYPE_START, TYPE_END) and length != 0):
                del self.buf[0]  # 伪同步头，滑动一字节重新找
                continue

            if len(self.buf) < 7 + length:
                break

            payload = bytes(self.buf[7:7 + length])
            if ftype in (TYPE_RAW, TYPE_DIRECTION, TYPE_RAW_DELTA) and zlib.adler32(payload[:-4]) != struct.unpack_from('<I', payload, length - 4)[0]:
                del self.buf[0]
                continue
            if ftype == TYPE_RAW_DELTA:
                try:
                    payload = decode_delta_raw(payload)
                except ValueError:
                    del self.buf[0]
                    continue
                ftype = TYPE_RAW
                self.compressed_frames += 1
            if ftype == TYPE_RAW:
                self.raw_frames += 1
                self.wire_audio_bytes += length+7
            del self.buf[:7 + length]

            if self.last_seq >= 0:
                gap = (seq - self.last_seq - 1) & 0xFFFF
                self.drops += gap
            self.last_seq = seq

            frames.append((ftype, seq, payload))
        return frames


def main():
    if serial is None:
        raise SystemExit("缺少 pyserial，请先执行: python -m pip install pyserial")
    ap = argparse.ArgumentParser(description="AcousticEye 增强录音上位机")
    ap.add_argument("port", nargs="?", default=None, help="串口号（位置参数），如 COM9；不填自动寻找 USB-JTAG 口")
    ap.add_argument("-p", "--port", dest="port_opt", default=None, help="串口号（可选写法），如 --port COM9")
    ap.add_argument("--baud", type=int, default=115200, help="波特率（USB-JTAG 忽略，默认 115200）")
    ap.add_argument("--dir", default=None, help="WAV 保存文件夹（默认项目根目录 recordings/）")
    ap.add_argument("--list", action="store_true", help="列出可用串口后退出")
    args = ap.parse_args()

    if args.list:
        list_ports_cmd()
        return

    if args.dir:
        folder = args.dir
    else:
        folder = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                              "recordings")

    port = args.port_opt or args.port
    desc = ""
    if not port:
        port, desc = find_usb_jtag_port()
        if not port:
            print("未找到串口。请确认设备已通过 USB_SLAVE（Micro-B）口连接，")
            print("或用 --list 查看串口后手动指定，例如: python record_wav.py COM9")
            return
        print("自动选择串口: %s (%s)" % (port, desc))
    else:
        print("使用串口: %s" % port)

    ser = serial.Serial(port, baudrate=args.baud, timeout=0.5)
    print("WAV 保存目录: %s" % folder)
    print("等待开始录音（设备端按 KEY0 开始/停止，Ctrl+C 退出）...")
    print("提示：确认设备 USB_SLAVE（Micro-B）口已接电脑，且本串口是 USB-JTAG 口")

    parser = StreamParser()
    sink = WavSink(folder)
    last_status = 0.0
    last_data_time = time.time()
    warned_no_data = False

    def print_status():
        if sink.active:
            dur = time.time() - sink.start_time
            sys.stdout.write("\r[rec] %.1fs | frames=%d | drop=%d     "
                             % (dur, sink.total_frames, parser.drops))
        else:
            sys.stdout.write("\r[idle] 等待开始录音（KEY0）... | drop=%d     "
                             % parser.drops)
        sys.stdout.flush()

    def reopen():
        """设备重启后旧串口句柄会失效，尝试重新打开同一个口。"""
        nonlocal ser
        while True:
            try:
                ser.close()
            except Exception:
                pass
            try:
                ser = serial.Serial(port, baudrate=args.baud, timeout=0.5)
                print("\n[rec] 串口已重新打开: %s" % port)
                return
            except Exception as e:
                print("\r[err] 重新打开 %s 失败(%s)，2 秒后重试..." % (port, e))
                time.sleep(2)

    try:
        while True:
            try:
                data = ser.read(4096)
            except serial.SerialException as e:
                print("\n[err] 串口读取出错: %s，尝试重连..." % e)
                reopen()
                continue

            if data:
                if parser.last_seq < 0:
                    print("\n[ok] 收到设备数据帧，链路正常")
                last_data_time = time.time()
                warned_no_data = False
                for ftype, seq, payload in parser.feed(data):
                    if ftype == TYPE_PCM:
                        sink.write_pcm(payload)
                    elif ftype == TYPE_START:
                        sink.open_new()
                    elif ftype == TYPE_END:
                        sink.close()
                    elif ftype == TYPE_LOG:
                        text = payload.decode("utf-8", errors="replace").strip()
                        if text:
                            print("\r[log] %s" % text)
                    elif ftype == TYPE_RAW:
                        raise SystemExit("当前固件为多声源模式，请运行 python tools/record_sources.py")
            else:
                # 超过 8 秒没收到任何数据时提示检查接线
                if not warned_no_data and time.time() - last_data_time > 8:
                    warned_no_data = True
                    print("\n[!] 超过 8 秒未收到任何数据帧。请检查：")
                    print("    1) 设备 USB_SLAVE（Micro-B）口是否已接电脑（数据流走原生 USB，不是 Type-C 的 CH340 口）")
                    print("    2) 本脚本打开的是否为 USB-JTAG 串口（可用 --list 查看）")
                    print("    3) 设备固件是否为最新版本（需重新编译烧录）")

            if time.time() - last_status >= 0.5:
                print_status()
                last_status = time.time()
    except KeyboardInterrupt:
        print()
    finally:
        try:
            ser.close()
        except Exception:
            pass
        sink.close()
        print_status()
        print()
        print("总丢帧: %d" % parser.drops)


if __name__ == "__main__":
    main()
