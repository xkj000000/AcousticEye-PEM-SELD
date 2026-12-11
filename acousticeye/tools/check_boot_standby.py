"""Hardware smoke check: standby, two REC cycles, idle LED guard and heartbeat.

REC uses the same firmware state transition as BOOT; this does not press the
physical button or test acoustic accuracy. Briefly captures packets in memory;
no audio files or fabricated detector results are created. Leaves board stopped.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import struct
import sys
import time

from fault_pipeline import BoardLink
from record_wav import (StreamParser, TYPE_RAW, TYPE_PCM, TYPE_DIRECTION,
                        TYPE_LOG, serial, list_ports)
from wifi_transport import SocketDevice, load_wifi_config


def check(device, idle_seconds=2):
    parser = StreamParser()
    link = BoardLink(device)

    def read():
        return parser.feed(device.read(8192))

    def command(text):
        sequence = link.send(text)
        if sequence is None:raise OSError(link.last_error or 'command write failed')
        expected = 'AE1 ACK %d OK ' % sequence
        frames = []
        until = time.monotonic()+3
        while time.monotonic()<until:
            batch = read(); frames.extend(batch)
            for kind,_,payload in batch:
                if kind==TYPE_LOG:
                    message = payload.decode('utf-8',errors='replace').strip()
                    if message.startswith(expected):return frames,message[len(expected):]
        counts=dict(Counter(kind for kind,_,_ in frames))
        messages=[p.decode('utf-8',errors='replace').strip() for k,_,p in frames if k==TYPE_LOG]
        messages=[m if ' PING ' not in m else 'PING reply' for m in messages[-6:]]
        raise RuntimeError('firmware did not acknowledge '+text.split()[0]+
                           '; frame counts='+str(counts)+'; recent messages='+repr(messages))

    def observe(name,seconds,active,prefix=()):
        print('Checking '+name+'...',flush=True)
        frames = list(prefix)
        until = time.monotonic()+seconds
        while time.monotonic()<until:frames.extend(read())
        counts = Counter(kind for kind,_,_ in frames)
        logs = [payload.decode('utf-8',errors='replace').strip()
                for kind,_,payload in frames if kind==TYPE_LOG]
        indices = [struct.unpack_from('<Q',p)[0] for k,_,p in frames if k==TYPE_RAW]
        result = dict(phase=name,raw_packets=counts[TYPE_RAW],direction_packets=counts[TYPE_DIRECTION],
                      pcm_packets=counts[TYPE_PCM],standby_heartbeats=logs.count('diag: standby'),
                      first_raw_sample=indices[0] if indices else None,
                      missing_audio_samples=sum(max(0,b-a-256) for a,b in zip(indices,indices[1:])))
        if active:
            assert indices and indices[0]==0, 'new recording did not start at sample zero'
            assert all(b>a for a,b in zip(indices,indices[1:])), 'non-monotonic sample clock'
            assert counts[TYPE_DIRECTION]>0, 'direction packets missing after REC start'
        else:
            assert not (counts[TYPE_RAW] or counts[TYPE_PCM] or counts[TYPE_DIRECTION]), 'audio/direction packets in standby'
            assert result['standby_heartbeats']>0, 'idle keepalive missing'
            assert not any('fps=' in line for line in logs), 'audio processing statistics still emitted in standby'
        return result

    device.open()
    try:
        command('REC 0')
        command('PING')
        _,reply = command('MASK 000000001 1000')
        assert reply=='MASK 000000000', 'late alarm could relight standby LEDs'
        startup_drops=parser.drops
        results = [observe('initial_standby',idle_seconds,False)]
        for cycle in (1,2):
            prefix,_ = command('REC 1')
            results.append(observe('recording_%d'%cycle,2,True,prefix))
            command('REC 0')
            results.append(observe('stopped_%d'%cycle,idle_seconds,False))
        return dict(passed=True,scope='standby_and_rec_transitions',
                    audio_continuity_ok=all(r['missing_audio_samples']==0 for r in results),
                    transport='wifi' if isinstance(device,SocketDevice) else 'usb',
                    physical_boot_tested=False,startup_parser_drops=startup_drops,
                    parser_drops=parser.drops-startup_drops,phases=results)
    finally:
        failed = sys.exc_info()[0] is not None
        try:
            command('REC 0')
        except Exception:
            if not failed:raise
        finally:device.close()


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--port')
    ap.add_argument('--wifi',action='store_true')
    ap.add_argument('--idle-seconds',type=float,default=2)
    ap.add_argument('--report',help='JSON report destination; parent must exist')
    args=ap.parse_args()
    if not 2<=args.idle_seconds<=15:ap.error('idle-seconds must be 2..15')
    if args.wifi:
        config=load_wifi_config(Path(__file__).resolve().parents[1]/'wifi_config.local.json')
        device=SocketDevice(config['host'],config.get('port',3333),config['token'])
    else:
        port=args.port or next((p.device for p in list_ports.comports()
            if p.vid==0x303A and p.pid in (0x1001,0x1002)),None)
        if not port:ap.error('ESP32 USB-Serial/JTAG not found')
        device=serial.Serial(port=None,timeout=.1,write_timeout=.2)
        device.dtr=False;device.rts=False;device.port=port
    result=check(device,args.idle_seconds)
    if args.report:Path(args.report).write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
