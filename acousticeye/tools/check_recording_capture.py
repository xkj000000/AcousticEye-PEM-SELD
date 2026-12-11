"""Hardware capture check using the real live direction/enhancement/event path.

Temporarily starts REC (same state as BOOT), records into managed storage, then
stops. Optional Windows playback loops an existing WAV for an acoustic check.
Does not run or simulate a fault detector.
"""
import argparse
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import struct
import re
import time

import numpy as np

from event_recording import EventConfig
from fault_pipeline import BoardLink
from record_sources import Session, HOP, FS
from record_wav import StreamParser, TYPE_START, TYPE_END, TYPE_RAW, TYPE_LOG
from storage_manager import StorageConfig, StorageManager
from wifi_transport import SocketDevice, load_wifi_config


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--seconds',type=float,default=16)
    ap.add_argument('--playback',help='Existing local WAV to loop through the Windows default speaker')
    ap.add_argument('--require-event-seconds',type=float,default=0)
    args=ap.parse_args()
    if not 3<=args.seconds<=60:ap.error('seconds must be 3..60')
    root=Path(__file__).resolve().parents[1]
    config=load_wifi_config(root/'wifi_config.local.json')
    device=SocketDevice(config['host'],config.get('port',3333),config['token'])
    parser=StreamParser();link=BoardLink(device)
    storage=StorageManager(root/'recordings',StorageConfig(**json.loads((root/'storage_config.json').read_text())))
    event_config=EventConfig(**json.loads((root/'event_recording_config.json').read_text()))
    directional_config=json.loads((root/'directional_config.json').read_text())
    folder=storage.new_session_folder(datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'_capture_check')
    session=None;started=None;stop_sent=None;ended=False
    playback=None;report=None;buffer_frames=None;rssi=None;max_lag=0
    try:
        device.open()
        sequence=link.send('REC 0')
        until=time.monotonic()+3
        ready=False
        while time.monotonic()<until and not ready:
            for kind,_,data in parser.feed(device.read(8192)):
                if kind==TYPE_LOG and data.decode(errors='replace').startswith('AE1 ACK %d OK REC 0'%sequence):ready=True
        if not ready:raise RuntimeError('initial stop was not acknowledged')
        sequence=link.send('PING')
        until=time.monotonic()+3
        while time.monotonic()<until and buffer_frames is None:
            for kind,_,data in parser.feed(device.read(8192)):
                if kind==TYPE_LOG:
                    message=data.decode(errors='replace')
                    if message.startswith('AE1 ACK %d OK PING'%sequence):
                        match=re.search(r'\bbuffers=(\d+)',message)
                        if match:buffer_frames=int(match.group(1))
                        match=re.search(r'\brssi=(-?\d+)',message)
                        if match:rssi=int(match.group(1))
        if buffer_frames is None:raise RuntimeError('firmware buffer diagnostics unavailable')
        if args.playback:
            import winsound
            playback=winsound
            playback.PlaySound(str(Path(args.playback).resolve()),playback.SND_FILENAME|playback.SND_ASYNC|playback.SND_LOOP)
        link.send('REC 1')
        timeout=time.monotonic()+args.seconds+6
        while time.monotonic()<timeout and not ended:
            if started and time.monotonic()-started>=args.seconds and stop_sent is None:
                link.send('REC 0');stop_sent=time.monotonic()
            for kind,_,data in parser.feed(device.read(8192)):
                if kind==TYPE_START:
                    if session:raise RuntimeError('unexpected second start')
                    session=Session(folder,dict(max_sources=2,directional_config=directional_config),event_config=event_config,storage=storage)
                    started=time.monotonic()
                elif kind==TYPE_RAW:
                    if not session:raise RuntimeError('raw arrived without start')
                    index=struct.unpack_from('<Q',data)[0]
                    max_lag=max(max_lag,time.monotonic()-started-index/FS)
                    session.feed(index,np.frombuffer(data[8:-4],'<i2').reshape(HOP,4)/32768.)
                elif kind==TYPE_END and session:
                    ended=True
        if not ended:raise RuntimeError('capture did not end cleanly')
        receive_wall_seconds=time.monotonic()-started
        session.close('capture_check')
        parts=[json.loads(p.read_text()) for p in (folder/'sound_events').glob('source*.json')]
        longest=max([p['duration_seconds'] for p in parts],default=0)
        report=dict(scope='real_time_capture_enhancement_events',folder=str(folder),
            requested_seconds=args.seconds,captured_seconds=(session.expected-session.start_index)/FS,
            receive_wall_seconds=receive_wall_seconds,max_relative_receive_lag_seconds=max_lag,
            missing_samples=session.gap_samples,missing_seconds=session.gap_samples/FS,
            firmware_buffer_frames=buffer_frames,
            esp_wifi_rssi_dbm=rssi,
            compressed_frames=parser.compressed_frames,
            windows_ack_pulses=device.ack_pulses,
            audio_wire_bytes=parser.wire_audio_bytes,
            sources=len(session.files),event_parts=len(parts),longest_event_seconds=longest,
            close_reasons=dict(Counter(p['close_reason'] for p in parts)),external_detector_used=False)
        report_path=folder/'capture_check.json'
        storage.register('check:'+storage.session_key(folder),folder,'capture_check',[report_path],active=True)
        report_path.write_text(json.dumps(report,indent=2),encoding='utf-8')
        storage.release('check:'+storage.session_key(folder))
    finally:
        if playback:playback.PlaySound(None,0)
        try:
            if device.is_open:link.send('REC 0')
        finally:
            device.close()
            try:
                if session:session.close('capture_check')
            finally:storage.close()
    print(json.dumps(report,ensure_ascii=False,indent=2))
    if args.require_event_seconds and longest<args.require_event_seconds:
        raise RuntimeError('continuous event shorter than required; see capture report')


if __name__=='__main__':main()
