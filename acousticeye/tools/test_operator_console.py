"""Operator commands use the existing link and require real acknowledgements."""
from pathlib import Path
from queue import SimpleQueue
from types import SimpleNamespace
import contextlib
import io
import json
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import numpy as np
from fault_pipeline import BoardLink,FaultPipeline,PipelineConfig
from monitor_control import ReceiverControl,LiveControl,EVENT_PREFIX
from monitor_diagnosis import replay_sessions,session_path
from operator_health import system_health


class Device:
    def __init__(self):self.writes=[]
    def write(self,data):self.writes.append(data);return len(data)


class OperatorControlsTests(unittest.TestCase):
    def receiver(self):
        board=BoardLink(Device());board.protocol_ready=True;board.recording_ack=False
        receiver=ReceiverControl.__new__(ReceiverControl)
        receiver.board=board;receiver.indicator_config=PipelineConfig()
        receiver.command_sequence=None;receiver.inbox=SimpleQueue();receiver.state='ready'
        receiver.pending=None;receiver.deadline=0
        return receiver

    def events(self,text):
        return [json.loads(line[len(EVENT_PREFIX):]) for line in text.splitlines() if line.startswith(EVENT_PREFIX)]

    def test_ping_metadata_is_separate_from_later_mask_ack(self):
        board=BoardLink(Device());seq=board.send('PING')
        board.handle_log(f'AE1 ACK {seq} OK PING proto=1 ip=10.0.0.7 port=3333 rssi=-57 buffers=1024 token=not-returned')
        self.assertEqual(board.last_ping['ip'],'10.0.0.7')
        self.assertEqual(board.last_ping['rssi'],-57)
        self.assertNotIn('token',board.last_ping)
        later=board.set_mask(0);board.handle_log(f'AE1 ACK {later} OK MASK 000000000')
        self.assertEqual(board.last_ping['sequence'],seq)

    def test_disabled_indicator_gates_late_nonzero_commands(self):
        board=BoardLink(Device());board.indicator_allowed=False
        board.set_mask(32)
        self.assertIn(b'MASK 000000000',board.device.writes[-1])
        board.indicator_allowed=True;board.set_mask(32)
        self.assertIn(b'MASK 000000020',board.device.writes[-1])

    def test_probe_waits_for_matching_ping_even_if_mask_ack_arrives_later(self):
        receiver=self.receiver();receiver.inbox.put('probe')
        with contextlib.redirect_stdout(io.StringIO()) as output:
            receiver.poll(False,False)
            seq=receiver.command_sequence
            self.assertEqual(receiver.pending,'probe')
            receiver.board.handle_log(f'AE1 ACK {seq} OK PING proto=1 ip=10.0.0.7 port=3333 buffers=1024')
            other=receiver.board.set_mask(0);receiver.board.handle_log(f'AE1 ACK {other} OK MASK 000000000')
            receiver.poll(False,False)
        self.assertIsNone(receiver.pending)
        self.assertEqual(self.events(output.getvalue())[-1]['completed'],'probe')
        self.assertIsNone(self.events(output.getvalue())[-1]['error'])

    def test_runtime_indicator_off_clears_alarms_and_requires_zero_ack(self):
        receiver=self.receiver();pipeline=SimpleNamespace(config=receiver.indicator_config,alarms={1:dict(led=3)})
        with contextlib.redirect_stdout(io.StringIO()) as output:
            receiver.inbox.put('indicator-off');receiver.poll(True,False,pipeline)
            self.assertFalse(pipeline.config.enable_fault_led)
            self.assertFalse(receiver.board.indicator_allowed)
            self.assertEqual(pipeline.alarms,{})
            seq=receiver.command_sequence;receiver.board.handle_log(f'AE1 ACK {seq} OK MASK 000000000')
            other=receiver.board.set_mask(0)
            receiver.board.handle_log(f'AE1 ACK {other} OK MASK 000000000')
            receiver.poll(True,False,pipeline)
            self.assertEqual(self.events(output.getvalue())[-1]['completed'],'indicator-off')
            self.assertIsNone(self.events(output.getvalue())[-1]['error'])
            receiver.inbox.put('indicator-on');receiver.poll(True,False,pipeline)
        self.assertTrue(pipeline.config.enable_fault_led)
        self.assertTrue(receiver.board.indicator_allowed)
        self.assertEqual(pipeline.alarms,{})

    def test_probe_timeout_does_not_report_success(self):
        receiver=self.receiver();receiver.pending='probe';receiver.command_sequence=17;receiver.deadline=0
        with contextlib.redirect_stdout(io.StringIO()) as output:receiver.poll(False,False)
        event=self.events(output.getvalue())[-1]
        self.assertEqual(event['completed'],'probe')
        self.assertTrue(event['error'])

    def test_offset_changes_lamp_mapping_without_changing_acoustic_angle(self):
        with tempfile.TemporaryDirectory() as directory:
            p=FaultPipeline(Path(directory)/'s',PipelineConfig(indicator_offset_steps=-1),start_worker=False,joint_sources=-1)
            try:
                p.feed_joint_raw(0,np.ones((96000,4),dtype=np.float32)*.01);p.publish_one()
                req=next(iter(p.pending.values()))[0]
                p.accept_result(dict(protocol='acousticeye.result.v1',session_id=p.session_id,source_id=1,segment_id=req['segment_id'],
                    is_fault=True,label='Bearing',score=.8,review_only=False,model_details=dict(
                    scene=dict(state='fault',scope='industrial',label='Bearing'),
                    joint_events=[dict(angle=90,label='Bearing',is_fault=True,location_valid=True,verified=True,track_id=1)])))
                self.assertEqual(p.alarms[1]['led'],8)
                self.assertEqual(p.alarms[1]['direction_deg'],90)
            finally:p.close()

    def test_indicator_settings_preserve_per_model_update_rate(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            for name,hop in [('learned_fault_pipeline_config.json',.5),('bearing_fault_pipeline_config.json',.2)]:
                (root/name).write_text(json.dumps(vars(PipelineConfig(hop_seconds=hop))),encoding='utf-8')
            control=LiveControl(root)
            control.save_indicator(dict(enable_fault_led=False,indicator_offset_steps=-2))
            for name,hop in [('learned_fault_pipeline_config.json',.5),('bearing_fault_pipeline_config.json',.2)]:
                cfg=json.loads((root/name).read_text())
                self.assertFalse(cfg['enable_fault_led']);self.assertEqual(cfg['indicator_offset_steps'],-2)
                self.assertEqual(cfg['hop_seconds'],hop)
            with self.assertRaises(ValueError):control.save_indicator(dict(enable_fault_led=True,indicator_offset_steps=99))
            control.process=object()
            with self.assertRaises(ValueError):control.save_indicator(dict(enable_fault_led=True,indicator_offset_steps=0))

    def test_replay_managed_layout_is_discovered_and_scoped(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);session=root/'recordings/replays/web-case/managed/20261211_test'
            (session/'handoff').mkdir(parents=True);(session/'handoff/session.json').write_text('{}')
            self.assertIn(session,replay_sessions(root))
            self.assertEqual(session_path(root,session.relative_to(root).as_posix()),session)
            bad=root/'recordings/replays/web-case/other/capture';bad.mkdir(parents=True)
            with self.assertRaises(ValueError):session_path(root,bad.relative_to(root).as_posix())

    def test_offline_watcher_consumes_requests_from_managed_directory(self):
        sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'bridge'))
        import monitor
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);request=root/'managed/session/handoff/requests/job.json'
            request.parent.mkdir(parents=True);request.write_text('{}')
            stop=threading.Event()
            with patch.object(monitor,'consume',side_effect=lambda *args:stop.set()) as consume:
                monitor.watch(root,None,stop)
            consume.assert_called_once_with(request,None)

    def test_health_is_read_only_and_does_not_claim_board_verified(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            result=system_health(root,'test')
            self.assertEqual(result['scope'],'host_configuration')
            self.assertEqual(result['state'],'attention')
            self.assertGreater(result['disk']['free_bytes'],0)
            self.assertFalse((root/'recordings').exists())


if __name__=='__main__':
    unittest.main()
