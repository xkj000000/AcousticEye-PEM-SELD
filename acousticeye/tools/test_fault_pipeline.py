"""File handoff, clock/order/identity guards and GCC-PHAT output integration."""
import binascii
import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import Mock, patch
import wave

import numpy as np

from fault_pipeline import (FaultPipeline, PipelineConfig, BoardLink, command_packet,
                            atomic_json, model_pcm, FS)
from record_sources import Session, HOP
from submit_model_result import submit_result
from test_sources import scene


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.folder = Path(self.temporary.name)
        self.pipeline = FaultPipeline(self.folder, start_worker=False)

    def tearDown(self):
        self.pipeline.close()
        self.temporary.cleanup()

    @unittest.skipUnless(os.name == 'nt', 'Windows open files can block replacement')
    def test_status_writer_tolerates_an_open_reader(self):
        path = self.pipeline.root / 'status.json'
        atomic_json(path, {'revision': 1})
        replace = os.replace
        denied = []
        with path.open('rb') as reader:
            def release_reader_after_denial(source, destination):
                try:
                    replace(source, destination)
                except PermissionError as error:
                    denied.append(error.winerror)
                    reader.close()
                    raise

            with patch('fault_pipeline.os.replace', side_effect=release_reader_after_denial):
                atomic_json(path, {'revision': 2})
        self.assertEqual(len(denied), 1)
        self.assertEqual(json.loads(path.read_text(encoding='utf-8')), {'revision': 2})
        self.assertFalse(path.with_suffix('.json.tmp').exists())

    def feed(self, duration=3, *, angle=85, silent=False, gap=False):
        start = self.pipeline.streams.get(1, {}).get('expected', 0)
        for index in range(start, start+round(duration*FS), HOP):
            n = min(HOP, start+round(duration*FS)-index)
            x = np.zeros(n) if silent else .1*np.sin(2*np.pi*1000*np.arange(index,index+n)/FS)
            self.pipeline.feed(1, x, dict(sample=index, direction_deg=angle,
                active=not silent, output_dbfs=-20, data_gap=gap))
        while self.pipeline.publish_one():
            pass

    def result(self, segment_id=None, **changes):
        key = segment_id or next(iter(self.pipeline.pending))
        request = self.pipeline.pending[key][0]
        result = dict(protocol='acousticeye.result.v1', session_id=self.pipeline.session_id, source_id=request['source_id'],
                      segment_id=key, is_fault=True, label='bearing_fault', score=.9)
        result.update(changes)
        return result

    def test_review_only_result_preserves_candidate_without_a_verdict(self):
        self.feed(3)
        storage = Mock()
        self.pipeline.storage = storage
        self.pipeline.raw_context = Mock()
        try:
            for is_fault in (True, False):
                result = self.result(review_only=True, is_fault=is_fault)
                self.assertEqual(self.pipeline.accept_result(result), 'model_review_only')
                storage.mark_unreviewed.assert_called_with(result['segment_id'], 'model_review_only')
            storage.record_verdict.assert_not_called()
            self.pipeline.raw_context.assert_not_called()
            self.assertFalse(self.pipeline.alarms)
            self.assertFalse(self.pipeline.last_result_sample)
            self.assertFalse(self.pipeline.pending)
        finally:
            self.pipeline.storage = None

    def test_overlapping_closed_wav_ready_marker_and_silent_windows(self):
        self.feed(3, silent=True)
        self.assertEqual(len(self.pipeline.pending), 2)
        requests = [r for r,_ in self.pipeline.pending.values()]
        self.assertEqual([r['start_sample'] for r in requests], [0, FS])
        for request in requests:
            self.assertEqual(request['active_fraction'], 0)
            self.assertEqual(request['localization_method'], 'multi_pair_gcc_phat')
            with wave.open(str(self.pipeline.root/request['audio_path'])) as f:
                self.assertEqual((f.getnframes(), f.getframerate(), f.getnchannels()), (FS*2, FS, 1))
            self.assertTrue((self.pipeline.root/'requests'/(request['segment_id']+'.json')).exists())
        self.assertFalse(list(self.pipeline.root.rglob('*.tmp')))

    def test_hybrid_pause_starts_a_new_aligned_window_without_reusing_request_id(self):
        self.pipeline.window_grid_start = 0
        self.pipeline.allow_source_pauses = True
        self.feed(2)
        first, = self.pipeline.pending
        self.assertEqual(self.pipeline.pending[first][0]['start_sample'], 0)

        start = 3 * FS - HOP
        for index in range(start, 5 * FS, HOP):
            count = min(HOP, 5 * FS - index)
            self.pipeline.feed(1, np.full(count, .2),
                               dict(sample=index, direction_deg=85, active=True))
        while self.pipeline.publish_one():
            pass

        old, resumed = self.pipeline.pending
        self.assertEqual(old, first)
        request = self.pipeline.pending[resumed][0]
        self.assertEqual((request['start_sample'], request['end_sample']), (3 * FS, 5 * FS))
        self.assertEqual(request['missing_samples'], 0)
        with wave.open(str(self.pipeline.root/request['audio_path']), 'rb') as clip:
            self.assertEqual(clip.getnframes(), 2 * FS)
            self.assertTrue(np.all(np.frombuffer(clip.readframes(2 * FS), '<i2') == 6554))

    def test_new_result_lights_direction_and_old_normal_cannot_clear_it(self):
        self.feed(3)
        old, new = list(self.pipeline.pending)
        self.assertIsNone(self.pipeline.accept_result(self.result(new)))
        self.pipeline.maintain()
        self.assertEqual(self.pipeline.last_mask, 1 << 8)
        self.assertEqual(self.pipeline.accept_result(self.result(old, is_fault=False)), 'out_of_order')
        self.assertIn(1, self.pipeline.alarms)

    def test_confirmed_direction_requires_matching_board_mask_reply(self):
        device = Mock()
        device.write.side_effect = len
        link = BoardLink(device)
        self.pipeline.link = link
        self.feed(2, angle=85)
        self.assertIsNone(self.pipeline.accept_result(self.result()))
        self.pipeline.maintain()
        sequence = self.pipeline.last_mask_sequence
        self.assertEqual(device.write.call_args.args[0], command_packet(sequence, 'MASK 000000100 5000'))
        self.assertEqual(self.pipeline.board_led['state'], 'awaiting_ack')
        link.handle_log(f'AE1 ACK {sequence} OK MASK 000000000')
        self.pipeline.maintain()
        self.assertEqual(self.pipeline.board_led['state'], 'not_applied')
        self.pipeline.maintain(now=self.pipeline.last_mask_time+1.1)
        sequence = self.pipeline.last_mask_sequence
        link.handle_log(f'AE1 ACK {sequence} OK MASK 000000100')
        self.pipeline.maintain()
        self.assertEqual(self.pipeline.board_led['state'], 'acknowledged')
        status = json.loads((self.pipeline.root/'status.json').read_text(encoding='utf-8'))
        self.assertEqual(status['alarms']['1']['direction_deg'], 85)
        self.assertEqual(status['board_led']['applied_mask'], '000000100')

    def test_stopped_source_clears_led_and_late_result_is_historical(self):
        self.feed(3)
        old,new=list(self.pipeline.pending)
        self.assertIsNone(self.pipeline.accept_result(self.result(old)))
        self.pipeline.maintain()
        self.assertNotEqual(self.pipeline.last_mask,0)
        self.feed(.3,silent=True)
        self.pipeline.maintain()
        self.assertEqual(self.pipeline.last_mask,0)
        self.assertEqual(self.pipeline.accept_result(self.result(new)),'source_inactive')
        self.assertFalse(self.pipeline.alarms)

    def test_buffered_result_requires_fresh_external_direction(self):
        self.feed(3,angle=85)
        old,new=list(self.pipeline.pending)
        self.pipeline.live_source_provider=lambda key:dict(angle=85,active=True,updated=time.monotonic())
        self.assertIsNone(self.pipeline.accept_result(self.result(old)))
        self.pipeline.maintain();self.assertNotEqual(self.pipeline.last_mask,0)
        self.pipeline.live_source_provider=lambda key:None
        self.pipeline.maintain();self.assertEqual(self.pipeline.last_mask,0)
        self.assertEqual(self.pipeline.accept_result(self.result(new)),'source_retired')

    def test_strict_publisher_stops_instead_of_skipping_windows(self):
        p=FaultPipeline(self.folder/'strict',PipelineConfig(publish_queue_size=1),start_worker=False,strict_publish=True)
        try:
            with self.assertRaisesRegex(RuntimeError,'发布队列'):
                for index in range(0,FS*4,HOP):
                    p.feed(1,np.zeros(HOP),dict(sample=index,direction_deg=90,active=False))
            self.assertEqual(p.dropped_windows,0)
        finally:p.close()

    def test_close_grace_preserves_pending_as_unreviewed_not_normal(self):
        p=FaultPipeline(self.folder/'grace',PipelineConfig(close_result_grace_seconds=.08),start_worker=True)
        for index in range(0,FS*2,HOP):p.feed(1,np.zeros(HOP),dict(sample=index,direction_deg=90,active=False))
        began=time.monotonic();p.close()
        self.assertGreaterEqual(time.monotonic()-began,.07)
        status=json.loads((p.root/'status.json').read_text())
        self.assertEqual(status['detector_state'],'session_closed');self.assertEqual(status['pending'],1)
        self.assertFalse(status['alarms']);self.assertFalse(p.thread.is_alive())

    def test_two_fault_sources_light_two_leds_and_retirement_clears_only_its_own(self):
        self.feed(2, angle=85)
        for index in range(0, FS*2, HOP):
            self.pipeline.feed(2, np.zeros(HOP), dict(sample=index, direction_deg=145,
                                                      active=True, output_dbfs=-30))
        while self.pipeline.publish_one():
            pass
        for key in list(self.pipeline.pending):
            self.pipeline.accept_result(self.result(key))
        self.pipeline.maintain()
        self.assertEqual(self.pipeline.last_mask, (1 << 8) | (1 << 14))
        self.pipeline.retire(1)
        self.pipeline.maintain()
        self.assertEqual(self.pipeline.last_mask, 1 << 14)

    def test_overlap_samples_match_native_enhanced_audio_exactly(self):
        samples = np.random.default_rng(19).normal(0, .05, FS*3)
        for index in range(0, len(samples), HOP):
            self.pipeline.feed(1, samples[index:index+HOP], dict(sample=index,
                direction_deg=80, active=True, output_dbfs=-26))
        while self.pipeline.publish_one():
            pass
        for request, _ in self.pipeline.pending.values():
            with wave.open(str(self.pipeline.root/request['audio_path'])) as wav:
                data = np.frombuffer(wav.readframes(wav.getnframes()), '<i2')
            start, end = request['start_sample'], request['end_sample']
            expected = np.round(np.clip(samples[start:end], -1, 32767/32768)*32768).astype('<i2')
            np.testing.assert_array_equal(data, expected)

    def test_wrong_session_and_non_boolean_do_not_consume_valid_pending(self):
        self.feed(2)
        for change in (dict(session_id='wrong'), dict(source_id=2), dict(is_fault='false'),
                       dict(score=float('nan')), dict(test_result=True), dict(model_name=float('nan'))):
            with self.assertRaises(ValueError):
                self.pipeline.accept_result(self.result(**change))
        self.assertEqual(len(self.pipeline.pending), 1)
        self.assertFalse(self.pipeline.alarms)

    def test_retired_changed_and_gapped_sources_never_light_current_led(self):
        self.feed(2)
        self.pipeline.retire(1)
        self.assertEqual(self.pipeline.accept_result(self.result()), 'source_retired')
        self.feed(2, gap=True)
        self.assertEqual(self.pipeline.accept_result(self.result()), 'audio_gap')
        self.assertFalse(self.pipeline.alarms)

    def test_expired_alarm_clears_and_expired_jobs_are_not_normal(self):
        self.feed(3)
        self.pipeline.accept_result(self.result())
        now = time.monotonic()+31
        self.pipeline.maintain(now)
        self.assertEqual(self.pipeline.last_mask, 0)
        self.assertFalse(self.pipeline.pending)
        self.assertTrue(list((self.pipeline.root/'expired').glob('*.json')))
        log = (self.pipeline.root/'pipeline_events.jsonl').read_text()
        self.assertIn('model_timeout', log)

    def test_atomic_result_adapter_and_duplicate_rejection(self):
        self.feed(2)
        key = next(iter(self.pipeline.pending))
        request_path = self.pipeline.root/'requests'/(key+'.json')
        result_path = submit_result(request_path, is_fault=True, label='fault', score=.8, model_name='test_fixture')
        data = json.loads(result_path.read_text())
        self.pipeline.poll_results()
        self.assertFalse(result_path.exists())
        self.assertTrue((self.pipeline.root/'processed'/result_path.name).exists())
        self.assertFalse(request_path.exists())
        atomic_json(result_path, data)
        self.pipeline.poll_results()
        self.assertTrue((self.pipeline.root/'rejected'/result_path.name).exists())

    def test_queue_pressure_does_not_stop_raw_capture(self):
        # Queue size is bounded; raw Session files are independent of handoff.
        for index in range(0, FS*12, HOP):
            self.pipeline.feed(1, np.zeros(HOP), dict(sample=index, direction_deg=0,
                                                      active=False, output_dbfs=-160))
        self.assertGreater(self.pipeline.dropped_windows, 0)
        self.assertLessEqual(self.pipeline.work.qsize(), self.pipeline.config.publish_queue_size)

    def test_wrapped_direction_mean_and_moving_direction_quality(self):
        self.feed(1, angle=359)
        self.feed(1, angle=1)
        request = next(iter(self.pipeline.pending.values()))[0]
        self.assertTrue(request['direction_valid'])
        self.assertLess(min(request['direction_deg'], 360-request['direction_deg']), 2)


class IntegrationTests(unittest.TestCase):
    def test_gcc_phat_enhancement_outputs_feed_two_independent_model_requests(self):
        samples, _ = scene([37, 123], seconds=2.2)
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            session = Session(folder, dict(directions=[37, 123]), pipeline_config=PipelineConfig())
            for index in range(0, len(samples), HOP):
                session.feed(index, samples[index:index+HOP])
            session.close()
            requests = [json.loads(p.read_text()) for p in Path(folder,'handoff','requests').glob('*.json')]
            self.assertEqual({r['source_id'] for r in requests}, {1, 2})
            self.assertTrue(all(r['enhancement_method'].endswith('+wiener') for r in requests))
            rows = [json.loads(s) for s in Path(folder,'events.jsonl').read_text().splitlines()]
            audio = [r for r in rows if r['event']=='audio']
            self.assertTrue(all(len(r['steering_delays_samples'])==4 for r in audio))

    def test_antialias_resampling_preserves_length_and_rejects_out_of_band(self):
        t = np.arange(FS*2)/FS
        low = (.2*np.sin(2*np.pi*1000*t)*32767).astype('<i2').tobytes()
        high = (.2*np.sin(2*np.pi*12000*t)*32767).astype('<i2').tobytes()
        lo = np.frombuffer(model_pcm(low, 16000),'<i2').astype(float)
        hi = np.frombuffer(model_pcm(high, 16000),'<i2').astype(float)
        self.assertEqual(len(lo), 32000)
        self.assertGreater(20*np.log10(np.std(lo[100:-100])/max(np.std(hi[100:-100]),1)), 30)

    def test_usb_command_crc_and_ack(self):
        class Device:
            def write(self, packet):
                self.packet = packet
                return len(packet)
        device = Device()
        link = BoardLink(device)
        seq = link.send('REC 1')
        body, suffix = device.packet.strip().split(b'*')
        self.assertEqual(int(suffix,16), binascii.crc_hqx(body,0))
        link.handle_log('AE1 ACK %d OK REC 1' % seq)
        self.assertTrue(link.recording_ack)
        self.assertTrue(link.protocol_ready)

    def test_invalid_config_is_rejected(self):
        for change in (dict(window_seconds=0), dict(hop_seconds=3), dict(model_sample_rate=44100),
                       dict(alarm_hold_seconds=float('nan')), dict(allow_test_results='yes')):
            with self.assertRaises(ValueError):
                PipelineConfig(**change)


if __name__ == '__main__':
    unittest.main()
