"""Event boundaries, true pre-roll, short impulses and independent sources."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import wave

from event_recording import EventConfig, EventRecorder, FS
from record_sources import Session, HOP, POSITIONS


class EventTests(unittest.TestCase):
    def setUp(self):
        self.stdout = contextlib.redirect_stdout(io.StringIO())
        self.stdout.__enter__()
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.recorder = EventRecorder(self.root, start_worker=False)

    def tearDown(self):
        try:
            self.recorder.close()
            self.temporary.cleanup()
        finally:
            self.stdout.__exit__(None,None,None)

    def frame(self, source, index, sound, n=480, *, impulse=False, independent=1, gap=False):
        x = (.1*np.sin(2*np.pi*1000*np.arange(index,index+n)/FS)) if sound else np.zeros(n)
        if impulse:
            x[:] = 0
            x[n//2] = .3
        self.recorder.feed(source, x, dict(sample=index, direction_deg=source*40,
            sound_evidence=sound, active=sound, independent_fraction=independent, data_gap=gap))

    def parts(self, source=1):
        return [json.loads(p.read_text()) for p in sorted(self.recorder.root.glob('source_%03d_*.json' % source))]

    def test_part_angle_uses_confirmed_directions_and_marks_partial_confirmation(self):
        self.recorder.close()
        self.recorder=EventRecorder(self.root,EventConfig(pre_roll_seconds=0),start_worker=False)
        for index in range(0,FS*2,480):
            valid=index>=FS
            self.recorder.feed(1,.1*np.sin(2*np.pi*1000*np.arange(index,index+480)/FS),
                dict(sample=index,direction_deg=45 if valid else 180,direction_valid=valid,
                    active=True,sound_evidence=True,localization_method='odas_srp_phat_hsda' if valid else 'learned_rtf_six_pair_phat',
                    enhancement_method='guided' if valid else 'base',enhancement_version=3 if valid else 2,direction_guidance_applied=valid,
                    native_source_id=12 if valid else None))
        self.recorder.close();row=self.parts()[0]
        self.assertAlmostEqual(row['direction_deg'],45)
        self.assertFalse(row['direction_valid']);self.assertAlmostEqual(row['direction_valid_fraction'],.5)
        self.assertEqual(row['native_source_ids'],[12])
        self.assertEqual(row['enhancement_methods'],['base','guided']);self.assertAlmostEqual(row['direction_guidance_fraction'],.5)

    def test_one_second_pre_roll_and_one_point_five_second_silence(self):
        for index in range(0, FS*5, 480):
            self.frame(1, index, FS*2 <= index < FS*3)
        self.recorder.close()
        rows = self.parts()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]['start_sample'], FS)
        self.assertEqual(rows[0]['trigger_sample'], FS*2)
        self.assertEqual(rows[0]['end_sample'], round(FS*4.5))
        self.assertEqual(rows[0]['close_reason'], 'silence_timeout')
        self.assertEqual(rows[0]['available_pre_roll_samples'], FS)
        with wave.open(str(self.recorder.root/rows[0]['file'])) as wav:
            self.assertEqual(wav.getnframes(), round(FS*3.5))

    def test_each_source_ends_independently_and_long_source_splits_at_ten_seconds(self):
        for index in range(0, FS*14, 480):
            self.frame(1,index,FS <= index < FS*12)
            self.frame(2,index,FS <= index < FS*2)
        self.recorder.close()
        first, second = self.parts(1), self.parts(2)
        self.assertEqual(len(first), 2)
        self.assertEqual(first[0]['end_sample'], FS*10)
        self.assertEqual(first[1]['start_sample'], FS*10)
        self.assertEqual(first[1]['end_sample'], round(FS*13.5))
        self.assertEqual(first[0]['event_id'], first[1]['event_id'])
        self.assertTrue(all(row['duration_seconds']<=10 for row in first+second))
        self.assertEqual(len(second), 1)
        self.assertEqual(second[0]['end_sample'], round(FS*3.5))

    def test_short_pause_does_not_split_an_event(self):
        for index in range(0, FS*5, 480):
            sound = FS <= index < FS*2 or FS*3 <= index < round(FS*3.3)
            self.frame(1,index,sound)
        self.recorder.close()
        self.assertEqual(len(self.parts()),1)
        self.assertEqual(self.parts()[0]['end_sample'], round(FS*4.8))

    def test_brief_impulse_triggers_without_point_one_seconds_confirmation(self):
        for index in range(0, FS*4, 480):
            self.frame(1,index,False,impulse=index==FS*2)
        self.recorder.close()
        rows = self.parts()
        self.assertEqual(len(rows),1)
        self.assertEqual(rows[0]['trigger_kind'],'transient')
        self.assertEqual(rows[0]['start_sample'],FS)
        self.assertEqual(rows[0]['end_sample'],round(FS*3.51))

    def test_correlated_impulse_leakage_is_not_an_independent_event(self):
        for index in range(0, FS*3, 480):
            self.frame(1,index,False,impulse=index==FS,independent=.01)
        self.recorder.close()
        self.assertEqual(self.parts(),[])

    def test_capture_beginning_reports_clipped_pre_roll_and_boot_stop(self):
        for index in range(0, FS//2, 480):
            self.frame(1,index,True)
        self.recorder.close('boot_stop')
        row = self.parts()[0]
        self.assertEqual(row['start_sample'],0)
        self.assertEqual(row['available_pre_roll_samples'],0)
        self.assertEqual(row['requested_pre_roll_samples'],FS)
        self.assertEqual(row['end_sample'],FS//2)
        self.assertEqual(row['close_reason'],'boot_stop')

    def test_network_gap_is_not_reported_as_silence(self):
        for index in range(0, FS*2, 480):
            self.frame(1,index,index<FS, gap=FS<=index<round(1.5*FS))
        self.recorder.close()
        row=self.parts()[0]
        self.assertAlmostEqual(row['end_sample']/FS,1.36)
        self.assertEqual(row['close_reason'],'data_gap')
        self.assertEqual(row['missing_samples'],round(.36*FS))

    def test_short_packet_gaps_do_not_split_continuous_sound(self):
        for index in range(0,FS*12,480):
            self.frame(1,index,True,gap=(index//480)%20==15)
        self.recorder.close('boot_stop')
        rows=self.parts()
        self.assertEqual(len(rows),2)
        self.assertEqual([r['duration_seconds'] for r in rows],[10,2])
        self.assertEqual(rows[0]['event_id'],rows[1]['event_id'])
        self.assertTrue(all(r['missing_samples']>0 for r in rows))
        self.assertNotIn('data_gap',[r['close_reason'] for r in rows])

    def test_short_gaps_pause_silence_clock_without_becoming_sound(self):
        for index in range(0,FS*4,480):
            self.frame(1,index,index<FS,gap=round(1.2*FS)<=index<round(1.3*FS))
        self.recorder.close()
        row=self.parts()[0]
        self.assertEqual(row['close_reason'],'silence_timeout')
        self.assertEqual(row['end_sample'],round(2.6*FS))
        self.assertEqual(row['missing_samples'],round(.1*FS))

    def test_gap_does_not_count_towards_sound_confirmation(self):
        for index in range(0,round(.2*FS),480):
            self.frame(1,index,True,gap=index>=round(.03*FS))
        self.recorder.close()
        self.assertEqual(self.parts(),[])

    def test_confirmation_can_accumulate_real_sound_across_short_gaps(self):
        for index in range(0,round(.25*FS),480):
            self.frame(1,index,True,gap=(index//480)%5==2)
        self.recorder.close('boot_stop')
        rows=self.parts()
        self.assertEqual(len(rows),1)
        self.assertGreater(rows[0]['confirmed_sample'],round(.1*FS))
        self.assertEqual(rows[0]['end_sample'],round(.25*FS))
        self.assertGreater(rows[0]['missing_samples'],0)

    def test_strict_gap_policy_can_be_selected(self):
        self.recorder.config.data_gap_tolerance_seconds=0
        for index in range(0,FS*2,480):
            self.frame(1,index,index<FS,gap=index==FS)
        self.recorder.close()
        self.assertEqual(self.parts()[0]['close_reason'],'data_gap')

    def test_part_boundary_does_not_create_an_empty_followup_file(self):
        for index in range(0, FS*10, 480):
            self.frame(1,index,True)
        self.recorder.close('boot_stop')
        self.assertEqual(len(self.parts()),1)
        self.assertFalse(list(self.recorder.root.glob('*.tmp')))

    def test_invalid_event_config_is_rejected(self):
        for change in (dict(enabled='yes'), dict(pre_roll_seconds=-1), dict(silence_seconds=0),
                       dict(start_confirm_seconds=float('nan')), dict(max_part_seconds=1),
                       dict(data_gap_tolerance_seconds=-1),dict(data_gap_tolerance_seconds=3),
                       dict(transient_peak_dbfs='loud'), dict(min_independent_fraction=True)):
            with self.assertRaises(ValueError):
                EventConfig(**change)


def delayed_scene(signal, angle):
    frequency=np.fft.rfftfreq(len(signal),1/FS)
    direction=np.array([np.cos(np.deg2rad(angle)),np.sin(np.deg2rad(angle))])
    delays=-POSITIONS@direction/343
    return np.fft.irfft(np.fft.rfft(signal)[:,None]*np.exp(-2j*np.pi*frequency[:,None]*delays),
                       n=len(signal),axis=0)


class CaptureIntegrationTests(unittest.TestCase):
    def test_events_can_be_disabled_without_disabling_continuous_audio(self):
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            session=Session(folder,dict(directions=[0]),event_config=EventConfig(enabled=False))
            session.feed(0,np.zeros((HOP,4)))
            session.feed(HOP,np.zeros((HOP,4)))
            session.close()
            self.assertFalse(Path(folder,'sound_events').exists())
            self.assertTrue(Path(folder,'microphones.wav').exists())
            self.assertTrue(Path(folder,'source_001.wav').exists())

    def run_session(self, raw, folder, **options):
        session=Session(folder,options)
        try:
            for index in range(0,len(raw)-HOP+1,HOP):
                session.feed(index,raw[index:index+HOP])
        finally:
            session.close('boot_stop')
        return session

    def test_new_source_retroactively_enhances_real_raw_pre_roll(self):
        count=FS*5//HOP*HOP
        signal=np.zeros(count)
        t=np.arange(count)/FS
        signal[FS*2:FS*3]=.08*np.sin(2*np.pi*900*t[FS*2:FS*3])
        # Quiet actual ADC background must be preserved, not replaced by zeros.
        raw=delayed_scene(signal,37)+.0003
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            self.run_session(raw,folder,max_sources=1)
            paths=list(Path(folder,'sound_events').glob('source_*.json'))
            self.assertTrue(paths)
            row=json.loads(paths[0].read_text())
            self.assertEqual(row['pre_roll_processing'],'retrospective_current_gcc_direction')
            self.assertEqual(row['available_pre_roll_samples'],FS)
            with wave.open(str(paths[0].with_suffix('.wav'))) as wav:
                pre=np.frombuffer(wav.readframes(FS//2),'<i2')
            self.assertGreater(np.count_nonzero(pre),len(pre)*.9)

    def test_single_localized_impulse_is_not_lost_to_three_frame_track_confirmation(self):
        count=round(FS*3.5)//HOP*HOP
        signal=np.zeros(count)
        signal[round(FS*1.3)]=.3
        raw=delayed_scene(signal,37)
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            self.run_session(raw,folder,max_sources=1)
            rows=[json.loads(p.read_text()) for p in Path(folder,'sound_events').glob('source_*.json')]
            self.assertTrue(rows)
            self.assertEqual(rows[0]['trigger_kind'],'transient')
            self.assertEqual(rows[0]['available_pre_roll_samples'],FS)

    def test_writer_failure_still_closes_continuous_audio_and_pipeline(self):
        from fault_pipeline import PipelineConfig
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            session=Session(folder,dict(directions=[0]),pipeline_config=PipelineConfig())
            session.feed(0,np.zeros((HOP,4)))
            session.event_recorder.error='test_disk_failure'
            with self.assertRaises(RuntimeError):
                session.close()
            self.assertTrue(session.info.closed)
            self.assertTrue(session.pipeline.closed)
            self.assertFalse(session.pipeline.thread.is_alive())
            with wave.open(str(Path(folder,'microphones.wav'))) as wav:
                self.assertEqual(wav.getnframes(),HOP)


if __name__=='__main__':
    unittest.main()
