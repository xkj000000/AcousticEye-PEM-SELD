import json
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
import wave
import numpy as np
from audio_preview import AudioPreview
from session_finalize import ScopedBoardLink,SessionFinalizers


class MonitorLifecycleTests(unittest.TestCase):
    def test_preview_does_not_rewrite_unchanged_audio_and_keeps_quality_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            engine=SimpleNamespace(phase='learning',iteration=9,updates=0,start_index=48000,
                received=48000+18*48000,emitted=48000,error=None,
                config=SimpleNamespace(learn_start_seconds=6,window_seconds=12,initial_iterations=50))
            preview=AudioPreview(directory,engine);preview.stop.set();preview.thread.join()
            try:
                preview.append('source_001_preview.wav',48000,np.ones(4800)*.01,
                    dict(direction_valid=False,direction_deg=70,active=False))
                preview.publish();p=Path(directory)/'.monitor/source_001_preview.wav';stamp=p.stat().st_mtime_ns
                preview.publish();self.assertEqual(p.stat().st_mtime_ns,stamp)
                state=json.loads((p.parent/'status.json').read_text());row=state['files'][p.name]
                self.assertFalse(row['direction_valid']);self.assertFalse(row['active'])
                self.assertEqual(state['initial_collect_samples'],18*48000);self.assertEqual(state['iteration_total'],50)
                self.assertEqual(row['file_mtime_ns'],stamp)
            finally:preview.close()
            self.assertEqual(json.loads((p.parent/'status.json').read_text())['state'],'closed')

    def test_raw_preview_exposes_channel_variation_and_clipping(self):
        with tempfile.TemporaryDirectory() as directory:
            preview=AudioPreview(directory,object());preview.stop.set();preview.thread.join()
            raw=np.random.default_rng(8).normal(0,.01,(4800,4))
            raw[:,1]=0
            raw[:,3]=np.tile([-1.,1.],2400)
            try:
                preview.append('raw_preview.wav',0,raw)
                preview.publish()
                data=json.loads((Path(directory)/'.monitor/status.json').read_text())
                quality=data['files']['raw_preview.wav']['channel_quality']
                self.assertFalse(quality[0]['flat'])
                self.assertTrue(quality[1]['flat'])
                self.assertEqual(quality[3]['clipping_fraction'],1.)
            finally:preview.close()

    def test_preview_is_bounded_and_has_capture_offset(self):
        with tempfile.TemporaryDirectory() as directory:
            preview=AudioPreview(directory,object());preview.stop.set();preview.thread.join()
            try:
                for second in range(8):preview.append('raw_preview.wav',second*48000,np.ones((48000,4))*.01)
                preview.publish()
                with wave.open(str(Path(directory)/'.monitor/raw_preview.wav')) as w:
                    self.assertEqual(w.getnframes(),96000);self.assertEqual(w.getnchannels(),4)
                status=json.loads((Path(directory)/'.monitor/status.json').read_text())
                self.assertEqual(status['files']['raw_preview.wav']['start_sample'],6*48000)
            finally:preview.close()

    def test_old_session_cannot_clear_new_session_leds(self):
        class Target:
            def __init__(self):self.sent=[]
            def set_mask(self,mask):self.sent.append(mask)
        target=Target();old=ScopedBoardLink(target);new=ScopedBoardLink(target)
        old.set_mask(1);old.deactivate();new.set_mask(2);old.set_mask(0)
        self.assertEqual(target.sent,[1,2])

    def test_buffered_finish_does_not_hold_receiver(self):
        entered=threading.Event();release=threading.Event()
        class Session:
            session_link=None
            def close(self,reason):entered.set();release.wait(timeout=3)
        jobs=SessionFinalizers();jobs.submit(Session(),'boot_stop')
        self.assertTrue(entered.wait(timeout=1));self.assertTrue(jobs.jobs[0].is_alive())
        jobs.require_capacity();release.set();jobs.close();self.assertFalse(jobs.jobs)


if __name__=='__main__':unittest.main()
