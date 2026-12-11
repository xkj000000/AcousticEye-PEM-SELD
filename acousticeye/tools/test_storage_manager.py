"""Retention decisions, disk guards and live recording integration in isolated temp trees."""
from collections import namedtuple
import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
import wave

import numpy as np

from event_recording import EventConfig
from fault_pipeline import FaultPipeline, PipelineConfig, atomic_json
from record_sources import FS, HOP, Session
from storage_manager import RawAudioRing, StorageConfig, StorageManager
from test_sources import scene

DiskUsage = namedtuple('DiskUsage', 'total used free')


class StorageTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)/'recordings'
        self.manager = StorageManager(self.root, start_worker=False,
            disk_usage=lambda _: DiskUsage(10**12, 0, 10**12))
        self.folder = self.manager.new_session_folder('test')

    def tearDown(self):
        self.manager.close()
        self.temp.cleanup()

    def artifact(self, key, status='unreviewed', size=100, active=False, age=0, **fields):
        path = self.folder/(key+'.wav')
        path.write_bytes(b'x'*size)
        self.manager.register(key, self.folder, fields.pop('kind','model'), [path],
                              status=status, active=active, **fields)
        if age:
            self.manager.db.execute('UPDATE artifacts SET updated=? WHERE id=?', (time.time()-age,key))
            self.manager.db.commit()
        return path

    def status(self, key):
        row = self.manager.db.execute('SELECT status FROM artifacts WHERE id=?', (key,)).fetchone()
        return row[0] if row else None

    def test_disabled_auto_cleanup_preserves_expired_audio_and_verdicts(self):
        self.manager.config.auto_delete_enabled=False
        paths=[self.artifact('saved_normal','normal',age=86400*10),
               self.artifact('saved_fault','fault',age=86400*10),
               self.artifact('saved_review','unreviewed',age=86400*10)]
        self.manager.db.execute('INSERT INTO verdicts VALUES (?,?,?,?,?,?,?)',
            ('saved-verdict','managed/test',1,0,48000,0,time.time()-86400*10))
        self.manager.db.commit()
        status=self.manager.maintain()
        self.assertTrue(all(path.exists() for path in paths))
        self.assertEqual(status['deleted_bytes'],0)
        self.assertFalse(status['auto_delete_enabled'])
        self.assertEqual(self.manager.db.execute('SELECT count(*) FROM verdicts').fetchone()[0],1)

    def test_disabled_auto_cleanup_blocks_capacity_without_deleting_saved_audio(self):
        self.manager.config.auto_delete_enabled=False
        self.manager.config.max_total_gb=.0001
        path=self.artifact('saved','normal',size=300000,age=1000)
        status=self.manager.maintain()
        self.assertTrue(path.exists())
        self.assertTrue(status['blocked'])
        with self.assertRaises(RuntimeError):
            self.manager.ensure_writable()

    def test_full_raw_save_keeps_more_than_the_short_rolling_cache(self):
        self.manager.config.save_full_raw=True
        self.manager.config.raw_cache_seconds=1
        audio,_=scene([0],seconds=2.2)
        with contextlib.redirect_stdout(io.StringIO()):
            session=Session(self.folder,dict(max_sources=1),storage=self.manager,event_config=EventConfig(enabled=False))
            try:
                for index in range(0,len(audio),HOP):
                    session.feed(index,audio[index:index+HOP])
            finally:
                session.close('boot_stop')
        with wave.open(str(self.folder/'microphones.wav')) as saved:
            self.assertEqual(saved.getnframes(),len(audio))
            self.assertEqual(saved.getnchannels(),4)
        with wave.open(str(self.folder/'raw_context/recent.wav')) as recent:
            self.assertLessEqual(recent.getnframes(),FS)

    def test_normal_expires_fault_and_pending_are_protected(self):
        normal = self.artifact('normal', 'normal', age=601)
        fault = self.artifact('fault', 'fault', age=601)
        pending = self.artifact('pending', 'pending', age=86400*8)
        active = self.artifact('active', 'normal', active=True, age=86400*8)
        self.manager.maintain()
        self.assertFalse(normal.exists())
        for path in (fault,pending,active): self.assertTrue(path.exists())
        self.assertEqual(self.status('pending'), 'pending')

    def test_fault_expires_after_seven_days(self):
        old = self.artifact('old', 'fault', age=7*86400+1)
        recent = self.artifact('recent', 'fault', age=7*86400-60)
        self.manager.maintain()
        self.assertFalse(old.exists())
        self.assertTrue(recent.exists())

    def test_unknown_expires_as_unknown_never_normal(self):
        path = self.artifact('unknown', age=86401)
        self.manager.maintain()
        self.assertFalse(path.exists())
        events = (self.root/'.storage'/'cleanup.jsonl').read_text(encoding='utf-8')
        self.assertIn('retention_expired_unreviewed', events)
        self.assertNotIn('retention_expired_normal', events)

    def test_unknown_quota_evicts_oldest_explicitly(self):
        self.manager.config.unreviewed_max_gb = .000001  # 1000 bytes
        older = self.artifact('older', size=800, age=20)
        newer = self.artifact('newer', size=800, age=10)
        self.manager.maintain()
        self.assertFalse(older.exists())
        self.assertTrue(newer.exists())
        self.assertIn('unreviewed_quota', (self.root/'.storage'/'cleanup.jsonl').read_text())

    def test_capacity_prioritizes_normal_then_unknown_then_fault(self):
        normal = self.artifact('normal', 'normal', size=400000)
        unknown = self.artifact('unknown', size=300000)
        fault = self.artifact('fault', 'fault', size=500000, age=100)
        self.manager.config.max_total_gb = .001
        self.manager.config.unreviewed_max_gb = .001
        self.manager.maintain()
        self.assertFalse(normal.exists())
        self.assertTrue(unknown.exists());self.assertTrue(fault.exists())
        self.manager.config.max_total_gb = .0006
        self.manager.maintain()
        self.assertFalse(unknown.exists());self.assertTrue(fault.exists())
        self.manager.config.max_total_gb = .0001
        self.manager.maintain()
        self.assertFalse(fault.exists())

    def test_unregistered_and_legacy_files_are_never_deleted(self):
        legacy = self.root/'old_session';legacy.mkdir()
        old = legacy/'old.wav';old.write_bytes(b'L'*100000)
        user = self.folder/'user_document.txt';user.write_bytes(b'U'*100000)
        self.manager.config.max_total_gb = .0001
        status = self.manager.maintain()
        self.assertTrue(old.exists());self.assertTrue(user.exists())
        self.assertGreaterEqual(status['recordings_bytes'],200000)
        with self.assertRaises(RuntimeError): self.manager.ensure_writable()

    def test_insufficient_free_space_stops_instead_of_deleting_pending(self):
        pending = self.artifact('pending','pending',size=10000)
        normal = self.artifact('normal','normal',size=10000)
        self.manager.disk_usage = lambda _: DiskUsage(10**12,10**12,0)
        status = self.manager.maintain()
        self.assertFalse(normal.exists());self.assertTrue(pending.exists())
        self.assertTrue(status['blocked'])
        with self.assertRaises(RuntimeError): self.manager.ensure_writable()

    def test_timeout_and_shutdown_keep_unknown_status(self):
        self.artifact('job','pending',active=True)
        self.manager.mark_unreviewed('job','model_timeout')
        self.assertEqual(self.status('job'),'unreviewed')
        self.artifact('other','pending',active=True)
        self.manager.close_session(self.folder)
        self.assertEqual(self.status('other'),'unreviewed')
        self.assertEqual(self.manager.db.execute('SELECT sum(active) FROM artifacts').fetchone()[0],0)

    def test_background_timer_runs_without_new_audio(self):
        other=Path(self.temp.name)/'timer_recordings'
        checked=threading.Event()
        checks=[]
        def disk_usage(_):
            checks.append(time.time())
            if len(checks)>=2:checked.set()
            return DiskUsage(10**12,0,10**12)
        manager=StorageManager(other,StorageConfig(cleanup_interval_seconds=1),disk_usage=disk_usage)
        try:
            folder=manager.new_session_folder('idle')
            path=folder/'old.wav';path.write_bytes(b'old')
            manager.register('old',folder,'model',[path],status='normal')
            with manager.lock:
                manager.db.execute('UPDATE artifacts SET updated=?',(time.time()-601,));manager.db.commit()
            self.assertTrue(checked.wait(5),'background cleanup did not run')
            with manager.lock:
                self.assertFalse(path.exists())
                self.assertGreaterEqual(manager.last_status['deleted_bytes'],3)
        finally:manager.close()

    def test_event_requires_full_normal_coverage_and_fault_is_sticky(self):
        self.artifact('event',kind='event',source=1,start=0,end=5*FS,
                      analysis_start=FS,analysis_end=4*FS)
        def verdict(key,start,end,fault=False):
            self.artifact(key,'pending',source=1,start=start,end=end)
            self.manager.record_verdict(self.folder,dict(segment_id=key,source_id=1,
                start_sample=start,end_sample=end,missing_samples=0),dict(is_fault=fault))
        verdict('first',0,2*FS)
        self.assertEqual(self.status('event'),'unreviewed')
        verdict('second',2*FS,4*FS)
        self.assertEqual(self.status('event'),'normal')
        self.manager.db.execute('UPDATE artifacts SET updated=123 WHERE id=?',('event',))
        verdict('third',3*FS,5*FS)
        self.assertEqual(self.manager.db.execute('SELECT updated FROM artifacts WHERE id=?',('event',)).fetchone()[0],123)
        verdict('fault',4*FS,5*FS,True)
        self.assertEqual(self.status('event'),'fault')
        verdict('later',0,5*FS)
        self.assertEqual(self.status('event'),'fault')

    def test_gapped_and_manual_test_results_never_classify_normal(self):
        for key,gaps,test in [('gap',256,False),('test',0,True)]:
            self.artifact(key,'pending')
            self.manager.record_verdict(self.folder,dict(segment_id=key,source_id=1,start_sample=0,
                end_sample=FS,missing_samples=gaps),dict(is_fault=False,test_result=test))
            self.assertEqual(self.status(key),'unreviewed')

    def test_raw_evidence_is_exact_four_channel_pcm(self):
        ring = RawAudioRing()
        data = np.arange(4000,dtype='<i2').tobytes()
        ring.append(100,data)
        snapshot = ring.snapshot(50,600)
        self.manager.save_raw(self.folder,'fault_one',snapshot,fault=True)
        path = self.folder/'raw_context'/'fault_one.wav'
        with wave.open(str(path)) as wav:
            self.assertEqual((wav.getnchannels(),wav.getsampwidth(),wav.getframerate()),(4,2,48000))
            self.assertEqual(wav.readframes(1000),data[:500*8])
        meta = json.loads(path.with_suffix('.json').read_text())
        self.assertTrue(meta['clipped']);self.assertEqual(meta['start_sample'],100)
        self.assertEqual(self.manager.db.execute("SELECT status FROM artifacts WHERE kind='raw_context'").fetchone()[0],'fault')

    def test_log_rotation_is_bounded_and_does_not_touch_other_files(self):
        self.manager.config.log_rotate_mb = .0001
        log = self.manager.log(self.folder/'events.jsonl',self.folder)
        sibling = self.folder/'events.user.jsonl';sibling.write_text('keep')
        try:
            for _ in range(50):log.write('x'*90+'\n')
            self.assertLessEqual(sum(p.stat().st_size for p in log.paths if p.exists()),400)
            self.manager.maintain(now=time.time()+9*86400)
            self.assertTrue(log.path.exists());self.assertEqual(sibling.read_text(),'keep')
        finally:log.close()

    def test_only_one_manager_and_restart_recovers_orphans(self):
        self.artifact('crashed','pending',active=True)
        with self.assertRaises((RuntimeError,OSError)):
            StorageManager(self.root,start_worker=False)
        self.manager.close()
        self.manager = StorageManager(self.root,start_worker=False)
        self.assertEqual(self.status('crashed'),'unreviewed')
        self.assertEqual(self.manager.db.execute('SELECT active FROM artifacts WHERE id=?',('crashed',)).fetchone()[0],0)

    def test_outside_paths_and_links_are_refused(self):
        external = Path(self.temp.name)/'external';external.mkdir()
        target = external/'keep.wav';target.write_bytes(b'keep')
        with self.assertRaises(ValueError):self.manager.register('bad',self.folder,'raw',[target])
        # Windows may lack symlink privilege; junctions provide the same boundary check.
        link = self.folder/'linked'
        if os.name=='nt':
            import subprocess
            subprocess.run(['cmd','/c','mklink','/J',str(link),str(external)],check=True,capture_output=True)
        else:link.symlink_to(external,target_is_directory=True)
        try:
            with self.assertRaises(ValueError):self.manager.register('badlink',self.folder,'raw',[link/'keep.wav'])
            self.assertEqual(target.read_bytes(),b'keep')
        finally:
            if os.name=='nt':link.rmdir()
            else:link.unlink()

    def test_production_session_uses_events_and_raw_ring_without_full_wavs(self):
        signal,_ = scene([60],seconds=2.5)
        with contextlib.redirect_stdout(io.StringIO()):
            session = Session(self.folder,dict(directions=[60]),event_config=EventConfig(),storage=self.manager,
                              pipeline_config=PipelineConfig())
            try:
                for index in range(0,len(signal),HOP):session.feed(index,signal[index:index+HOP])
            finally:session.close('boot_stop')
        self.assertFalse((self.folder/'microphones.wav').exists())
        self.assertFalse(list(self.folder.glob('source_*.wav')))
        self.assertTrue(list((self.folder/'sound_events').glob('*.wav')))
        self.assertTrue(list((self.folder/'handoff'/'audio').glob('*.wav')))
        with wave.open(str(self.folder/'raw_context'/'recent.wav')) as wav:
            self.assertEqual(wav.getnframes(),len(signal))
            self.assertLessEqual(wav.getnframes(),60*FS)
        self.assertEqual(self.manager.db.execute('SELECT sum(active) FROM artifacts').fetchone()[0],0)
        self.assertNotIn('pending',dict(self.manager.db.execute('SELECT status,count(*) FROM artifacts GROUP BY status')))

    def test_pipeline_tracks_alternate_result_filename_and_saves_fault_context(self):
        contexts=[]
        pipeline = FaultPipeline(self.folder,start_worker=False,storage=self.manager,raw_context=contexts.append)
        try:
            for index in range(0,FS*2,HOP):
                pipeline.feed(1,np.zeros(min(HOP,FS*2-index)),dict(sample=index,active=True,direction_deg=80,output_dbfs=-30))
            while pipeline.publish_one():pass
            key = next(iter(pipeline.pending))
            result = dict(protocol='acousticeye.result.v1',session_id=pipeline.session_id,
                          segment_id=key,source_id=1,is_fault=True,label='fixture',score=.9)
            atomic_json(pipeline.root/'results'/'custom_filename.json',result)
            with contextlib.redirect_stdout(io.StringIO()):pipeline.poll_results()
            self.assertEqual(len(contexts),1);self.assertEqual(self.status(key),'fault')
            paths=json.loads(self.manager.db.execute('SELECT paths FROM artifacts WHERE id=?',(key,)).fetchone()[0])
            self.assertIn((pipeline.root/'processed'/'custom_filename.json').relative_to(self.root).as_posix(),paths)
            self.assertEqual(self.manager.db.execute('SELECT active FROM artifacts WHERE id=?',(key,)).fetchone()[0],0)
            atomic_json(pipeline.root/'results'/(key+'.json'),dict(bad='invalid'))
            pipeline.poll_results()
            owners = [row for row in self.manager.db.execute('SELECT paths FROM artifacts')
                      if (pipeline.root/'rejected'/(key+'.json')).relative_to(self.root).as_posix() in json.loads(row[0])]
            self.assertEqual(len(owners),1)
        finally:pipeline.close();self.manager.close_session(self.folder)

    def test_evidence_storage_error_is_not_rejected_as_bad_model_result(self):
        pipeline = FaultPipeline(self.folder,start_worker=False,storage=self.manager)
        request = dict(segment_id='job',source_id=1,start_sample=0,end_sample=FS,
                       missing_samples=0,direction_valid=True,direction_deg=90)
        pipeline.pending['job'] = request,time.monotonic()
        result = dict(protocol='acousticeye.result.v1',session_id=pipeline.session_id,
                      segment_id='job',source_id=1,is_fault=True,label='fixture',score=.9)
        atomic_json(pipeline.root/'results'/'job.json',result)
        try:
            with patch.object(self.manager,'record_verdict',side_effect=OSError('disk failure')):
                with self.assertRaisesRegex(RuntimeError,'存储模型结果'):pipeline.poll_results()
            self.assertTrue((pipeline.root/'results'/'job.json').exists())
            self.assertFalse(list((pipeline.root/'rejected').iterdir()))
        finally:pipeline.close();self.manager.close_session(self.folder)


class RawRingTests(unittest.TestCase):
    def test_exact_capacity_trims_partial_blocks_and_marks_gaps(self):
        ring=RawAudioRing(1)
        ring.append(0,b'A'*(FS*3//4*8))
        ring.append(FS*3//4,b'B'*(FS*3//4*8),gap=True)
        data,meta=ring.snapshot(0,FS*2)
        self.assertEqual(len(data),FS*8)
        self.assertEqual(meta['start_sample'],FS//2)
        self.assertEqual(meta['missing_samples'],FS*3//4)
        self.assertEqual(data[:FS//4*8],b'A'*(FS//4*8))
        self.assertTrue(meta['clipped'])
        self.assertIsNone(ring.snapshot(0,FS//4))
        with self.assertRaises(ValueError):ring.append(0,b'C'*8)

    def test_default_ring_keeps_only_last_sixty_seconds(self):
        ring=RawAudioRing()
        for second in range(70):ring.append(second*FS,bytes([second])*(FS*8))
        data,meta=ring.snapshot()
        self.assertEqual(len(data),60*FS*8);self.assertEqual(meta['start_sample'],10*FS)
        self.assertEqual(data[0],10);self.assertEqual(data[-1],69)

    def test_config_rejects_invalid_values(self):
        for changes in [dict(raw_cache_seconds=0),dict(enabled='true'),dict(max_total_gb=float('nan')),
                        dict(min_free_gb=-1),dict(unreviewed_max_gb=11),dict(log_backups=0)]:
            with self.subTest(changes=changes),self.assertRaises(ValueError):StorageConfig(**changes)


if __name__=='__main__':unittest.main()
