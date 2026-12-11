"""Integration checks against the actual pinned ODAS executable, without hardware."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import time
import unittest
import wave

import numpy as np
from odas_config import ROOT, FS, LATENCY
from odas_engine import OdasEngine
from record_sources import Session, HOP
from fault_pipeline import PipelineConfig
from event_recording import EventConfig


def scene(seconds=10):
    count=FS*seconds;frequencies=np.fft.rfftfreq(count,1/FS);t=np.arange(count)/FS
    rng=np.random.default_rng(31);raw=np.zeros((count,4));positions=np.array([[.025,0],[-.025,0],[0,.025],[0,-.025]])
    references=[]
    for source,angle in enumerate((0,90)):
        spectrum=np.fft.rfft(rng.normal(size=count));spectrum[(frequencies<300)|(frequencies>6000)]=0
        spectrum*=.2+np.exp(-((frequencies-(900+source*1600))/900)**2)
        signal=np.fft.irfft(spectrum)*(.15+.85*np.sin(np.pi*t*(2+source*.4))**4)
        signal*=.025/np.std(signal)
        if source:signal[t>6]=0
        references.append(signal)
        unit=np.array([np.cos(np.deg2rad(angle)),np.sin(np.deg2rad(angle))])
        delays=-positions@unit/343
        raw+=np.fft.irfft(np.fft.rfft(signal)[:,None]*np.exp(-2j*np.pi*frequencies[:,None]*delays),n=count,axis=0)
    return np.round(raw*32768).astype('<i2')/32768.,np.array(references).T


@unittest.skipUnless((ROOT/'build_odas/bin/odaslive.exe').exists(),'build ODAS to run native integration checks')
class NativeOdasTests(unittest.TestCase):
    def test_native_tcp_separation_timing_and_independent_stop(self):
        raw,reference=scene();start=FS*20
        with tempfile.TemporaryDirectory() as directory:
            engine=OdasEngine(directory,start_index=start,offline=True);outputs=[]
            try:
                for index in range(0,len(raw),HOP):outputs.extend(engine.process(raw[index:index+HOP],start+index))
                outputs.extend(engine.finish(start+len(raw)))
                self.assertEqual(engine.process_handle.poll(),0)
                keys=sorted({key for key,_,_ in outputs});self.assertEqual(len(keys),2)
                aligned=[]
                for key in keys:
                    rows=[(x,m) for k,x,m in outputs if k==key]
                    self.assertTrue(rows)
                    for (x,a),(y,b) in zip(rows,rows[1:]):self.assertEqual(a['sample']+len(x),b['sample'])
                    self.assertEqual(rows[-1][1]['sample']+len(rows[-1][0]),start+len(raw))
                    self.assertTrue(all(m['localization_method']=='odas_srp_phat_hsda' and m['algorithmic_latency_samples']==LATENCY for _,m in rows))
                    full=np.zeros(len(raw))
                    for x,m in rows:full[m['sample']-start:m['sample']-start+len(x)]=x
                    aligned.append(full)
                # A known source reference detects a hop clock mistake independently
                # of the adapter implementation. No room-performance claim follows.
                coefficients=np.linalg.lstsq(reference[FS*2:FS*5],np.array(aligned).T[FS*2:FS*5],rcond=None)[0]
                self.assertGreater(np.max(abs(coefficients[0])),.4)
                self.assertGreater(np.max(abs(coefficients[1])),.6)
                stop_key=keys[int(np.argmax(abs(coefficients[1])))]
                last=[m for key,_,m in outputs if key==stop_key and m['sample']>=start+FS*8]
                self.assertTrue(last)
                self.assertLess(sum(m['active'] for m in last)/len(last),.1)
                continuing=[m for key,_,m in outputs if key!=stop_key and m['sample']>=start+FS*8]
                self.assertGreater(sum(m['active'] for m in continuing)/len(continuing),.8)
            finally:engine.close()
            self.assertTrue(all(not t.is_alive() for t in engine.threads))

    def test_session_model_events_and_delayed_gap_labels(self):
        raw,_=scene(8);start=FS*10;gap_a,gap_b=FS*3,FS*3+HOP*20
        with tempfile.TemporaryDirectory() as directory,contextlib.redirect_stdout(io.StringIO()):
            folder=Path(directory);engine=OdasEngine(folder,start_index=start,offline=True)
            session=Session(folder,{},start_index=start,engine=engine,
                pipeline_config=PipelineConfig(max_pending=32),event_config=EventConfig())
            try:
                for index in range(0,len(raw),HOP):
                    if gap_a<=index<gap_b:continue
                    session.feed(start+index,raw[index:index+HOP])
            finally:session.close()
            self.assertEqual(session.gap_samples,gap_b-gap_a)
            rows=[json.loads(line) for line in (folder/'events.jsonl').read_text().splitlines()]
            audio=[m for m in rows if m['event']=='audio']
            marked=[m for m in audio if m.get('data_gap')]
            self.assertTrue(marked)
            for m in audio:
                overlaps=m['sample']<start+gap_b and m['sample']+512>start+gap_a
                self.assertEqual(m['data_gap'],overlaps)
            requests=[json.loads(p.read_text()) for p in (folder/'handoff/requests').glob('*.json')]
            self.assertTrue(any(p['missing_samples'] for p in requests))
            self.assertTrue(all(p['localization_method']=='odas_srp_phat_hsda' for p in requests))
            for request in requests:
                with wave.open(str(folder/'handoff'/request['audio_path'])) as handle:
                    self.assertEqual((handle.getframerate(),handle.getnchannels(),handle.getnframes()),(48000,1,96000))
            events=[json.loads(p.read_text()) for p in (folder/'sound_events').glob('source_*.json')]
            self.assertEqual({p['source_id'] for p in events},{1,2})
            self.assertTrue(all(p['localization_method']=='odas_srp_phat_hsda' for p in events))
            self.assertEqual(json.loads((folder/'.odas/runtime.json').read_text())['process_exit_code'],0)

    def test_silence_and_external_engine_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            engine=OdasEngine(directory,offline=True)
            try:
                outputs=[]
                for index in range(0,FS,HOP):outputs.extend(engine.process(np.zeros((HOP,4)),index))
                outputs.extend(engine.finish(FS))
                self.assertFalse(outputs)
                self.assertGreater(engine.display_revision,0)
                self.assertFalse(engine.display_outputs)
            finally:engine.close()
        with tempfile.TemporaryDirectory() as directory:
            engine=OdasEngine(directory)
            try:
                engine.process_handle.terminate();engine.process_handle.wait(timeout=3)
                with self.assertRaisesRegex(RuntimeError,'ODAS'):engine.process(np.zeros((HOP,4)),0)
            finally:engine.close()


if __name__=='__main__':unittest.main()
