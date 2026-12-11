import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from learned_engine import LearnedEngine,StreamConfig,HOP,FS
from test_sources import scene


@unittest.skipUnless(importlib.util.find_spec('ssspy'),'optional separation environment')
class BufferedEngineTests(unittest.TestCase):
    def test_led_evidence_must_be_recent_in_capture_clock_as_well_as_wall_clock(self):
        import time
        from types import SimpleNamespace
        from localization_evidence import TrackHistory
        h=TrackHistory();h.add([(10,np.zeros(512),dict(sample=0,direction_deg=20,
            spatial_score=.9,source_activity_probability=.9,direction_status='tracked',native_source_id=100,data_gap=False))])
        engine=LearnedEngine.__new__(LearnedEngine)
        engine.model_directions=[(20,.9),(200,.9)];engine.evidence=SimpleNamespace(history=h)
        engine.located={10:dict(angle=20,active=True,updated=time.monotonic(),sample=0,end_sample=512,native_source_id=100)}
        engine.received=FS*2
        self.assertIsNone(engine.live_source(1))
        engine.received=512
        self.assertEqual(engine.live_source(1)['native_source_id'],100)
        self.assertIsNone(engine.live_source(2))

    @unittest.skipUnless(importlib.util.find_spec('nara_wpe'),'optional nara_wpe environment')
    def test_wpe_updates_keep_clock_and_prediction_files(self):
        raw,_=scene([0,90],seconds=4.096)
        cfg=StreamConfig(learn_start_seconds=0,window_seconds=2.048,update_seconds=1.024,
            initial_iterations=8,update_iterations=2,bases=2,use_odas_localization=False,
            dereverb_enabled=True,wpe_taps=3,wpe_initial_iterations=2)
        with tempfile.TemporaryDirectory() as directory:
            engine=LearnedEngine(directory,offline=True,config=cfg);out=[]
            try:
                for i in range(0,len(raw),HOP):out.extend(engine.process(raw[i:i+HOP],i))
                out.extend(engine.finish(len(raw)))
                for key in (1,2):
                    rows=[(y,m) for k,y,m in out if k==key]
                    self.assertEqual(sum(len(y) for y,m in rows),len(raw))
                    self.assertTrue(all(m['dereverberation_enabled'] for y,m in rows))
                    for (a,m),(b,n) in zip(rows,rows[1:]):self.assertEqual(m['sample']+len(a),n['sample'])
                self.assertGreaterEqual(engine.updates,2)
            finally:engine.close()
            self.assertTrue((Path(directory)/'.learned/wpe_initial.npz').exists())
            self.assertTrue((Path(directory)/'.learned/wpe_latest.npz').exists())

    def test_updates_clock_gap_and_complete_tail(self):
        raw,_=scene([0,90],seconds=4.096);start=48000*2
        cfg=StreamConfig(learn_start_seconds=0,window_seconds=2.048,update_seconds=1.024,
            initial_iterations=12,update_iterations=3,bases=2,use_odas_localization=False)
        gap_a,gap_b=168960,169984
        with tempfile.TemporaryDirectory() as directory:
            engine=LearnedEngine(directory,start_index=start,offline=True,config=cfg);out=[]
            try:
                for i in range(0,len(raw),HOP):
                    gap=gap_a<=i<gap_b
                    out.extend(engine.process(np.zeros((HOP,4)) if gap else raw[i:i+HOP],start+i,detect=not gap))
                out.extend(engine.finish(start+len(raw)))
                for source in (1,2):
                    rows=[(x,m) for key,x,m in out if key==source]
                    self.assertEqual(rows[0][1]['sample'],start)
                    self.assertEqual(sum(len(x) for x,_ in rows),len(raw))
                    for (a,m),(b,n) in zip(rows,rows[1:]):self.assertEqual(m['sample']+len(a),n['sample'])
                    for x,m in rows:
                        self.assertEqual(m['data_gap'],start+gap_a<=m['sample']<start+gap_b)
                    self.assertTrue(np.isfinite(np.concatenate([x for x,_ in rows])).all())
                self.assertGreaterEqual(engine.updates,2)
                self.assertIsNone(engine.live_source(1))
            finally:engine.close()
            runtime=json.loads((Path(directory)/'.learned/runtime.json').read_text())
            self.assertFalse(runtime['worker_alive']);self.assertIsNone(runtime['error'])

    def test_realtime_beam_precedes_learning_and_follows_a_new_direction(self):
        from live_separation import LiveSeparation
        from record_sources import POSITIONS, SourceEngine, angle_distance
        from ssspy_backend import steering

        raw,_=scene([0,150],seconds=.512)
        moved,_=scene([90,260],seconds=.768,seed=18)
        config=StreamConfig(learn_start_seconds=0,window_seconds=2.048,update_seconds=1.024,
                            use_odas_localization=False)
        with tempfile.TemporaryDirectory() as directory:
            live=LiveSeparation(directory,POSITIONS,0,config,offline=True)
            engine=SourceEngine(max_sources=2,refinement=live,
                                directional_config={'mode':'geometric','wiener_enabled':False})
            rows=[]
            first_update=len(raw)//2
            try:
                for i in range(0,len(raw)+len(moved),HOP):
                    if i==first_update:
                        field=steering(live.freq,POSITIONS,[0,150])
                        filters=field[:,0,:,None]*np.linalg.pinv(field,rcond=1e-4)
                        live.learner.live_model=(dict(generation=1,window_end=i,
                                                      directions=[(0,1),(150,1)]),filters,None)
                    block=raw[i:i+HOP] if i<len(raw) else moved[i-len(raw):i-len(raw)+HOP]
                    rows.extend(engine.process(block,i))
            finally:
                engine.close()
            first=next(m for _,_,m in rows if m['active'] and m['direction_valid'])
            self.assertLess(first['sample'],first_update)
            self.assertEqual(first['model_generation'],0)
            self.assertTrue(any(m['model_generation']==1 for _,_,m in rows if m['sample']<len(raw)))
            for angle in (90,260):
                match=next(m for _,_,m in rows if m['sample']>=len(raw) and m['active']
                           and angle_distance(m['direction_deg'],angle)<18)
                self.assertEqual(match['model_generation'],0)
                self.assertLess(match['sample']-len(raw),FS//2)
            for key in {key for key,_,_ in rows}:
                clock=[m['sample'] for k,_,m in rows if k==key]
                self.assertTrue(all(b-a==HOP for a,b in zip(clock,clock[1:])))
            self.assertFalse(live.learner.thread.is_alive())

    def test_live_direction_gate_preserves_target_and_bypasses_ambiguous_angles(self):
        from directional_suppression import DirectionalSuppression
        from record_sources import POSITIONS
        from spatial_postfilter import SpatialGateConfig
        from ssspy_backend import steering

        freq = np.fft.rfftfreq(2048, 1 / FS)
        angles = (33., 228.)
        keys = (7, 3)
        focus = (freq >= 1300) & (freq <= 1700)
        gate = DirectionalSuppression(freq, POSITIONS, FS, HOP, SpatialGateConfig(minimum_gain=.06))
        field = steering(freq, POSITIONS, angles)
        separated = np.ones((len(freq), 2), complex)
        for _ in range(80):
            output = gate.apply(field[:, :, 1], separated, keys, angles)
        np.testing.assert_array_equal(output[:, 1], separated[:, 1])
        np.testing.assert_array_equal(output[:gate.band.start], separated[:gate.band.start])
        np.testing.assert_array_equal(output[gate.band.stop:], separated[gate.band.stop:])
        self.assertLess(np.max(abs(output[focus, 0])), .2)

        for _ in range(45):
            output = gate.apply(field[:, :, 0], separated, keys, angles)
        self.assertGreater(np.min(abs(output[:, 0])), .99)
        self.assertLess(np.max(abs(output[focus, 1])), .2)

        ambiguous = gate.apply(field[:, :, 0], separated, keys, (352., 12.))
        np.testing.assert_array_equal(ambiguous, separated)

    def test_five_aligned_tracks_with_separable_frequency_regions(self):
        import wave

        from full_direction_tracks import DirectionTracks
        from live_separation import LiveSeparation
        from record_sources import POSITIONS, SourceEngine, angle_distance, pcm

        angles = (13, 81, 148, 214, 285)
        samples, references = scene(angles, seconds=2.4, seed=391)
        freq = np.fft.rfftfreq(len(samples), 1 / FS)
        delay = -POSITIONS @ np.stack((np.cos(np.deg2rad(angles)), np.sin(np.deg2rad(angles)))) / 343
        components = []
        center = []
        for slot, reference in enumerate(references):
            selected = np.floor((freq - 500) / 155).astype(int) % len(angles) == slot
            weighted = np.fft.rfft(reference) * np.where(selected, 1, .12)
            center.append(np.fft.irfft(weighted, n=len(samples)))
            phase = np.exp(-2j * np.pi * freq[:, None] * delay[:, slot])
            components.append(np.fft.irfft(weighted[:, None] * phase, n=len(samples), axis=0))
        raw = np.sum(components, axis=0)
        config = StreamConfig(direction_gate_enabled=True, direction_gate_minimum_gain=.06,
                              use_odas_localization=False)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            live = LiveSeparation(root, POSITIONS, 0, config, offline=True)
            engine = SourceEngine(max_sources=5, refinement=live,
                                  directional_config={'mode':'geometric','wiener_enabled':False})
            tracks = DirectionTracks(root, 0, FS, pcm, angle_distance, slots=5)
            try:
                for index in range(0, len(raw), HOP):
                    rows = engine.process(raw[index:index+HOP], index, capture=False)
                    tracks.feed(rows)
            finally:
                try:
                    tracks.close(len(raw))
                finally:
                    engine.close()
            self.assertFalse(live.learner.thread.is_alive())
            tail = slice(FS, int(2.2 * FS))
            # The beam is referenced to the array center.
            truth = np.stack([x[tail] for x in center], axis=1)
            truth /= np.linalg.norm(truth, axis=0)
            seen = set()
            for angle, path in zip(tracks.angles, tracks.paths):
                index = min(range(len(angles)), key=lambda i:angle_distance(angles[i], angle))
                self.assertLessEqual(angle_distance(angles[index], angle), 15)
                self.assertNotIn(index, seen)
                seen.add(index)
                with wave.open(str(path), 'rb') as clip:
                    self.assertEqual((clip.getnframes(), clip.getnchannels(), clip.getframerate()),
                                     (len(raw), 1, FS))
                    audio = np.frombuffer(clip.readframes(len(raw)), '<i2')[tail].astype(float)
                correlation = abs(truth.T @ audio) / np.linalg.norm(audio)
                self.assertEqual(int(np.argmax(correlation)), index)
                self.assertGreater(correlation[index], .8)

    def test_silence_does_not_create_activity(self):
        cfg=StreamConfig(learn_start_seconds=0,window_seconds=1.024,update_seconds=1.024,
            initial_iterations=2,update_iterations=2,bases=2,use_odas_localization=False)
        with tempfile.TemporaryDirectory() as directory:
            engine=LearnedEngine(directory,offline=True,config=cfg);out=[]
            try:
                for i in range(0,49152,HOP):out.extend(engine.process(np.zeros((HOP,4)),i))
                out.extend(engine.finish(49152))
                self.assertTrue(out);self.assertFalse(any(m['active'] or m['direction_valid'] for _,_,m in out))
                self.assertFalse(any(np.any(x) for _,x,_ in out))
            finally:engine.close()

    def test_short_capture_is_preserved_without_fabricated_sources(self):
        cfg=StreamConfig(use_odas_localization=False)
        with tempfile.TemporaryDirectory() as directory:
            engine=LearnedEngine(directory,offline=True,config=cfg)
            try:
                for index in range(0,49152,HOP):self.assertFalse(engine.process(np.zeros((HOP,4)),index))
                self.assertFalse(engine.finish(49152));self.assertEqual(engine.phase,'insufficient_data')
            finally:engine.close()


if __name__=='__main__':unittest.main()
