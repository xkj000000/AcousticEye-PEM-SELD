"""Host processing regression: synthetic simultaneous plane waves, no board needed."""
import contextlib
import io
import json
from pathlib import Path
import struct
import tempfile
import unittest
import wave
import zlib

import numpy as np

from event_recording import EventConfig
from fault_pipeline import PipelineConfig
from record_sources import (FS, HOP, POSITIONS, Session, SourceEngine, SingleSourceEngine, DirectionalSourceEngine,
                            SourceActivity, DirectionDisplay, angle_distance, pcm)
from record_wav import StreamParser, TYPE_RAW


def scene(angles, seconds=1.5, seed=42):
    rng = np.random.default_rng(seed)
    length = int(seconds * FS) // HOP * HOP
    freq = np.fft.rfftfreq(length, 1/FS)
    mix = np.zeros((length, 4))
    references = []
    for angle in angles:
        spec = np.fft.rfft(rng.normal(size=length))
        spec[(freq < 500) | (freq > 3500)] = 0
        direction = np.array([np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))])
        arrival = -POSITIONS @ direction / 343
        mix += .2 * np.fft.irfft(spec[:, None] * np.exp(-2j*np.pi*freq[:, None]*arrival), n=length, axis=0)
        references.append(.2 * np.fft.irfft(spec, n=length))
    return mix, references


def packet(seq, index=0):
    data = struct.pack('<Q', index) + bytes(HOP*4*2)
    data += struct.pack('<I', zlib.adler32(data))
    return b'\xa5\x5a' + struct.pack('<HBH', seq, TYPE_RAW, len(data)) + data


class SourceTests(unittest.TestCase):
    def test_tracked_beams_reject_the_other_source_and_align_model_windows(self):
        raw, reference = scene([0, 90], seconds=5)
        reference = np.array(reference).T
        start = FS*10
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            folder = Path(directory)
            options = dict(max_sources=2, min_separation=45, directional_config={})
            engine = DirectionalSourceEngine(start, options)
            session = Session(folder, options, start_index=start, engine=engine,
                              pipeline_config=PipelineConfig(), event_config=EventConfig(enabled=False))
            try:
                for i in range(0, len(raw), HOP):
                    session.feed(start+i, raw[i:i+HOP])
            finally:
                session.close()
            windows = {}
            for path in (folder/'handoff/requests').glob('*.json'):
                row = json.loads(path.read_text(encoding='utf-8'))
                self.assertEqual(row['model_input'], 'directional_beam')
                self.assertEqual(row['enhancement_method'], 'gcc_tracked_direction_null_steering')
                self.assertEqual((row['start_sample']-start) % FS, 0)
                windows.setdefault(row['start_sample'], []).append(row)
            paired = [rows for rows in windows.values()
                      if len(rows)==2 and all(row['direction_valid'] for row in rows)]
            self.assertTrue(paired)
            for row in paired[0]:
                angle = row['direction_deg']
                source = 0 if angle_distance(angle,0)<20 else 1
                self.assertLess(angle_distance(angle,source*90), 20)
                begin,end = row['start_sample']-start,row['end_sample']-start
                with wave.open(str(folder/'handoff'/row['audio_path'])) as wav:
                    beam = np.frombuffer(wav.readframes(wav.getnframes()),'<i2')/32768.
                gains = np.linalg.lstsq(reference[begin:end], beam, rcond=None)[0]
                self.assertGreater(gains[source], .75)
                self.assertLess(abs(gains[1-source]), .25)
            final = json.loads((folder/'handoff/status.json').read_text(encoding='utf-8'))
            self.assertEqual(len(final['direction_window']['sources']), 2)

    def test_single_beam_preserves_reference_when_the_array_sum_cancels(self):
        engine = SingleSourceEngine(0, dict(directional_config={}), reference_channel=0)
        legacy = SingleSourceEngine(0, dict(directional_config={}))
        steering = np.exp(2j * np.pi * engine.freq[:, None] * POSITIONS[:, 0] / 343)
        cancel = steering * np.array([1, -1, 0, 0])
        np.testing.assert_allclose(np.einsum('fm,fm->f', legacy.separation_weights([0])[:, :, 0].conj(),
                                             cancel), 0, atol=1e-12)
        np.testing.assert_allclose(np.einsum('fm,fm->f', engine.separation_weights([0])[:, :, 0].conj(),
                                             cancel), .75 * cancel[:, 0], atol=1e-12)

        raw, _ = scene([37])
        outputs = [item for i in range(0, len(raw), HOP)
                   for item in engine.process(raw[i:i+HOP], i)]
        good = [(audio, info) for _, audio, info in outputs
                if info['direction_valid'] and info['sample'] >= FS//2]
        self.assertGreater(len(good), 100)
        estimate = np.concatenate([audio for audio, _ in good])
        target = np.concatenate([raw[info['sample']:info['sample']+len(audio), 0] for audio, info in good])
        self.assertGreater(np.corrcoef(estimate, target)[0, 1], .99)
        self.assertEqual(good[-1][1]['enhancement_method'], 'reference_blended_spatial_beamformer')
        np.testing.assert_allclose(engine.preroll_filter(1, [1])['weights'],
                                   engine.separation_weights([engine.tracks[1]['angle']])[:, :, 0])

    def test_single_reference_handoff_uses_capture_clock_and_marks_exact_gap(self):
        raw, _ = scene([120], seconds=3)
        raw = np.frombuffer(pcm(raw), '<i2').reshape(-1, 4) / 32768
        start = 10*HOP
        gap = FS//HOP*HOP
        raw[gap:gap+HOP] = 0
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            options = dict(directional_config={})
            engine = SingleSourceEngine(start, options, reference_channel=0)
            session = Session(folder, options, start_index=start, pipeline_config=PipelineConfig(),
                              event_config=EventConfig(enabled=False), engine=engine)
            try:
                for offset in range(0, len(raw), HOP):
                    if offset != gap:
                        session.feed(start + offset, raw[offset:offset+HOP])
            finally:
                session.close()
            paths = list((Path(folder)/'handoff'/'requests').glob('*.json'))
            self.assertTrue(paths)
            request = json.loads(paths[0].read_text(encoding='utf-8'))
            self.assertEqual(request['model_input'], 'raw_reference_mic_1')
            self.assertEqual(request['enhancement_methods'], ['none'])
            self.assertEqual(request['missing_samples'], HOP)
            begin, end = request['start_sample'] - start, request['end_sample'] - start
            with wave.open(str(Path(folder)/'handoff'/request['audio_path']), 'rb') as wav:
                self.assertEqual(wav.readframes(wav.getnframes()), pcm(raw[begin:end, 0]))

    def test_single_mode_tracks_one_source_without_creating_a_second_output(self):
        raw, reference = scene([270], seconds=3)
        engine = SingleSourceEngine(0, dict(directional_config={'wiener_enabled': True}))
        outputs = [item for i in range(0,len(raw),HOP) for item in engine.process(raw[i:i+HOP],i)]
        self.assertEqual({key for key,_,_ in outputs}, {1})
        good = [(audio, info) for _,audio,info in outputs if info['direction_valid'] and info['sample']>=FS]
        self.assertGreater(len(good), 100)
        self.assertLess(np.median([angle_distance(info['direction_deg'],270) for _,info in good]), 3)
        estimated=np.concatenate([audio for audio,_ in good])
        target=np.concatenate([reference[0][info['sample']:info['sample']+len(audio)] for audio,info in good])
        self.assertGreater(np.corrcoef(estimated,target)[0,1], .98)
        self.assertIsNotNone(engine.live_source(1))
        for index in range(len(raw),len(raw)+FS//2,HOP):
            engine.process(np.zeros((HOP,4)),index)
        self.assertIsNone(engine.live_source(1))

    def test_direction_display_updates_active_tracks_without_diagnostic_spam(self):
        display = DirectionDisplay()
        def output(angle, active=True):
            return [(1, None, dict(active=active, direction_deg=angle, output_dbfs=-30))]
        self.assertIsNotNone(display.update([], 0))
        self.assertIsNone(display.update([], .3))
        self.assertIn('35.0', display.update(output(35), .6))
        self.assertIsNone(display.update(output(50), .7))
        self.assertIn('50.0', display.update(output(50), .9))
        status = display.update(output(50, active=False), 1.2)
        self.assertIsNotNone(status)
        self.assertNotIn('50.0', status)
        self.assertIsNone(display.update([], 1.5))

    def test_silence_has_no_sources(self):
        engine = SourceEngine()
        for i in range(20):
            self.assertEqual(engine.process(np.zeros((HOP, 4)), i*HOP), [])

    def test_silent_source_disappears_while_other_talker_continues_and_returns(self):
        first, _ = scene([0], seconds=3.5, seed=11)
        second, _ = scene([90], seconds=3.5, seed=29)
        # Direction error leaves audible leakage in the silent output. Merely
        # testing output amplitude would incorrectly keep source 2 active.
        second[int(1.2*FS):int(2.4*FS)] = 0
        engine = SourceEngine(directions=[5, 85])
        states = dict(both=[], silent=[], resumed=[])
        for index in range(0, len(first), HOP):
            outputs = engine.process((first+second)[index:index+HOP], index)
            active = {key for key, _, info in outputs if info['active']}
            t = index/FS
            window = ('both' if .6 < t < 1.1 else 'silent' if 1.7 < t < 2.3
                      else 'resumed' if 3 < t < 3.4 else None)
            if window:
                states[window].append(active)
        for window in ('both', 'resumed'):
            self.assertGreater(np.mean([s == {1, 2} for s in states[window]]), .9)
        self.assertGreater(np.mean([s == {1} for s in states['silent']]), .9)

    def test_correlated_leakage_above_volume_gate_is_not_a_second_active_source(self):
        rng = np.random.default_rng(7)
        activity = SourceActivity(np.ones(12, dtype=bool), -50)
        for _ in range(100):
            voice = rng.normal(size=12) + 1j*rng.normal(size=12)
            spectrum = np.column_stack((voice, .7*voice))
            outputs = [(key, None, dict(output_dbfs=db, active=False))
                       for key, db in ((1, -20), (2, -23))]
            activity.update(spectrum, [1, 2], outputs)
        self.assertTrue(outputs[0][2]['active'])
        self.assertFalse(outputs[1][2]['active'])

    def test_display_explicitly_retires_one_source_without_repeating_its_angle(self):
        display = DirectionDisplay()
        def output(key, angle, active):
            return (key, None, dict(direction_deg=angle, active=active, output_dbfs=-30))
        display.update([output(1, 85, True), output(2, 145, True)], 0)
        status = display.update([output(1, 85, True), output(2, 145, False)], .3)
        self.assertIn('声源2', status)
        self.assertNotIn('145.0', status)
        status = display.update([output(1, 85, True), output(2, 145, False)], .6)
        self.assertNotIn('声源2', status)

    def test_wav_header_is_readable_before_session_closes(self):
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            session = Session(folder, dict(directions=[0, 90]))
            try:
                for index in range(0, FS+HOP, HOP):
                    session.feed(index, np.zeros((HOP, 4)))
                for name in ('microphones.wav', 'source_001.wav', 'source_002.wav'):
                    with wave.open(str(Path(folder, name)), 'rb') as f:
                        self.assertGreaterEqual(f.getnframes(), FS-HOP)
            finally:
                session.close()

    def test_single_source_and_zero_degree_wrap(self):
        for angle in (35, 355):
            samples, _ = scene([angle], seconds=1)
            engine = SourceEngine()
            outputs = []
            for index in range(0, len(samples), HOP):
                out = engine.process(samples[index:index+HOP], index)
                if index > FS*.6:
                    outputs.extend(out)
            self.assertEqual(len({key for key, _, _ in outputs}), 1)
            self.assertTrue(all(angle_distance(info['direction_deg'], angle) < 6 for _, _, info in outputs))

    def test_full_circle_one_degree_refinement_includes_non_cardinal_angles(self):
        for angle in (12, 37, 123, 217, 308, 359):
            with self.subTest(angle=angle):
                samples, _ = scene([angle], seconds=.7)
                engine = SourceEngine(max_sources=1)
                outputs = []
                for index in range(0, len(samples), HOP):
                    outputs = engine.process(samples[index:index+HOP], index)
                self.assertEqual(len(outputs), 1)
                measured = outputs[0][2]['direction_deg']
                self.assertLess(angle_distance(measured, angle), 2)
                self.assertTrue(0 <= measured < 360)

    def test_rounded_angle_wraps_to_zero_instead_of_360(self):
        engine = SourceEngine(directions=[359.9999])
        samples, _ = scene([0], seconds=.1)
        engine.process(samples[:HOP], 0)
        outputs = engine.process(samples[HOP:HOP*2], HOP)
        self.assertEqual(outputs[0][2]['direction_deg'], 0)

    def test_gcc_phat_direction_is_invariant_to_cross_spectrum_magnitude(self):
        engine = SourceEngine(max_sources=1)
        target = engine.fine_dictionary[37].copy()
        # Whitening must remove positive per-bin magnitude, not merely label
        # the old power-weighted direction estimate as GCC-PHAT.
        magnitude = np.geomspace(.01, 100, len(target))
        original = engine.gcc_phat_refine([(35, 1)], target)
        rescaled = engine.gcc_phat_refine([(35, 1)], target*magnitude)
        self.assertEqual(original[0][0], 37)
        self.assertEqual(rescaled[0][0], 37)

    def test_two_simultaneous_sources_and_directional_preference(self):
        samples, references = scene([0, 90])
        engine = SourceEngine()
        output = {}
        for index in range(0, len(samples), HOP):
            for key, audio, info in engine.process(samples[index:index+HOP], index):
                if index > FS*.8:
                    output.setdefault(key, []).append((audio, info))
        self.assertEqual(len(output), 2)
        for rows in output.values():
            angle = rows[-1][1]['direction_deg']
            target = min(range(2), key=lambda j: angle_distance(angle, [0, 90][j]))
            self.assertLess(angle_distance(angle, [0, 90][target]), 10)
            audio = np.concatenate([row[0] for row in rows])
            start = rows[0][1]['sample']
            basis = np.column_stack([r[start:start+len(audio)] for r in references])
            weights = np.linalg.lstsq(basis, audio, rcond=None)[0]
            # Both center reference signals have equal expected power. Each
            # beam must correlate more strongly with its own source.
            preference = abs(weights[target]/weights[1-target])
            self.assertGreater(20*np.log10(preference), 15)

    def test_fixed_two_directions_preserve_quiet_source_and_aligned_files(self):
        # The quieter talker is 12 dB below the other. Separate files must
        # contain simultaneous audio, including the quiet talker's later turn.
        first, refs_a = scene([0], seconds=1.5, seed=11)
        second, refs_b = scene([90], seconds=1.5, seed=29)
        quiet = .25
        split = len(first)//2//HOP*HOP
        first[split:] = 0
        refs_a[0][split:] = 0
        samples = first + quiet*second
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            session = Session(folder, dict(directions=[0, 90]))
            for index in range(0, len(samples), HOP):
                session.feed(index, samples[index:index+HOP])
            session.close()
            rows = [json.loads(line) for line in Path(folder, 'events.jsonl').read_text().splitlines()]
            sources = [row for row in rows if row['event']=='source']
            self.assertEqual(len(sources), 2)
            quiet_activity = [row['active'] for row in rows if row['event']=='audio'
                              and row['source_id']==2 and .3 < row['time_s'] < split/FS-.1]
            self.assertTrue(quiet_activity)
            self.assertGreater(np.mean(quiet_activity), .8)
            starts = [row['start_sample'] for row in sources]
            self.assertEqual(starts, [0, 0])
            lengths = []
            for target, source in enumerate(sources):
                with wave.open(str(Path(folder, source['file']))) as wav:
                    lengths.append(wav.getnframes())
                    audio = np.frombuffer(wav.readframes(wav.getnframes()), '<i2') / 32768.
                start, stop = HOP*10, split-HOP*2
                basis = np.column_stack([refs_a[0][start:stop], quiet*refs_b[0][start:stop]])
                weights = np.linalg.lstsq(basis, audio[start:stop], rcond=None)[0]
                target_power = np.mean((basis[:, target]*weights[target])**2)
                other_power = np.mean((basis[:, 1-target]*weights[1-target])**2)
                self.assertGreater(10*np.log10(target_power/max(other_power, 1e-12)), 12)
            self.assertEqual(lengths, [len(samples), len(samples)])

    def test_three_sources_and_expiry(self):
        samples, _ = scene([0, 120, 240], seconds=2)
        engine = SourceEngine()
        for index in range(0, len(samples), HOP):
            engine.process(samples[index:index+HOP], index)
        self.assertEqual(len(engine.tracks), 3)
        for angle in (0, 120, 240):
            self.assertLess(min(angle_distance(t['angle'], angle) for t in engine.tracks.values()), 15)
        for index in range(len(samples), len(samples)+engine.hold_samples+HOP*2, HOP):
            engine.process(np.zeros((HOP, 4)), index)
        self.assertEqual(engine.tracks, {})

    def test_recording_gap_and_output_timeline(self):
        samples, _ = scene([35], seconds=.3)
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            session = Session(folder, {})
            for index in range(0, len(samples), HOP):
                session.feed(index + (HOP if index >= HOP*10 else 0), samples[index:index+HOP])
            session.close()
            session.close()
            events = [json.loads(line) for line in Path(folder, 'events.jsonl').read_text().splitlines()]
            self.assertEqual(sum(e.get('samples', 0) for e in events if e['event']=='gap'), HOP)
            with wave.open(str(Path(folder, 'microphones.wav'))) as raw:
                self.assertEqual(raw.getnframes(), len(samples)+HOP)
                self.assertEqual(raw.getnchannels(), 4)
            for source in (e for e in events if e['event']=='source'):
                audio = [e for e in events if e['event']=='audio' and e['source_id']==source['source_id']]
                self.assertTrue(all(b['sample']-a['sample']==HOP for a,b in zip(audio,audio[1:])))
                with wave.open(str(Path(folder, source['file']))) as wav:
                    self.assertEqual(wav.getnframes(), len(audio)*HOP)
                    self.assertEqual(audio[-1]['sample']+HOP, len(samples)+HOP)


class ProtocolTests(unittest.TestCase):
    def test_fragmentation_wrap_and_missing_frames(self):
        data = b'noise' + packet(65535) + packet(0, HOP) + packet(2, HOP*3)
        parser = StreamParser()
        frames = []
        for i in range(0, len(data), 13):
            frames.extend(parser.feed(data[i:i+13]))
        self.assertEqual([seq for _,seq,_ in frames], [65535,0,2])
        self.assertEqual(parser.drops, 1)

    def test_bad_checksum_resynchronizes(self):
        bad = bytearray(packet(1))
        bad[50] ^= 1
        frames = StreamParser().feed(bytes(bad)+packet(2))
        self.assertEqual([seq for _,seq,_ in frames], [2])


if __name__ == '__main__':
    unittest.main()
