import base64
import gzip
import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch
import urllib.request
import wave
import numpy as np
from audio_spectrum import analyze,read_window,audio_path,ROOT,AudioHTTPServer,Handler,AnalysisCache,monitor_sessions


class SpectrumTests(unittest.TestCase):
    def test_only_one_viewer_can_bind_a_port(self):
        with AudioHTTPServer(('127.0.0.1',0),Handler) as first:
            with self.assertRaises(OSError):AudioHTTPServer(first.server_address,Handler)

    def test_known_tone_frequency_amplitude_and_colour_data(self):
        fs=48000;t=np.arange(fs)/fs;x=.25*np.sin(2*np.pi*3000*t)
        result=analyze(x,fs);s=result['spectrum'];peak=int(np.argmax(s['dbfs']))
        self.assertEqual(s['hz'][peak],3000.)
        self.assertAlmostEqual(s['dbfs'][peak],20*np.log10(.25),delta=.05)
        h=result['spectrogram'];pixels=np.frombuffer(base64.b64decode(h['data']),'uint8').reshape(h['width'],h['height'])
        self.assertEqual(np.argmax(pixels.mean(axis=0)),128)
        silent=analyze(np.zeros(fs),fs)
        self.assertFalse(any(base64.b64decode(silent['spectrogram']['data'])))
        self.assertAlmostEqual(analyze(np.full(fs,.125),fs)['rms_dbfs'],20*np.log10(.125),places=6)

    def test_channel_selection_and_absolute_event_time(self):
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory)/'audio.wav';fs=48000;t=np.arange(fs)/fs
            raw=np.column_stack([.1*np.sin(2*np.pi*1000*t),.2*np.sin(2*np.pi*3000*t)])
            with wave.open(str(p),'wb') as w:
                w.setnchannels(2);w.setsampwidth(2);w.setframerate(fs);w.writeframes(np.round(raw*32768).astype('<i2').tobytes())
            p.with_suffix('.json').write_text('{"start_sample": 480000, "sample_rate": 48000}')
            x,meta=read_window(p,1,10.2,.3)
            self.assertAlmostEqual(meta['start_s'],10.2);self.assertEqual(len(x),14400)
            np.testing.assert_allclose(x,raw[9600:24000,1],atol=1/32768)
            with self.assertRaises(ValueError):read_window(p,2,10,.3)
            with self.assertRaises(ValueError):read_window(p,0,0,1)

    def test_archive_prefers_full_raw_over_recent_cache(self):
        import audio_spectrum
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);folder=root/'recordings/managed/20261211_test'
            (folder/'raw_context').mkdir(parents=True)
            for path,frames in [(folder/'microphones.wav',96000),(folder/'raw_context/recent.wav',48000)]:
                with wave.open(str(path),'wb') as handle:
                    handle.setnchannels(4);handle.setsampwidth(2);handle.setframerate(48000)
                    handle.writeframes(bytes(frames*8))
            with patch.object(audio_spectrum,'ROOT',root),patch.object(audio_spectrum,'DATA_ROOTS',[root/'recordings']):
                entries=audio_spectrum.catalog()[0]['files']
            raw=[entry for entry in entries if entry['role']=='raw']
            self.assertEqual(len(raw),1)
            self.assertTrue(raw[0]['id'].endswith('/microphones.wav'))
            self.assertTrue(raw[0]['full_track'])

    def test_paths_cannot_escape_recordings(self):
        for name in ('wifi_config.local.json','../outside.wav','tools/audio_monitor.html'):
            with self.assertRaises((ValueError,FileNotFoundError)):audio_path(name)

    def test_cache_keeps_playback_equal_to_plot_when_preview_changes(self):
        import audio_spectrum
        with tempfile.TemporaryDirectory() as directory,patch.object(audio_spectrum,'ROOT',Path(directory)):
            p=Path(directory)/'audio.wav'
            def write(value):
                with wave.open(str(p),'wb') as w:
                    w.setnchannels(1);w.setsampwidth(2);w.setframerate(48000)
                    w.writeframes(np.full(4800,value,dtype='<i2').tobytes())
            cache=AnalysisCache(max_entries=2);write(1024)
            with patch.object(audio_spectrum,'analyze',wraps=analyze) as calculate:
                first,hit=cache.analysis(p,0,0,.1,1024,4000);self.assertFalse(hit)
                repeated,hit=cache.analysis(p,0,0,.1,1024,4000);self.assertTrue(hit)
                self.assertIs(first,repeated);self.assertEqual(calculate.call_count,1)
            original=json.loads(first['payload']);write(2048)
            second,hit=cache.analysis(p,0,0,.1,1024,4000);self.assertFalse(hit)
            self.assertNotEqual(original['snapshot'],json.loads(second['payload'])['snapshot'])
            with wave.open(io.BytesIO(cache.audio(original['snapshot']))) as w:
                self.assertTrue(np.all(np.frombuffer(w.readframes(w.getnframes()),'<i2')==1024))
            cache.analysis(p,0,0,.1,2048,4000)
            self.assertIsNone(cache.audio(json.loads(second['payload'])['snapshot']))
            self.assertLessEqual(cache.size,cache.max_bytes);self.assertLessEqual(len(cache.entries),2)
            self.assertEqual(gzip.decompress(first['compressed']),first['payload'])

    def test_old_or_closed_monitor_is_never_marked_live(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);folder=root/'recordings/managed/20261129_test/.monitor';folder.mkdir(parents=True)
            status=folder/'status.json'
            for age,state,expected in [(0,'monitoring',True),(6,'monitoring',False),(0,'closed',False)]:
                status.write_text(json.dumps(dict(state=state,updated_at=100-age,files={})))
                groups=monitor_sessions(root=root,now=100)
                self.assertEqual(len(groups),1);self.assertEqual(groups[0]['status']['live'],expected)
                self.assertEqual(groups[0]['files'],[])

    def test_preview_timestamp_mismatch_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            folder=Path(directory)/'.monitor';folder.mkdir();p=folder/'raw_preview.wav'
            with wave.open(str(p),'wb') as w:
                w.setnchannels(1);w.setsampwidth(2);w.setframerate(48000);w.writeframes(bytes(9600))
            (folder/'status.json').write_text(json.dumps(dict(files={p.name:dict(start_sample=0,file_mtime_ns=0)})))
            with self.assertRaisesRegex(ValueError,'更新'):read_window(p,0,0,.1)

    def test_http_analysis_gzip_and_immutable_snapshot(self):
        import audio_spectrum
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);folder=root/'recordings';folder.mkdir();p=folder/'signal.wav'
            with wave.open(str(p),'wb') as w:
                w.setnchannels(1);w.setsampwidth(2);w.setframerate(48000);w.writeframes(np.full(4800,4096,dtype='<i2').tobytes())
            with patch.object(audio_spectrum,'ROOT',root),patch.object(audio_spectrum,'DATA_ROOTS',[folder]),patch.object(audio_spectrum,'ANALYSIS_CACHE',AnalysisCache()):
                server=AudioHTTPServer(('127.0.0.1',0),Handler);thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
                base='http://127.0.0.1:%d'%server.server_address[1]
                try:
                    url=base+'/api/analysis?id=recordings/signal.wav&span=.1&fft=1024&max_hz=4000'
                    with urllib.request.urlopen(urllib.request.Request(url,headers={'Accept-Encoding':'gzip'})) as response:
                        self.assertEqual(response.headers['Content-Encoding'],'gzip');data=json.loads(gzip.decompress(response.read()))
                    with urllib.request.urlopen(url) as response:self.assertEqual(response.headers['X-Audio-Cache'],'hit')
                    with urllib.request.urlopen(base+'/api/audio?snapshot='+data['snapshot']) as response:
                        with wave.open(io.BytesIO(response.read())) as w:self.assertEqual(w.getnframes(),4800)
                    with urllib.request.urlopen(base+'/api/live') as response:self.assertIsNone(json.load(response)['current_id'])
                finally:server.shutdown();server.server_close();thread.join()


if __name__=='__main__':unittest.main()
