"""Target preservation, opposite-direction nulls, timing and raw history."""
import contextlib
import io
import tempfile
from pathlib import Path
import unittest
import wave

import numpy as np

from robust_directional import DirectionalConfig,RobustDirectionalFilter,constrained_weights
from record_sources import SourceEngine,Session,FS,HOP,POSITIONS
from event_recording import render_preroll
from test_sources import scene


class DirectionalTests(unittest.TestCase):
    def test_target_unity_gain_and_other_direction_null(self):
        freq=np.fft.rfftfreq(1024,1/FS)
        rng=np.random.default_rng(3)
        B=rng.normal(size=(len(freq),4,4))+1j*rng.normal(size=(len(freq),4,4))
        R=B@B.conj().transpose(0,2,1)
        angles=[20,120]
        W=constrained_weights(R,freq,POSITIONS,angles)
        rad=np.deg2rad(angles)
        A=np.exp(2j*np.pi*freq[:,None,None]*(POSITIONS@np.stack((np.cos(rad),np.sin(rad))))[None,:,:]/343)
        response=np.einsum('fmk,fmj->fkj',W.conj(),A)
        np.testing.assert_allclose(response[:,0,0],1,atol=1e-7)
        np.testing.assert_allclose(response[:,1,1],1,atol=1e-7)
        band=(freq>=400)&(freq<=4000)
        self.assertLess(float(np.max(abs(response[band,0,1]))),.002)
        self.assertLess(float(np.max(abs(response[band,1,0]))),.002)
        self.assertLessEqual(float(np.max(np.linalg.norm(W,axis=1))),8+1e-8)

    def test_low_frequency_gain_limit_does_not_mute_target(self):
        freq=np.array([0,.1,10,50,100,200])
        R=np.broadcast_to(np.eye(4),(len(freq),4,4))
        W=constrained_weights(R,freq,POSITIONS,[0,180],max_norm=2)
        A=np.exp(2j*np.pi*freq[:,None]*POSITIONS[:,0][None,:]/343)
        np.testing.assert_allclose(np.sum(W[:,:,0].conj()*A,axis=1),1,atol=1e-5)
        self.assertLessEqual(float(np.max(np.linalg.norm(W,axis=1))),2+1e-5)

    def test_angles_can_change_without_fixed_calibration(self):
        config=DirectionalConfig(mode='constrained')
        spatial=RobustDirectionalFilter(POSITIONS,config)
        rng=np.random.default_rng(1)
        for index,angles in enumerate(([0,90],[15,105],[30,120],[45,135])):
            X=spatial.transform(rng.normal(0,.05,(HOP,4)),index*HOP)
            W,_=spatial.weights(X,[1,2],angles)
            self.assertTrue(np.all(np.isfinite(W)))
            if index: self.assertGreater(float(np.linalg.norm(W-last)),.01)
            last=W.copy()
        spatial.close()

    def test_silence_creates_no_sources(self):
        engine=SourceEngine(directional_config=dict(mode='constrained'))
        try:
            for index in range(0,FS//2,HOP):
                self.assertEqual(engine.process(np.zeros((HOP,4)),index),[])
        finally:engine.close()

    def test_two_clean_plane_waves_preserve_target_and_suppress_other(self):
        raw,refs=scene([0,90],seconds=1.4)
        engine=SourceEngine(directions=[0,90],directional_config=dict(mode='constrained'))
        output={1:[],2:[]};positions=[]
        try:
            for index in range(0,len(raw),HOP):
                for key,audio,info in engine.process(raw[index:index+HOP],index):
                    if info['sample']>FS*.4:output[key].append((info['sample'],audio.copy()))
            for key,rows in output.items():
                y=np.concatenate([r[1] for r in rows]);start=rows[0][0]
                basis=np.column_stack([r[start:start+len(y)] for r in refs])
                coefficients=np.linalg.lstsq(basis,y,rcond=None)[0]
                target=key-1
                ratio=20*np.log10(abs(coefficients[target]/coefficients[1-target]))
                self.assertGreater(ratio,20)
                self.assertGreater(abs(coefficients[target]),.7)
                self.assertLess(abs(coefficients[target]),1.3)
        finally:engine.close()

    def test_session_flushes_all_delayed_samples_in_two_files(self):
        raw,_=scene([0,90],seconds=.6)
        with tempfile.TemporaryDirectory() as folder,contextlib.redirect_stdout(io.StringIO()):
            session=Session(folder,dict(directions=[0,90],directional_config=dict(mode='constrained')))
            try:
                for index in range(0,len(raw),HOP):session.feed(index,raw[index:index+HOP])
            finally:session.close('boot_stop')
            for key in (1,2):
                with wave.open(str(Path(folder)/('source_%03d.wav'%key))) as f:
                    self.assertEqual(f.getnframes(),len(raw))
                    self.assertEqual(f.getframerate(),FS)

    def test_retrospective_long_window_matches_native_sample_clock(self):
        rng=np.random.default_rng(6)
        raw=rng.normal(0,.04,(24,HOP,4))
        spatial=RobustDirectionalFilter(POSITIONS)
        weights=np.zeros((513,4),complex);weights[:,0]=1
        snapshot=dict(raw=raw,raw_start=0,start=HOP*5,end=HOP*17,weights=weights,
                      window=spatial.window,synthesis=spatial.synthesis,gain=np.ones(513))
        actual=np.frombuffer(render_preroll(snapshot),'<i2')
        expected=np.round(raw.reshape(-1,4)[HOP*5:HOP*17,0]*32768).astype('<i2')
        self.assertLessEqual(int(np.max(abs(actual.astype(int)-expected))),1)

    def test_invalid_config_rejected(self):
        for changes in (dict(mode='unapproved'),dict(loading=0),dict(flat_target='yes'),
                        dict(max_weight_norm=100),dict(fft_size=4096),dict(wiener_enabled='no')):
            with self.assertRaises(ValueError):DirectionalConfig(**changes)

    def test_pure_directional_mode_preserves_weak_targets_despite_noise_profile(self):
        raw,refs=scene([0,90],seconds=1.4)
        raw*=.1;refs=[r*.1 for r in refs]
        engine=SourceEngine(directions=[0,90],directional_config=dict(mode='geometric',wiener_enabled=False))
        # A stale or signal-contaminated noise estimate must not attenuate the
        # requested direction-only output or change its activity evidence.
        engine.noise[:]=1e6
        output={1:[],2:[]}
        try:
            for index in range(0,len(raw),HOP):
                for key,audio,info in engine.process(raw[index:index+HOP],index):
                    if info['sample']>FS*.4:output[key].append((info['sample'],audio.copy(),info))
            for key,rows in output.items():
                y=np.concatenate([r[1] for r in rows]);start=rows[0][0]
                coefficients=np.linalg.lstsq(np.column_stack([r[start:start+len(y)] for r in refs]),y,rcond=None)[0]
                self.assertGreater(abs(coefficients[key-1]),.8)
                self.assertGreater(20*np.log10(abs(coefficients[key-1]/coefficients[2-key])),15)
                self.assertGreater(np.mean([r[2]['active'] for r in rows]),.9)
                self.assertEqual(rows[-1][2]['enhancement_method'],'regularized_spatial_beamformer')
                self.assertFalse(rows[-1][2]['wiener_enabled'])
        finally:engine.close()

    def test_pure_directional_mode_does_not_keep_silent_second_source_active(self):
        both,_=scene([0,90],seconds=.6)
        first,_=scene([0],seconds=1.2)
        raw=np.concatenate((both,first))*.1
        engine=SourceEngine(directions=[0,90],directional_config=dict(mode='geometric',wiener_enabled=False))
        final=None
        try:
            for index in range(0,len(raw),HOP):
                outputs=engine.process(raw[index:index+HOP],index)
                if outputs:final={key:info for key,_,info in outputs}
            self.assertTrue(final[1]['active'])
            self.assertFalse(final[2]['active'])
            self.assertFalse(final[2]['sound_evidence'])
        finally:engine.close()


if __name__=='__main__':unittest.main()
