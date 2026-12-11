"""Optional upstream integration tests; run with .venv-separation Python."""
import importlib.util
import unittest

import numpy as np

from ssspy_backend import SsspyConfig,analysis,synthesis,separate_block,POSITIONS,FS


@unittest.skipUnless(importlib.util.find_spec('ssspy'),'optional ssspy environment required')
class SsspyIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from threadpoolctl import threadpool_limits
        cls.pool=threadpool_limits(limits=1)

    @classmethod
    def tearDownClass(cls):
        cls.pool.restore_original_limits()

    def test_analysis_synthesis_preserves_sample_clock(self):
        raw=np.random.default_rng(4).normal(0,.02,(12345,4))
        X,window=analysis(raw,2048,512)
        np.testing.assert_allclose(synthesis(X,window,len(raw),512),raw,atol=1e-12)

    def test_silence_and_absent_directions_do_not_create_audio(self):
        y,info=separate_block(np.zeros((FS,4)),[0,90])
        self.assertEqual(y.shape,(FS,2))
        self.assertFalse(np.any(y))
        y,info=separate_block(np.ones((FS,4))*.01,[])
        self.assertEqual(y.shape,(FS,0))

    def test_direction_guidance_retains_targets_in_requested_order(self):
        from test_sources import scene
        raw,refs=scene([0,90],seconds=1.5)
        freq=np.fft.rfftfreq(len(raw),1/FS)
        # MVDR returns the actual right-microphone source image; the legacy test
        # fixture returns signals at the array centre. Account for that delay.
        references=np.column_stack([
            np.fft.irfft(np.fft.rfft(ref)*np.exp(2j*np.pi*freq*(POSITIONS[0]@np.array([
                np.cos(np.deg2rad(angle)),np.sin(np.deg2rad(angle))]))/343),n=len(raw))
            for ref,angle in zip(refs,[0,90])])
        for angles,targets in (([0,90],[0,1]),([90,0],[1,0])):
            y,info=separate_block(raw,angles)
            self.assertEqual(y.shape,(len(raw),2))
            coefficients=np.linalg.lstsq(references[24000:],y[24000:],rcond=None)[0]
            for column,target in enumerate(targets):
                self.assertGreater(abs(coefficients[target,column]),.7)
                self.assertLess(abs(coefficients[target,column]),1.3)
                ratio=20*np.log10(abs(coefficients[target,column]/coefficients[1-target,column]))
                self.assertGreater(ratio,18)
            self.assertLessEqual(info['max_weight_norm'],8.000001)

    def test_movement_within_block_preserves_two_targets(self):
        rng=np.random.default_rng(3);length=FS*2;index=np.arange(length)
        freq=np.fft.rfftfreq(length,1/FS)
        raw=np.zeros((length,4));refs=[]
        for center in (15,105):
            spectrum=np.fft.rfft(rng.normal(size=length))
            spectrum[(freq<500)|(freq>4500)]=0
            signal=np.fft.irfft(spectrum);signal*=.04/np.std(signal)
            angles=np.deg2rad(center+np.linspace(-10,10,length))
            shift=(POSITIONS@np.array([np.cos(angles),np.sin(angles)]))/343*FS
            image=np.array([np.interp(index+delay,index,signal) for delay in shift]).T
            raw+=image;refs.append(image[:,0])
        y,info=separate_block(raw,[15,105])
        coefficients=np.linalg.lstsq(np.column_stack(refs)[24000:],y[24000:],rcond=None)[0]
        for target in (0,1):
            self.assertGreater(abs(coefficients[target,target]),.7)
            self.assertGreater(20*np.log10(abs(coefficients[target,target]/coefficients[1-target,target])),12)

    def test_upstream_learning_on_modulated_reverberant_sources(self):
        rng=np.random.default_rng(4);length=FS*2;freq=np.fft.rfftfreq(length,1/FS)
        images=[]
        for source,angle in enumerate((180,324)):
            spec=np.fft.rfft(rng.normal(size=length));spec[(freq<250)|(freq>6500)]=0
            spec*=.2+np.exp(-((freq-(900+source*1700))/1000)**2)
            signal=np.fft.irfft(spec)*(.2+.8*np.sin(np.pi*np.arange(length)/FS*(2+source*.3))**2)
            signal*=.05/np.std(signal);spec=np.fft.rfft(signal)
            direction=np.array([np.cos(np.deg2rad(angle)),np.sin(np.deg2rad(angle))])
            transfer=np.exp(2j*np.pi*freq[:,None]*(POSITIONS@direction)[None,:]/343)
            for offset,gain,other in ((.009,.6,angle+70),(.021,.35,angle-100)):
                d=np.array([np.cos(np.deg2rad(other)),np.sin(np.deg2rad(other))])
                transfer+=gain*np.exp(-2j*np.pi*freq[:,None]*(offset-POSITIONS@d/343)[None,:])
            images.append(np.fft.irfft(spec[:,None]*transfer,n=length,axis=0)*np.array([1,.83,1.12,.91]))
        raw=sum(images)+rng.normal(0,.0001,(length,4))
        reference=np.column_stack([image[:,0] for image in images])
        y,info=separate_block(raw,[180,324],SsspyConfig(rtf_policy='learned'))
        coefficients=np.linalg.lstsq(reference[24000:],y[24000:],rcond=None)[0]
        self.assertEqual(info['applied_learned_rtf_fraction'],1)
        for target in (0,1):
            self.assertGreater(abs(coefficients[target,target]),.7)
            self.assertLess(abs(coefficients[target,target]),1.3)
            self.assertGreater(20*np.log10(abs(coefficients[target,target]/coefficients[1-target,target])),18)

    def test_invalid_input_rejected(self):
        for samples,angles in ((np.zeros((2048,3)),[0]),(np.zeros((2048,4)),[np.nan]),
                               (np.zeros((200,4)),[0]),(np.full((2048,4),np.nan),[0])):
            with self.assertRaises(ValueError):separate_block(samples,angles)
        with self.assertRaises(ValueError):SsspyConfig(iterations=0)


if __name__=='__main__':unittest.main()
