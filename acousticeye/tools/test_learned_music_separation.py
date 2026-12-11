"""Optional checks of actual upstream ILRMA, including source preservation."""
import importlib.util
import unittest
import numpy as np
from learned_music_separation import LearnedConfig,separate,apply_filters,FS


class LearnedConfigTests(unittest.TestCase):
    def test_invalid_window_and_iterations(self):
        for kwargs in (dict(fft_size=8192),dict(iterations=0),dict(bases=1),dict(iterations=2.5)):
            with self.assertRaises(ValueError):LearnedConfig(**kwargs)


@unittest.skipUnless(importlib.util.find_spec('ssspy'),'optional separation environment required')
class LearnedUpstreamTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from threadpoolctl import threadpool_limits
        cls.pool=threadpool_limits(limits=1)

    @classmethod
    def tearDownClass(cls):cls.pool.restore_original_limits()

    def test_silence_invalid_channels_and_rank_one(self):
        y,info=separate(np.zeros((FS,4)))
        self.assertEqual(y.shape,(FS,2));self.assertFalse(np.any(y))
        for x in (np.zeros((FS,3)),np.full((FS,4),np.nan),np.zeros((100,4))):
            with self.assertRaises(ValueError):separate(x)
        x=np.tile(np.random.default_rng(2).normal(0,.01,(FS,1)),(1,4))
        with self.assertRaisesRegex(ValueError,'second spatial'):separate(x)

    def test_learned_demixing_retains_two_known_sources(self):
        # Different resonant spectra, changing levels and arbitrary channel gains
        # give an independent check against splitting one signal into two bands.
        rng=np.random.default_rng(20);count=FS*4;t=np.arange(count)/FS
        freq=np.fft.rfftfreq(count,1/FS);refs=[]
        for j in range(2):
            F=np.fft.rfft(rng.normal(size=count));F[(freq<100)|(freq>6500)]=0
            F*=.1+np.exp(-((freq-(400+j*1100))/600)**2)
            x=np.fft.irfft(F)*(.1+.9*np.sin(np.pi*t*(1.7+j*.7))**4)
            if j==1:x[t>=3]=0
            refs.append(x*.02/np.std(x))
        refs=np.array(refs).T
        mixing=np.array([[1.,.6],[.35,1.],[.7,.4],[.4,.8]])
        raw=refs@mixing.T
        # This fixture has one spectral template per source, so a small source
        # model is appropriate. Short-window overparameterization is separately
        # documented and is a reason this backend is not a live default.
        config=LearnedConfig(bases=2,iterations=60)
        y,info,filters=separate(raw,config,return_filters=True)
        np.testing.assert_allclose(apply_filters(raw,filters,config),y,atol=1e-11)
        self.assertEqual(y.shape,(count,2));self.assertTrue(np.isfinite(y).all())
        a,b=FS//2,count-FS//2;truth=refs[a:b]*mixing[0];c=np.linalg.lstsq(truth,y[a:b],rcond=None)[0]
        assignment=np.argmax(abs(c),axis=0)
        self.assertEqual(set(assignment),{0,1})
        for slot,j in enumerate(assignment):
            target=truth[:,j]*c[j,slot]
            sdr=20*np.log10(np.std(target)/max(np.std(y[a:b,slot]-target),1e-12))
            self.assertGreater(abs(c[j,slot]),.7)
            self.assertGreater(sdr,14.)
        self.assertLess(info['reference_reconstruction_residual_db'],-40.)
        stopped_slot=int(np.where(assignment==1)[0][0]);continued_slot=1-stopped_slot
        quiet=y[round(3.3*FS):,stopped_slot]
        continuation=y[round(3.3*FS):,continued_slot]
        self.assertLess(20*np.log10(max(np.std(quiet),1e-12)/np.std(continuation)),-20.)


if __name__=='__main__':unittest.main()
