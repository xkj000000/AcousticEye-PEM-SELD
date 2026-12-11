"""Compare the bounded adapter with the released unchunked WPE algorithm."""
import importlib.util
import unittest
import numpy as np
from wpe_backend import WpeConfig,fit,apply
from ssspy_backend import analysis,synthesis


class ConfigTests(unittest.TestCase):
    def test_invalid_prediction_parameters(self):
        for kw in (dict(taps=0),dict(delay=0),dict(iterations=11),dict(frequency_chunk=0),dict(taps=2.5)):
            with self.assertRaises(ValueError):WpeConfig(**kw)


@unittest.skipUnless(importlib.util.find_spec('nara_wpe'),'optional nara_wpe environment')
class UpstreamTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from threadpoolctl import threadpool_limits
        cls.pool=threadpool_limits(limits=1)

    @classmethod
    def tearDownClass(cls):cls.pool.restore_original_limits()

    def test_chunking_and_saved_predictor_match_upstream(self):
        from nara_wpe.wpe import wpe
        rng=np.random.default_rng(81);x=rng.normal(0,.01,(16017,4))
        x[1100:]+=.55*x[:-1100]
        cfg=WpeConfig(taps=3,delay=2,iterations=2,frequency_chunk=19)
        y,G,info=fit(x,1024,256,cfg)
        X,win=analysis(x,1024,256)
        expected=synthesis(wpe(X.transpose(1,2,0),taps=3,delay=2,iterations=2).transpose(2,0,1),win,len(x),256)
        np.testing.assert_allclose(y,expected,atol=1e-11)
        np.testing.assert_allclose(apply(x,G,1024,256,cfg),expected,atol=1e-11)
        self.assertEqual(len(y),len(x));self.assertFalse(info['warm_started'])

    def test_silence_and_warm_updates_do_not_invent_audio(self):
        x=np.zeros((8192,4));cfg=WpeConfig(taps=3,iterations=1)
        y,G,_=fit(x,1024,256,cfg);self.assertFalse(np.any(y));self.assertFalse(np.any(G))
        y,G,info=fit(x,1024,256,cfg,previous=G);self.assertFalse(np.any(y));self.assertTrue(info['warm_started'])
        for bad in (np.zeros((8192,3)),np.full((8192,4),np.nan)):
            with self.assertRaises(ValueError):fit(bad,1024,256,cfg)
        with self.assertRaises(ValueError):apply(x,np.zeros((10,3,4)),1024,256,cfg)


if __name__=='__main__':unittest.main()
