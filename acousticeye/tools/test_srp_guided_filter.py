"""Known spatial transfer checks; never uses a recording device."""
import unittest
import numpy as np
from srp_guided_filter import GuidanceConfig,constrain,align_frequencies
from ssspy_backend import steering,POSITIONS,FS


class SpatialGuidanceTests(unittest.TestCase):
    def setUp(self):
        self.freq=np.fft.rfftfreq(2048,1/FS)
        self.A=steering(self.freq,POSITIONS,np.array([0.,120.]))
        self.F=np.linalg.pinv(self.A,rcond=1e-7)

    def test_actual_constraints_change_filters_and_preserve_estimated_sources(self):
        x=np.random.default_rng(92).normal(0,.02,(12288,4))
        result,info=constrain(x,x,self.F,[8,128])
        self.assertTrue(info['applied'])
        self.assertGreater(np.max(abs(result-self.F)),1e-6)
        measured=np.linalg.pinv(self.F,rcond=1e-7)
        np.testing.assert_allclose((result-self.F)@measured,0,atol=1e-5)
        self.assertTrue(np.isfinite(result).all())

    def test_close_directions_and_silence_fall_back_without_new_audio(self):
        x=np.zeros((8192,4))
        for angles in ([0,15],[0,120]):
            result,info=constrain(x,x,self.F,angles)
            self.assertFalse(info['applied']);np.testing.assert_array_equal(result,self.F)
        result,info=align_frequencies(x,x,self.F,[0,120])
        self.assertFalse(info['applied']);np.testing.assert_array_equal(result,self.F)
        for kwargs in (dict(loading=0),dict(max_change_power_ratio=2),dict(max_norm=float('nan'))):
            with self.assertRaises(ValueError):GuidanceConfig(**kwargs)

    def test_one_reliable_direction_only_constrains_its_interference_into_other_output(self):
        x=np.random.default_rng(95).normal(0,.02,(12288,4))
        result,info=constrain(x,x,self.F,[8,None])
        self.assertTrue(info['applied']);np.testing.assert_array_equal(result[:,0],self.F[:,0])
        self.assertGreater(np.max(abs(result[:,1]-self.F[:,1])),1e-6)
        self.assertEqual(info['sources'][0]['reason'],'missing_interferer_direction')
        np.testing.assert_allclose((result-self.F)@np.linalg.pinv(self.F,rcond=1e-7),0,atol=1e-5)

    def test_direction_guided_alignment_repairs_known_frequency_permutation(self):
        rng=np.random.default_rng(82);n=FS*3;f=np.fft.rfftfreq(n,1/FS)
        S=np.fft.rfft(rng.normal(0,.02,(n,2)),axis=0)
        spatial=steering(f,POSITIONS,np.array([0.,120.]))
        x=np.fft.irfft(np.einsum('fmk,fk->fm',spatial,S),n=n,axis=0)
        corrupted=self.F.copy();wrong=(self.freq>=800)&(self.freq<=1400);corrupted[wrong]=corrupted[wrong,::-1]
        restored,info=align_frequencies(x,x,corrupted,[0,120])
        self.assertTrue(info['applied']);self.assertGreaterEqual(info['reassigned_bins'],int(wrong.sum()*.9))
        self.assertLess(np.linalg.norm(restored-self.F),.15*np.linalg.norm(corrupted-self.F))
        # Routing between outputs must not discard either component.
        np.testing.assert_allclose(restored.sum(axis=1),corrupted.sum(axis=1),atol=1e-12)
        clean,info=align_frequencies(x,x,self.F,[0,120])
        self.assertFalse(info['applied']);np.testing.assert_array_equal(clean,self.F)


if __name__=='__main__':unittest.main()
