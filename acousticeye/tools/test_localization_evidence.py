import tempfile
import unittest
import numpy as np
from localization_evidence import TrackHistory,gcc_diagnostic,FS,POSITIONS


def output(key,sample,angle,probability=.9,gap=False):
    return key,np.zeros(512),dict(sample=sample,direction_deg=angle,spatial_score=probability,
        source_activity_probability=probability,direction_status='tracked' if probability>=.5 else 'predicted',
        native_source_id=key,data_gap=gap)


class CaptureClockTests(unittest.TestCase):
    def test_history_uses_capture_time_not_latest_or_future_direction(self):
        h=TrackHistory();h.add([output(10,1000,20),output(20,1000,200)])
        h.add([output(10,1512,25),output(20,1512,205)])
        a=h.associate(1256,[(22,.9),(198,.9)])
        self.assertEqual([r['direction_deg'] for r in a],[20,200])
        self.assertEqual([r['native_source_id'] for r in a],[10,20])
        self.assertEqual(h.associate(999,[(20,.9),(200,.9)]),[None,None])
        self.assertEqual(h.associate(2024,[(20,.9),(200,.9)]),[None,None])

    def test_unique_assignment_and_no_predicted_gap_or_weak_confirmation(self):
        h=TrackHistory();h.add([output(10,0,30)])
        match=h.associate(0,[(0,.9),(90,.9)])
        self.assertEqual(sum(m is not None for m in match),1)
        self.assertEqual(h.associate(0,[(0,.9),(60,.9)]),[None,None])
        self.assertEqual(h.associate(0,[(20,.9),(30,.9)]),[None,None])
        h.add([output(10,512,30,.4),output(20,512,200,gap=True)])
        self.assertEqual(h.associate(512,[(30,.9),(200,.9)]),[None,None])
        self.assertEqual(h.associate(0,[(30,.1),(200,.9)]),[None,None])

    def test_retention_is_bounded_and_expired_frames_are_not_reused(self):
        h=TrackHistory(seconds=1)
        for sample in range(0,FS*20,512):h.add([output(1,sample,45)])
        self.assertFalse(h.at(0));self.assertTrue(h.at(sample))
        self.assertLess(len(h.samples)-h.head,100)

    def test_kalman_prediction_expires_without_new_measurement(self):
        h=TrackHistory();h.add([output(10,0,20)])
        row=output(10,512,22,.4);row[2].update(active=True,smoothed_activity_probability=.8)
        h.add([row]);match=h.associate(512,[(20,.9),(200,.9)])
        self.assertIsNotNone(match[0]);self.assertEqual(match[0]['direction_status'],'predicted')
        row=output(10,FS//4,24,.4);row[2].update(active=True,smoothed_activity_probability=.8)
        h.add([row]);self.assertEqual(h.associate(FS//4,[(20,.9),(200,.9)]),[None,None])

    def test_filter_priors_require_stable_recent_directions_and_current_activity(self):
        stable=TrackHistory();moving=TrackHistory();retired=TrackHistory()
        for sample in range(0,FS*4,512):
            stable.add([output(1,sample,15),output(2,sample,120)])
            moving.add([output(1,sample,sample/FS*7.5),output(2,sample,120)])
            retired.add([output(1,sample,15)]+([output(2,sample,120)] if sample<FS*2 else []))
        angles,audit=stable.priors(0,FS*4,[(15,.9),(120,.9)])
        self.assertEqual(angles,[15,120]);self.assertTrue(audit['eligible'])
        for h in (moving,retired):
            angles,audit=h.priors(0,FS*4,[(15,.9),(120,.9)])
            self.assertIsNone(angles);self.assertFalse(audit['eligible'])
        angles,audit=retired.priors(0,FS*4,[(15,.9),(120,.9)],allow_partial=True)
        self.assertEqual(angles,[15,None]);self.assertTrue(audit['eligible']);self.assertFalse(audit['all_directions_eligible'])


class GccTests(unittest.TestCase):
    def test_known_fractional_tdoa_sign_and_physical_bounds(self):
        rng=np.random.default_rng(80);n=4096
        signal=rng.normal(0,.03,n);f=np.fft.rfftfreq(n)
        delayed=np.fft.irfft(np.fft.rfft(signal)*np.exp(-2j*np.pi*f*3.25),n=n)
        raw=np.column_stack((signal,delayed,signal,signal))
        row=gcc_diagnostic(raw,FS*3)
        pair=next(p for p in row['pairs'] if p['channel_indices']==[1,0])
        self.assertAlmostEqual(pair['measured_peak_tdoa_samples'],3.25,delta=.25)
        self.assertEqual(row['start_sample'],FS*3);self.assertEqual(len(row['pairs']),6)
        for p in row['pairs']:
            self.assertTrue(all(abs(c['tdoa_samples'])<=p['maximum_physical_delay_samples'] for c in p['candidates']))

    def test_plane_wave_prediction_agrees_with_measured_gcc(self):
        n=4096;rng=np.random.default_rng(21);signal=rng.normal(0,.03,n)
        f=np.fft.rfftfreq(n,1/FS);angle=37.;u=np.array([np.cos(np.deg2rad(angle)),np.sin(np.deg2rad(angle))])
        tau=-POSITIONS@u/343
        x=np.fft.irfft(np.fft.rfft(signal)[:,None]*np.exp(-2j*np.pi*f[:,None]*tau),n=n,axis=0)
        row=gcc_diagnostic(x,0,[output(1,0,angle)[2]])
        for p in row['pairs']:
            predicted=p['predictions_from_srp'][0]['predicted_tdoa_samples']
            self.assertAlmostEqual(p['measured_peak_tdoa_samples'],predicted,delta=.25)

    def test_silence_has_no_tdoa_and_no_fabricated_source(self):
        row=gcc_diagnostic(np.zeros((4096,4)),0)
        self.assertTrue(all(not p['valid'] and p['measured_peak_tdoa_samples'] is None for p in row['pairs']))


if __name__=='__main__':unittest.main()
