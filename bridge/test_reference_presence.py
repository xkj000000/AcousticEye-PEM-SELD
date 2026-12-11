"""A detected fault stays visible while its direction is being confirmed."""
import time
import unittest
import numpy as np
from monitor import Detector


class Reference:
    def __init__(self, located=False, present=False):
        self.located=located
        self.present=present
        self.last_diagnostic=None
    def locate(self,audio):
        self.last_diagnostic=dict(best_reference_match=.7 if self.present else .1,
            matched_candidates=1 if self.present else 0,direction_age_seconds=.15)
        return (325,.7) if self.located else None


class ReferencePresenceTests(unittest.TestCase):
    def detector(self,reference):
        detector=Detector.__new__(Detector)
        detector.reference=reference
        detector.model_name='bearing-reference-test'
        detector.joint_trackers={}
        return detector

    def verdict(self,detector,data,index=0):
        return detector.reference_verdict(data,dict(session_id='test',end_sample=96000+index*9600),time.perf_counter())

    def test_fault_without_direction_is_not_normal(self):
        data=np.random.default_rng(4).normal(0,.01,(96000,4))
        result=self.verdict(self.detector(Reference(present=True)),data)
        self.assertTrue(result['is_fault'])
        self.assertEqual(result['details']['scene']['state'],'fault')
        self.assertEqual(result['details']['joint_events'],[])

    def test_valid_absence_is_normal_with_reference_scope(self):
        data=np.random.default_rng(4).normal(0,.01,(96000,4))
        result=self.verdict(self.detector(Reference()),data)
        self.assertFalse(result['is_fault'])
        self.assertEqual(result['details']['scene'],dict(state='normal',scope='bearing_reference',label='normal',reason=None))

    def test_partial_microphone_match_is_not_promoted_to_normal(self):
        reference=Reference()
        def partial(audio):
            reference.last_diagnostic=dict(best_reference_match=.45,matched_candidates=0)
            return None
        reference.locate=partial
        data=np.random.default_rng(4).normal(0,.01,(96000,4))
        result=self.verdict(self.detector(reference),data)
        self.assertEqual(result['details']['scene']['state'],'uncertain')
        self.assertFalse(result['is_fault'])

    def test_constant_or_clipped_capture_is_uncertain_and_cannot_light(self):
        for data in [np.zeros((96000,4)),np.ones((96000,4)),np.tile([1.,-1.],48000).reshape(-1,1).repeat(4,axis=1)]:
            result=self.verdict(self.detector(Reference(located=True,present=True)),data)
            self.assertEqual(result['details']['scene']['state'],'uncertain')
            self.assertFalse(result['details']['joint_events'])

    def test_presence_is_reported_before_direction_confirmation(self):
        detector=self.detector(Reference(located=True,present=True))
        data=np.random.default_rng(4).normal(0,.01,(96000,4))
        for index in range(3):
            result=self.verdict(detector,data,index)
            self.assertTrue(result['is_fault'])
            self.assertEqual(result['details']['scene']['state'],'fault')
            self.assertEqual(result['details']['joint_events'][0]['verified'],index==2)


if __name__=='__main__':
    unittest.main()
