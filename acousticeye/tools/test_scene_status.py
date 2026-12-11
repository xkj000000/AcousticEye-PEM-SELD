"""Presence, position, and data availability must remain separate."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from fault_pipeline import FaultPipeline, PipelineConfig
from scene_status import detection_result, live_detection


class SceneStatusTests(unittest.TestCase):
    def setUp(self):
        self.request = dict(session_id='s', end_sample=96000, missing_samples=0)
        self.result = dict(is_fault=True, label='Bearing', model_details=dict(
            scene=dict(state='fault', scope='bearing_reference', label='Bearing'), joint_events=[]))

    def test_fault_presence_does_not_require_a_confirmed_direction(self):
        current = detection_result(self.result, self.request, 'joint_review_only', now=100)
        self.assertEqual(current['state'], 'fault')
        self.assertEqual(current['direction_state'], 'pending')
        self.assertFalse(current['directions'])

    def test_normal_preserves_reference_only_scope(self):
        self.result['model_details']['scene'].update(state='normal', label='normal')
        current = detection_result(self.result, self.request, now=100)
        self.assertEqual((current['state'], current['scope']), ('normal','bearing_reference'))

    def test_missing_audio_test_injection_and_stale_result_cannot_be_normal(self):
        self.result['model_details']['scene']['state'] = 'normal'
        for change, reason in [(dict(test_result=True), None), ({},'joint_result_stale')]:
            current = detection_result(dict(self.result, **change), self.request, reason, now=100)
            self.assertEqual(current['state'], 'uncertain')
        current = detection_result(self.result, dict(self.request, missing_samples=8), now=100)
        self.assertEqual(current['state'], 'uncertain')

    def test_expired_capture_and_processing_lag_do_not_show_normal(self):
        self.result['model_details']['scene']['state'] = 'normal'
        current = detection_result(self.result, self.request, now=100)
        status = dict(last_detection=current)
        for preview, now in [(dict(live=True),102), (dict(live=False),100),
                             (dict(live=True,received_sample=240000),100)]:
            self.assertEqual(live_detection(status, preview, now=now)['state'], 'unavailable')
        self.assertEqual(live_detection(status,dict(live=True,received_sample=97000),now=100.3)['state'],'normal')

    def test_closed_and_processing_failed_states_are_neutral(self):
        self.assertEqual(live_detection({},dict(state='closed'))['state'],'stopped')
        self.assertEqual(live_detection(dict(worker_error='failed'),{})['state'],'unavailable')
        self.assertEqual(live_detection({},dict(live=True))['state'],'waiting')

    def test_only_verified_fault_directions_are_published(self):
        events = [dict(angle=90,label='Bearing',is_fault=True,verified=False,location_valid=True),
                  dict(angle=180,label='Bearing',is_fault=True,verified=True,location_valid=True)]
        self.result['model_details']['joint_events'] = events
        current = detection_result(self.result,self.request,now=100)
        self.assertEqual([r['angle'] for r in current['directions']],[180])

    def test_each_fault_type_keeps_its_own_confirmed_direction(self):
        self.result['model_details']['joint_events']=[
            dict(label='Bearing',angle=90,is_fault=True,verified=True,location_valid=True,track_id=1),
            dict(label='Piston',angle=200,is_fault=True,verified=False,location_valid=True,track_id=2)]
        current=detection_result(self.result,self.request,now=100)
        self.assertEqual([(r['label'],r['angle']) for r in current['faults']],[('Bearing',90),('Piston',None)])

    def test_unknown_fault_is_reported_without_inventing_a_type(self):
        self.result['model_details']['scene']['label']='unknown_anomaly'
        current=detection_result(self.result,self.request,now=100)
        self.assertEqual(current['faults'][0]['label'],'unknown_anomaly')
        self.assertIsNone(current['faults'][0]['angle'])

    def test_normal_or_stale_detection_does_not_retain_fault_types(self):
        self.result['model_details']['scene']['state']='normal'
        current=detection_result(self.result,self.request,now=100)
        self.assertEqual(current['faults'],[])
        self.result['model_details']['scene']['state']='fault'
        current=detection_result(self.result,self.request,now=100)
        expired=live_detection(dict(last_detection=current),dict(live=True),now=103)
        self.assertEqual(expired['faults'],[])

    def test_pipeline_can_report_fault_without_lighting_unconfirmed_direction(self):
        with tempfile.TemporaryDirectory() as directory:
            pipeline = FaultPipeline(Path(directory)/'session',PipelineConfig(),start_worker=False,joint_sources=-1)
            try:
                pipeline.feed_joint_raw(0,np.random.default_rng(7).normal(0,.01,(96000,4)))
                pipeline.publish_one()
                request=json.loads(next((pipeline.root/'requests').glob('*.json')).read_text(encoding='utf-8'))
                result=dict(protocol='acousticeye.result.v1',session_id=pipeline.session_id,source_id=1,
                    segment_id=request['segment_id'],is_fault=True,label='Bearing',score=.8,review_only=True,
                    model_details=self.result['model_details'])
                pipeline.accept_result(result)
                self.assertEqual(pipeline.last_detection['state'],'fault')
                self.assertFalse(pipeline.alarms)
                pipeline.maintain()
                status=json.loads((pipeline.root/'status.json').read_text(encoding='utf-8'))
                self.assertEqual(status['last_detection']['state'],'fault')
                self.assertEqual(status['led_mask'],'000000000')
            finally:
                pipeline.close()


if __name__=='__main__':
    unittest.main()
