import json
from pathlib import Path
import tempfile
import unittest

from monitor_diagnosis import _model_judgment, diagnosis_windows


class MonitorDiagnosisTests(unittest.TestCase):
    def test_joins_results_to_the_right_capture_window_and_preserves_review_status(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            folder = root / 'recordings/managed/fixture'
            handoff = folder / 'handoff'
            for name in ('requests', 'processed_requests', 'results', 'processed', 'expired', 'audio'):
                (handoff / name).mkdir(parents=True)

            def record(path, data):
                path.write_text(json.dumps(data), encoding='utf-8')

            record(folder/'processing_manifest.json', dict(capture_start_sample=48000))
            record(handoff/'session.json', dict(session_id='test', model_input='hybrid_enhanced_source'))
            ids = ('test_s001_00000001', 'test_s002_00000001', 'test_s003_00000001')
            for i, segment in enumerate(ids, 1):
                group = 'expired' if i == 3 else 'processed_requests'
                record(handoff/group/(segment+'.json'),
                       dict(session_id='test', segment_id=segment, source_id=i, start_sample=48000,
                            end_sample=144000, direction_deg=120, direction_valid=(i==1)))
                record(handoff/'processed'/(segment+'.json'),
                       dict(session_id='different' if i==3 else 'test', segment_id=segment, source_id=i,
                            label='Bearing', is_fault=True, review_only=(i==2), score=.98))
            (handoff/'pipeline_events.jsonl').write_text(
                json.dumps(dict(event='model_result', segment_id=ids[0], reason=None))+'\n',
                encoding='utf-8')
            (handoff/'audio'/f'{ids[0]}.wav').write_bytes(b'placeholder')
            rows = diagnosis_windows(root,'recordings/managed/fixture')['rows']
            self.assertEqual([row['state'] for row in rows], ['fault', 'review', 'unavailable'])
            self.assertEqual((rows[0]['start'], rows[0]['end'], rows[0]['angle']), (0, 2, 120))
            self.assertIsNone(rows[1]['angle'])
            self.assertIsNone(rows[2]['label'])
            self.assertEqual(rows[0]['audio'], f'recordings/managed/fixture/handoff/audio/{ids[0]}.wav')

    def test_uses_each_fault_threshold_instead_of_total_model_score(self):
        valid = dict(missing_samples=0, active_fraction=.9, separation_ready_fraction=1)
        scores = dict(Bearing=dict(peak=.45, threshold=.45, hits=1),
                      Flywheel=dict(peak=.78, threshold=.8, hits=0))
        result = dict(label='Bearing', score=.45, model_name='public-dataset/AirCompressor/Ensemble',
                      review_only=True, model_details=dict(classes=scores))
        view = _model_judgment(result, valid)
        self.assertEqual((view['model_judgment'],view['model_label']), ('fault', 'Bearing'))
        self.assertEqual([r['crossed'] for r in view['scores']], [True, False])

        scores['Bearing'].update(peak=.44, hits=0)
        view = _model_judgment(result, valid)
        self.assertEqual((view['model_judgment'],view['model_label']), ('normal', 'normal'))
        invalid = _model_judgment(result, dict(valid, missing_samples=256))
        self.assertEqual(invalid['model_judgment'], 'unknown')
        inactive = _model_judgment(result, dict(valid, active_fraction=0))
        self.assertEqual(inactive['model_judgment'], 'unknown')

    def test_robust_abstention_is_not_normal(self):
        result = dict(label='unknown', model_details=dict(decision='abstained', scores={'Healthy':.5},
                                                           minimum_score=.6, minimum_margin=.25))
        view = _model_judgment(result, dict(active_fraction=.95))
        self.assertEqual(view['model_judgment'], 'unknown')
        self.assertEqual((view['minimum_score'],view['minimum_margin']), (.6,.25))

    def test_diagnosis_only_reads_recordings_in_the_selected_workspace(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/'bridge').mkdir()
            with self.assertRaises(ValueError):
                diagnosis_windows(root,'recordings/managed/../../bridge')
